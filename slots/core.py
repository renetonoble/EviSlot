"""Floating-point heads over a frozen bank. Shapes omit the singleton batch."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

CLASSES = ("SUPPORTED", "ACQUIRABLE", "UNSUPPORTED")


@dataclass(frozen=True)
class Budget:
    low: int = 64
    high: int = 288
    fixed: int | None = None
    generic_weight: float = 0.25

    def validate(self, n):
        if not (1 <= self.low <= self.high <= n):
            raise ValueError("Require 1 <= min <= max <= patch count")
        if self.fixed is not None and not self.low <= self.fixed <= self.high:
            raise ValueError("Fixed patch budget outside configured bounds")
        if not 0 <= self.generic_weight <= 1:
            raise ValueError("Generic weight must be in [0,1]")


@dataclass
class Read:
    V: torch.Tensor  # N x d, complete frozen projected bank
    Q: torch.Tensor  # M x h
    K: torch.Tensor  # (N+1) x h
    A: torch.Tensor  # M x (N+1), last column = null
    U: torch.Tensor  # M x h
    T: torch.Tensor  # M x d
    rho: torch.Tensor
    theta: torch.Tensor
    keep: torch.Tensor
    gate: torch.Tensor
    concepts: int


class Slots(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.concept = nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h))
        self.generic = nn.Parameter(torch.randn(4, h))
        self.keys = nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h))
        self.null = nn.Parameter(torch.randn(1, h))
        self.values = nn.Linear(d, h)
        self.project = nn.Sequential(nn.Linear(h, d), nn.LayerNorm(d))
        self.threshold = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 1))
        self.refresh = nn.Sequential(nn.Linear(d + h, h), nn.GELU(), nn.Linear(h, h))
        # Independent learned scoring projections, sharing frozen features but
        # never using the selector's weights as the truth label.
        self.judge_q = nn.Linear(d, h)
        self.judge_k = nn.Linear(d, h)
        self.verifier = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 3))
        self.register_buffer("dual", torch.tensor(0.0))

    def attend(self, V, Q, K):
        A = (Q @ K.T / math.sqrt(Q.size(-1))).softmax(-1)
        U = A[:, :-1] @ self.values(V)  # zero value for the null key
        return A, U, self.project(U)

    def forward(self, bank, words, budget=Budget(), temperature=0.25):
        V, words = bank.float(), words.float()
        n, m = len(V), len(words)
        budget.validate(n)
        if m > 8 or temperature <= 0:
            raise ValueError("Too many concepts or nonpositive temperature")
        Q = torch.cat((self.concept(words), self.generic))
        K = torch.cat((self.keys(V), self.null))
        A, U, T = self.attend(V, Q, K)
        general = A[m:, :-1].amax(0)
        rho = (A[:m, :-1].amax(0) + budget.generic_weight * general) if m else general
        entropy = -(A * A.clamp_min(1e-12).log()).sum(1).mean() / math.log(n + 1)
        features = torch.stack((entropy, A[:, -1].mean(), A.new_tensor(m / 8)))
        # Predict a cutoff in standard deviations. A relative floor keeps flat
        # maps numerically stable. More concepts or entropy lower the prior.
        scale = rho.std(unbiased=False).clamp_min(rho.mean() * 1e-3 + 1e-9)
        offset = self.threshold(features).squeeze() + 0.25 + 0.5 * (1 - entropy) - 0.25 * m / 8
        theta = rho.mean() + scale * offset
        gate = torch.sigmoid((rho - theta) / (temperature * scale))
        count = (
            budget.fixed
            if budget.fixed is not None
            else int((rho >= theta).sum().clamp(budget.low, budget.high))
        )
        keep = rho.argsort(descending=True, stable=True)[:count].sort().values
        return Read(V, Q, K, A, U, T, rho, theta, keep, gate, m)

    def reread(self, read, bound_queries, word):
        q = bound_queries + self.refresh(
            torch.cat((bound_queries, word.float().expand(len(bound_queries), -1)), dim=-1)
        )
        A, _, T = self.attend(read.V, q, read.K)
        return q, A, T

    def verify(self, read, E, word, delta, strength):
        # Reader score against *all* patches, with separate verifier parameters.
        sim = F.normalize(self.judge_k(read.V), dim=-1) @ F.normalize(
            self.judge_q(word.float()), dim=-1
        )
        kept = read.keep
        features = torch.stack(
            (
                E[-1],
                E[:-1][kept].sum(),
                E[:-1].max(),
                sim.max(),
                sim[kept].max(),
                E[:-1] @ sim,
                delta.float(),
                strength.float(),
            )
        )
        return self.verifier(features), features


def bind(attention, positions, rows):
    # Attention is from a probe that includes the proposed claim token itself.
    raw = attention[0, :, -1, positions].float().mean(0)
    alpha = raw / raw.sum().clamp_min(1e-12)
    return alpha, alpha @ rows, raw.sum()


def contrast(logits, lesion, weight=1.0, beta=0.1):
    if not (0 < beta <= 1 and weight >= 0):
        raise ValueError("Invalid contrast parameters")
    plausible = logits >= logits.max() + math.log(beta)
    return ((1 + weight) * logits - weight * lesion).masked_fill(~plausible, -torch.inf)
