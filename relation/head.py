"""Shared-reader specialization for affirmative claims. No decoder training."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from slots.core import Budget, Slots

K = 150
BUDGET = Budget(fixed=K)
THRESHOLD = 0.60


class Reader(nn.Module):
    # Use the original question/patch ranking and gate implementation.
    forward = Slots.forward

    def __init__(self, d=4096, h=16):
        super().__init__()
        self.concept = nn.Sequential(
            nn.LayerNorm(d, elementwise_affine=False), nn.Linear(d, h), nn.LayerNorm(h)
        )
        self.generic = nn.Parameter(torch.randn(4, h))
        self.keys = nn.Sequential(
            nn.LayerNorm(d, elementwise_affine=False), nn.Linear(d, h), nn.LayerNorm(h)
        )
        self.null = nn.Parameter(torch.randn(1, h))
        self.null_prior = nn.Parameter(torch.tensor(math.log(576.0)))
        self.threshold = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 1))
        self.gain = nn.Parameter(torch.zeros(d))
        self.binding = nn.Linear(h, h, bias=False)
        self.visual = nn.Linear(d, 12, bias=False)
        self.verify = nn.Sequential(nn.Linear(12 * 3 + 7, 24), nn.GELU(), nn.Linear(24, 3))

    def attend(self, V, Q, K):
        z = Q @ K.T / math.sqrt(Q.shape[-1])
        A = torch.cat([z[:, :-1], z[:, -1:] + self.null_prior], dim=1).softmax(-1)
        U = A[:, :-1] @ V
        # Residual diagonal projector preserves language-channel coordinates.
        return A, U, U * (1 + 0.25 * self.gain.tanh())

    def bind(self, r, claim):
        query = self.binding(self.concept(claim) + r.Q[: r.concepts].mean(0))
        alpha = (r.Q @ query / math.sqrt(len(query))).softmax(0)
        return alpha, alpha @ r.A

    def logits(self, r, claim, keep):
        alpha, E = self.bind(r, claim)
        visual = self.visual(F.normalize(r.T, dim=1) * 10.0)
        obj = visual[r.concepts - 1]
        agent = visual[0] if r.concepts == 2 else torch.zeros_like(obj)
        kept_mass = r.A[: r.concepts, keep].sum(1)
        stats = torch.stack(
            [
                E[-1],
                E[keep].sum(),
                kept_mass.min(),
                kept_mass.max(),
                r.A[: r.concepts, -1].max(),
                alpha[: r.concepts].sum(),
                E.new_tensor(float(r.concepts == 2)),
            ]
        )
        f = torch.cat([agent, obj, alpha @ visual, stats])
        return self.verify(f), alpha, E


def target(mask):
    v = mask.float()
    return torch.cat(
        [v / v.sum(-1, keepdim=True).clamp_min(1), (~mask.any(-1)).float()[:, None]], dim=1
    )


def coverage(mask, keep):
    return mask[:, keep].float().sum(1) / mask.sum(1).clamp_min(1)


def state(truth, mask, keep):
    # Geometry labels for loss and scoring only. Absence is independently annotated.
    if not truth:
        return 2
    return int(coverage(mask, keep).min() < 0.20)


def loss(net, r, claim, truth, mask):
    y = target(mask)
    m = r.concepts
    align = -(y * r.A[:m].clamp_min(1e-9).log()).sum(1).mean()
    selector = (
        F.binary_cross_entropy(r.gate.clamp(1e-6, 1 - 1e-6), mask.any(0).float())
        + 4 * (r.gate.mean() - K / 576) ** 2
    )
    z, a, E = net.logits(r, claim, r.keep)
    binding = -(y.mean(0) * E.clamp_min(1e-9).log()).sum()
    # Add a deliberately low-ranked training view. Neither ranking sees labels.
    ids = r.rho.argsort()[:K]
    alt = net.logits(r, claim, ids)[0]
    labels = torch.tensor([state(truth, mask, s) for s in [r.keep, ids]], device=z.device)
    verify = F.cross_entropy(torch.stack([z, alt]), labels)
    return torch.stack([align, selector, binding, verify]), labels


def decision(p):
    if p[0] >= THRESHOLD:
        return "accept"
    if p[2] >= THRESHOLD:
        return "reject"
    return "abstain"
