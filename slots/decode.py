"""Batch-one greedy decode with reversible probes and explicit counterfactual cost."""

import time

import torch

from .backbone import pack
from .concepts import claim_token
from .core import CLASSES, Budget, bind, contrast


def sync(b):
    if b.device.type == "cuda":
        torch.cuda.synchronize(b.device)


def lesion(b, x, positions):
    # Same positions and length. In every layer the lesioned keys are inaccessible
    # to subsequent queries. Recompute the entire counterfactual causal prefix.
    mask = torch.ones((1, len(x)), dtype=torch.long, device=x.device)
    mask[:, positions] = 0
    return b.forward(x, "lesion_replay", mask=mask)[0]


def summary(b, calls):
    n = sum(item["layer0_rows"] for item in calls)
    cfg = b.lm.config
    d, m = cfg.hidden_size, cfg.intermediate_size
    # Architecture estimate, not profiler FLOPs. Count 2 per multiply-add.
    attn_pairs = sum(c["layer0_rows"] * (c["layer0_rows"] + c["cached_rows"]) for c in calls)
    kv = d * cfg.num_key_value_heads // cfg.num_attention_heads
    return dict(
        decoder_calls=len(calls),
        layer0_rows_total=n,
        estimated_dense_decoder_flops=cfg.num_hidden_layers
        * (n * (4 * d * d + 4 * d * kv + 6 * d * m) + 4 * d * attn_pairs),
        calls=calls,
    )


@torch.inference_mode()
def decode(
    b,
    image,
    question,
    *,
    budget=Budget(),
    variant="slots",
    steps=8,
    refresh_size=1,
    max_refresh=2,
    concept_mode="rules",
    claim_mode="rules",
    policy="observe",
    weight=1.0,
    beta=0.1,
):
    """Observe by default. Interventions on random verdicts require explicit opt-in."""
    if variant not in ("full", "selection", "slots") or policy not in ("observe", "experimental"):
        raise ValueError("Unknown variant or policy")
    if refresh_size not in (1, 2) or not 0 <= max_refresh <= 2 or steps < 1:
        raise ValueError("Invalid decode or refresh limits")
    b.calls.clear()
    b.vision_calls = 0
    sync(b)
    if b.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(b.device)
    start = time.perf_counter()
    scene = b.scene(image, question, concept_mode)
    sync(b)
    encoded = time.perf_counter()
    read = None if variant == "full" else b.slots(scene.bank, scene.words, budget)
    prefix, positions = pack(scene, read, variant)
    n_patches = len(scene.bank) if variant == "full" else len(read.keep)
    n_slots = len(positions)
    text_count = len(scene.before) + len(scene.after)
    length = len(prefix)
    assert length == n_patches + n_slots + text_count
    if n_slots:
        rows, queries = read.A, read.Q
    sync(b)
    prepared = time.perf_counter()
    logits, _, cache = b.forward(prefix, "prefill", use_cache=True)
    sync(b)
    prefilled = time.perf_counter()
    assert b.calls[0]["layer0_rows"] == length == cache.get_seq_length()
    events, output, refreshes = [], [], 0
    eos = b.lm.config.eos_token_id
    for step in range(steps):
        original = None
        contrasted = False
        while True:
            candidate = int(logits.argmax())
            if candidate == eos:
                break
            piece = b.decode([candidate])
            word = b.tokens([candidate])
            checked = n_slots and claim_token(piece, claim_mode)
            next_logits, attn, cache = b.forward(
                word, "claim_probe" if checked else "decode", cache, True, bool(checked)
            )
            if checked:
                alpha, E, mass = bind(attn, positions, rows)
                bound = alpha.topk(refresh_size).indices
                removed = [positions[i] for i in bound.tolist()]
                # When a contrast replacement is rechecked, use the actual
                # unmodified model score at this prefix, never adjusted logits.
                base = original if contrasted else logits
                counter = lesion(b, prefix, removed)
                delta = base[candidate] - counter[candidate]
                scores, features = b.slots.verify(read, E, word[0], delta, mass)
                state = CLASSES[int(scores.argmax())]
                event = dict(
                    step=step,
                    token=candidate,
                    piece=piece,
                    slot_positions=positions.copy(),
                    alpha=alpha.tolist(),
                    evidence=E.tolist(),
                    null=float(E[-1]),
                    bound=bound.tolist(),
                    delta=float(delta),
                    features=features.tolist(),
                    logits=scores.tolist(),
                    prediction=state,
                    action="observe",
                )
                events.append(event)
                if policy == "experimental" and not contrasted:
                    if state == "ACQUIRABLE" and refreshes < max_refresh:
                        # Discard the speculative word before appending new evidence.
                        cache.crop(len(prefix))
                        q, a, t = b.slots.reread(read, queries[bound], word[0])
                        t = t.to(prefix.dtype)
                        positions.extend(range(len(prefix), len(prefix) + len(t)))
                        rows, queries = torch.cat((rows, a)), torch.cat((queries, q))
                        prefix = torch.cat((prefix, t))
                        logits, _, cache = b.forward(t, "refresh", cache, True)
                        refreshes += 1
                        event.update(action="reread", bank_size=len(read.V), refresh_A=a.tolist())
                        assert len(prefix) == cache.get_seq_length()
                        continue
                    if state == "UNSUPPORTED":
                        original = logits
                        rescored = contrast(logits, counter, weight, beta)
                        event.update(action="contrast", replacement=int(rescored.argmax()))
                        if int(rescored.argmax()) != candidate:
                            cache.crop(len(prefix))
                            logits, contrasted = rescored, True
                            continue
                    elif state == "ACQUIRABLE":
                        event["action"] = "refresh_limit"
                    else:
                        event["action"] = "accept"
                elif contrasted:
                    event["action"] = "recheck_only"
            output.append(candidate)
            prefix = torch.cat((prefix, word))
            logits = next_logits
            assert len(prefix) == cache.get_seq_length()
            break
        if candidate == eos:
            break
    sync(b)
    end = time.perf_counter()
    result = dict(
        variant=variant,
        policy=policy,
        concepts=scene.concepts,
        generated_ids=output,
        generated_text=b.decode(output),
        claims=events,
        counts=dict(
            bank=len(scene.bank),
            patches=n_patches,
            initial_slots=n_slots,
            initial_visual=n_patches + n_slots,
            text=text_count,
            prefill=length,
            refresh_steps=refreshes,
            refresh_tokens=refreshes * refresh_size,
            final_visual=n_patches + len(positions),
            generated=len(output),
            final_cache=cache.get_seq_length(),
            vision_calls=b.vision_calls,
        ),
        ms=dict(
            vision_and_input=1000 * (encoded - start),
            reader_pack=1000 * (prepared - encoded),
            prefill=1000 * (prefilled - prepared),
            decode_and_checks=1000 * (end - prefilled),
            total=1000 * (end - start),
        ),
        peak_allocated_bytes=(
            torch.cuda.max_memory_allocated(b.device) if b.device.type == "cuda" else None
        ),
        **summary(b, b.calls.copy()),
    )
    if read is not None:
        result.update(
            A=read.A.tolist(),
            rho=read.rho.tolist(),
            theta=float(read.theta),
            kept=read.keep.tolist(),
            slot_names=scene.concepts + [f"general-{i}" for i in range(4)],
        )
    return result
