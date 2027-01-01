# EviSlot · model-level experiment

Start here for the architecture in **EviSlot_Final_Review_v2** (slides 8–13) and **EviSlot Explained Architecture, Working and Differences** (architecture and recovery sections). The [browser demo](../live/README.md) and [earlier notebook](../EviSlot_Phase_II.ipynb) remain separate.

**Scope.** This directory contains the original slot mechanics and staged training CLI. The miniature CPU model has random weights and the generic verifier starts untrained. The separate [real-image pilot](../docs/RESEARCH_LOG.md) trained two specialized readers and evaluated them on a frozen 7B model. Use the [relation entry point](../relation/generate.py) to reproduce those numbers. The generic CLI does not load the relation readers.

## Run from the repository root

Tested on Linux with Python 3.12. This small CPU test requires no model download after package installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r slots/requirements.txt
python -m unittest -q slots.test_slots
python -m slots smoke --compare --fixed 150 --steps 4 --claims all --profile --out results/fixed
```

Open `results/fixed/smoke.json`. Each of the three runs uses the same image, question, backbone and loaded adapters. Use a different output directory for each run. Try `--claims none` to remove the checks, omit `--fixed` to enable the adaptive policy, or supply `--image path/to/photo.jpg --question 'How many dogs are near the car?'`. Changing the input lets you inspect the computation. A random backbone cannot answer the question reliably.

### What the measurements mean

[Recorded CPU checks](verification.json) use seed 17, the existing cat fixture and “Is there a cat?”. These are single consecutive measurements including image encoding but excluding startup, model loading, file I/O and the separate profiling pass. The tiny tokenizer supplies ten text positions. Each run generated four IDs.

| Run | Patches | Slot tokens | Layer 0 prefill | Total layer 0 rows | Wall time |
|---|---:|---:|---:|---:|---:|
| Full | 576 | 0 | 586 | 590 | 69.38 ms |
| Selection | 150 | 0 | 160 | 164 | 40.01 ms |
| Slots, observe every token | 150 | 5 | 165 | 835 | 73.85 ms |

A hook counts actual rows at the first decoder layer. In the last row, 165 initial positions plus four proposed IDs plus four counterfactual prefix passes of length 165, 166, 167 and 168 add up to **835**. Exact lesion replay can outweigh the prefill savings. Once a prompt is packed the dropped patches never enter a decoder layer directly, but the encoder and slot reader still process all 576. The full bank remains in memory. No latency or accuracy improvement follows from the shorter prefill alone.

Read `counts` for initial and final visual positions, text, cache, generated IDs, refreshes and vision calls. `calls` separates cached context from new decoder work. `ms` includes preparation, prefill and decoding with checks, synchronized on CUDA. Peak allocated CUDA bytes include the resident model. `estimated_dense_decoder_flops` approximates decoder matrix products with two operations per multiply-add, excluding adapters, vision, slot heads and vocabulary projection. `--profile` repeats inference separately and records PyTorch FLOP estimates for supported operators across the path. It checks the same IDs and call sequence. Neither measure is a hardware counter or a benchmark.

## Follow one question through the code

1. **Encode once.** [Backbone.scene](backbone.py) uses LLaVA's image processor, vision tower and original projector. The projected bank V has 576 rows on a 24 × 24 grid. The tiny path uses 96 px images, patch side 4, and 64 columns. Real LLaVA uses 336 px, patch side 14 and 4,096 columns. The chat tokens on either side of the image remain intact. Real 7B prompt preparation yielded 17 text positions for this question.
2. **Name the queries.** [extract](concepts.py) yields `["cat"]` here. It lowercases, removes duplicates, and keeps up to eight phrases in order. The default rule parser splits at stop words and punctuation. For noun chunks install spaCy and its English pipeline, then select `--parser spacy`. Each query starts from the mean frozen language embeddings of the phrase projected into reader space. Four learned general queries cover context even if there are no phrases.
3. **Read and select (RQ1).** [Slots.forward](core.py) takes a scaled dot product of queries and projected visual keys plus one learned null key. Each row of A sums to one. Here A is 5 × 577. Index 576 means no matching patch and contributes a zero value. For each patch, rho is the largest concept weight plus 0.25 times the largest general weight. With no concepts only the general term is used. A two-layer network sees normalized entropy, mean null mass and concept count. It adjusts a cutoff relative to the mean and standard deviation of rho. The constants in the cutoff are initial design choices. The number above threshold is clipped to `--low 64 --high 288`. Stable top-k selection restores raster order. The random adaptive runs kept 185 patches for the cat case and 194 for the two-object fixture. Both image and question changed, so these counts only demonstrate the mechanism.
4. **Make the slots (RQ2).** The same A pools projected values into U. A learned projection and layer norm turn each summary into a language-width embedding T. [pack](backbone.py) physically replaces the image block with retained rows followed by T **before decoder layer 0**. Positions are contiguous in this compact sequence. `--fixed 150` counts patches only. With one concept that is 155 initial visual tokens. For a total of 150 here use `--fixed 145`. The trace lists the slot names, kept indices, A, rho and threshold. View any row except the null column as a 24 × 24 map in processor-crop coordinates. Attention describes routing and needs independent grounding validation.
5. **Bind and check (RQ3).** [decode](decode.py) probes a proposed token using the causal cache. It averages final-layer attention across heads and normalizes it over slot positions to form alpha. The claim evidence is `E = alpha @ A`, including null. The absolute attention mass is retained. A same-length replay blocks the most attended slot keys in every layer. Delta is the original candidate logit minus its lesioned logit. The three-way head sees null mass, kept mass, peak evidence, best full and kept similarities, evidence-weighted similarity, delta and slot mass. Its query and key projections are distinct from selection. It shares V, E, and the generator, so its errors can be correlated. A low score cannot establish absence. Rules or `--claims spacy` check decoded pieces, including yes/no. Split words, negation and multiword relations can be misread. This is token-level binding, with no claim that a complete sentence was verified.
6. **Act only when enabled (RQ3 and coupled evaluation in RQ4).** Observe mode logs the proposed verdict. With `--policy experimental`, SUPPORTED accepts. ACQUIRABLE removes the speculative token from cache, conditions the bound query on that token, rereads **all** V including dropped patches, appends one or two embeddings to the current prefix and tries again. New attention rows join A. Use `--refresh-size 1` or `2` and `--max-refresh 0`, `1` or `2` for the whole answer. At the limit it keeps the proposal and logs the limit. UNSUPPORTED uses `(1 + alpha) z − alpha z_lesion` on candidates whose original probability is at least beta times the maximum. Defaults are `--alpha 1 --beta 0.1`. This alpha is a contrast weight, separate from binding weights. A changed lexical candidate gets one recheck without further intervention. The tests force branches to verify routing, cache rollback and cost. Forced verdicts are never mixed into the recorded smoke runs.

Inspect a claim with this small check.

```bash
python - <<'PY'
import json, torch
r = json.load(open("results/fixed/smoke.json"))["runs"]["slots"]
event = r["claims"][0]
A = torch.tensor(r["A"])
torch.testing.assert_close(torch.tensor(event["alpha"]) @ A, torch.tensor(event["evidence"]))
print(r["slot_names"], A.shape, event["null"], event["action"])
print("First slot's strongest patch (row, column)", divmod(A[0, :-1].argmax().item(), 24))
PY
```

## Exercise training, save and reload

```bash
python -m slots fixtures --out results/fixture
python -m slots train --data results/fixture/train.jsonl --out results/train
python -m slots smoke --claims all --out results/auto
python -m slots smoke --image results/fixture/pair.png \
  --question 'Where is the cat relative to the ball?' --claims all --out results/pair
python -m slots smoke --claims all --policy experimental \
  --checkpoint results/train/adapter.pt --out results/restored
```

[fixtures.py](fixtures.py) draws a cat left of a ball and a matched empty scene. Four presence rows and two direction rows yield six optimizer steps per stage at one epoch. The saved trial exercised all six losses across 24 updates. The reloaded head chose contrast four times and never requested refresh. No corrections were established. The independent controlled refresh test appends two slots twice with one vision call. The checkpoint contains tunable parameters, dual variable and metadata. Optimizers restart on load. Match the backbone, quantization and tiny seed. Only load trusted checkpoints.

### Prepare data for the actual experiment

In [training.py](training.py) each line is a JSON object. Inspect the generated `train.jsonl` for complete examples.

- `image` resolves relative to the JSONL file. `question` is the sole text input to concept extraction. `masks` maps every extracted phrase to raster indices 0–575 in the processed crop. An empty list means annotated absence. Do not encode unknowns as negatives.
- `prefix` and `claim` must meet at a tokenizer boundary. For “The cat is left” the prefix is `"The cat is"` and the continuation is `" left"`. The reference loss targets the **first token** of this continuation. The label is the truth of that proposition in context. A false candidate supplies verifier supervision and is never a positive language target.
- `kind` is object, relation, attribute or number. Store an independent boolean `truth` for each claim. Both objects can be present while “cat right of ball” is false. For a true claim, `groups` lists one or more sets of witness patches. Positive relations require evidence for at least two arguments. Mark direction and relation truth independently of the masks. Use human annotations or audited external labels, never the reader's own predictions.
- The reference target is UNSUPPORTED for a false proposition, SUPPORTED when a true one has a kept witness in each group, otherwise ACQUIRABLE. This coverage heuristic is provisional. A summary slot may still contain pruned information and a retained patch may be insufficient. Before making research claims, use independently judged full, kept and evidence-removed views. Include hard negatives, reversed relations and ambiguous cases reserved for abstention analysis. Labels stay out of inference.

### What the optimizer updates

| Stage | Active components | Objective |
|---|---|---|
| T1 | Reader queries, keys, values, null | Patch-vs-null BCE, Dice, masked-patch cosine and within-image InfoNCE when two or more phrases are present. Absent phrases train null probability. |
| T2 | T1 plus slot projector, threshold and rank-16 q/v LoRA | Alignment plus next-token KL to the frozen full-input teacher and keep-ratio penalty with dual ascent. The original multimodal projector stays frozen. |
| T3 | Separate verifier projections, classifier and refresh network | Cache detached hard-path features per example. Use three-class cross-entropy and match the full teacher's claim log probability after refresh on acquirable rows. |
| T4 | All new parameters | Combine these losses with a margin of 0.2 on the supported claim's lesion drop. Use 1e-5 rather than the earlier 1e-4 learning rate. |

The teacher disables adapters. T2/T4 use dense differentiable log-gates with temperature annealed across epochs for KL. Inference uses hard compaction. The soft target `--ratio 0.22` is a patch fraction. Run separate experiments for 0.33, 0.22 and 0.11 and report achieved hard counts. The minimum 64/576 is slightly above 0.11. Use `--stages T1 T2` then `--checkpoint ... --stages T3 T4` to split training. Coefficients are unit weights, optimizer steps are per example and the training verifier binds one slot. This is a small reference loop. It holds scenes and T3 features in memory and uses full replay. Before scaling, stream data, shard caches, profile gradients and memory, add held-out validation, tune losses and calibrate on disjoint images. No 16 GB fit guarantee.

## Pretrained LLaVA smoke test for a CUDA host

Use a clean environment with a CUDA-compatible PyTorch build and `pip install -r slots/requirements.txt`. The optional English parser requires `pip install spacy` and `python -m spacy download en_core_web_sm`. For the shape-only check, `python -m slots.check_layout` downloads processor/config files only. It uses PyTorch's FakeTensorMode tested on 2.9.1. Pass `--config path/to/local/config-folder` to use cached files.

The next command downloads large pretrained weights unless already cached. Verify disk and GPU capacity first. The optional `--nf4` flag needs compatible bitsandbytes and still requires access to checkpoint files.

```bash
python -m slots smoke --model llava --image pilot/cat-yes.png \
  --question 'Is there a cat?' --fixed 150 --steps 4 --compare \
  --claims all --policy observe --out results/llava
```

Start with this integration check. For real training pass `--model llava` to `train` with audited data, then supply the corresponding adapter to `smoke`. Tiny adapters cannot be transferred. Use the same parser and quantization throughout. The generation loop is single-image, batch one, greedy and eager attention. Run the original full baseline without an adapter as well as a full-input control with the same trained adapters. The initial slots and verifier remain random until optimized even when LLaVA has pretrained weights.

## RQ4 and research evaluation still to run

1. Lock image-disjoint splits, seeds, decoding limits and hardware. Compare full, selection, selection plus slots without checking, observe, refresh-only, contrast-only and coupled interventions. Separate interventions require ablations in the policy. Test matched-compute independent selectors/verifiers as an additional control. When comparing with CROP on GQA and TextVQA at 192/128/64, state whether a budget counts patches or all visual inputs. Report both, plus refreshes and replays. Test accuracy margins using paired uncertainty intervals.
2. Evaluate phrase localization against independent masks, null detection on absent concepts, and relation and attribute accuracy with and without slots. Compare slot lesions to size-matched random lesions. Treat attention as evidence for a hypothesis to test. Keep external grounding tools such as Grounding DINO and SAM outside inference, with human checks.
3. Measure CHAIR and POPE with matched prompts and compare to contrastive baselines. Audit verifier confusion by class, calibration and abstention coverage. Report independently judged **fixes and regressions** separately by claim type. The old pilot's results do not transfer to this system.
4. Use `python -m slots score --data paired.json` with an independently annotated JSON array. For example, `[{"id":"demo","kind":"relation","truth":false,"before":false,"after":true}]` is a fabricated scoring example counting one regression. Decisions are booleans or null for abstention. Null counts as incorrect for paired correctness. This scorer does not infer factual truth from text.
5. Warm up each path, counterbalance order and repeat. Record time to first token, decode time, end-to-end p50/p95, memory, generated length, verification frequency, retries, total decoder rows and profiler coverage. Compare at equal measured cost and include the full-bank read and all counterfactual passes. Only a held-out benchmark can establish speed or hallucination reduction.
