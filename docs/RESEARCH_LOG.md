# EviSlot research log

This branch contains the source, licensed image manifest and measured pilot results. All paths start at the repository root. The [Live app](../live/README.md) is a separate earlier prototype.

**Latest outcome.** Jump to milestone 4 for the T4 results, then Evidence and reproduction for setup. Of 16 riding questions, full LLaVA answered 12 correctly and the two trained slot variants answered 11 and 10. Neither checker consistently helped. The separate Live app remains unchanged.

## Research goal and primary hypothesis

Can a vision-language model retain fewer visual inputs while still knowing which evidence supports its claims? A compact summary can preserve relevant context, but if the same reader chooses the evidence and checks it, both operations can miss exactly the same thing. The **primary hypothesis** is that shared evidence can correlate selection and verification errors. Whether sharing helps or hurts is an empirical question. This is a proposed research angle. Literature novelty has not been established.

Train equally sized readers A and B under the same budget, data, schedule and evaluation protocol with different seeds. Test A→A, A→B, B→A and B→B. The first reader selects patches. The second verifies using its own evidence and the first reader's retained indices. Hold the generator and its claim constant when changing the checker. Compare the mean of the shared cells to the mean of the crossed cells, reverse roles to control for reader quality, and measure the cost of a second read. Reuse of the same bank, labels and architecture makes the readers statistically dependent even with different seeds. A fixed patch count alone does not guarantee equal compute. The stronger experiment matches actual FLOPs and latency, repeats over seed pairs, and estimates uncertainty by resampling images.

An omitted true claim differs from a false one. If the bicycle is in the original photo but the reader misses its region, rereading may help. If a person stands next to a bicycle, the claim “a person is riding a bicycle” can be false even though both nouns are present. Absence of a detection is insufficient to label a claim false. Evaluate object and relation claims separately.

## Design versus implementation

The design sources were EviSlot_Final_Review_v2, slides 8–13, and EviSlot Explained Architecture, Working and Differences. The following descriptions are sufficient to resume without those files.

- **RQ1, selection.** Frozen LLaVA-1.5-7B uses a CLIP ViT-L/14 vision encoder at 336 pixels and the original multimodal projector. The image bank V contains 576 vectors of width 4,096. A question supplies up to eight phrase queries plus four learned context queries. Each query attends to the patches and a learned null key, giving a row of A with 577 entries. Patch relevance combines the maximum concept score and a general score. The full design learns a cutoff with bounds of 64–288 patches. Fixed 150 is a controlled patch budget. Slot tokens and text count separately.
- **RQ2, representation.** A pools the bank into summaries. Project them to the language model width and physically replace the image positions with retained patches plus summaries before decoder layer zero. Computing the complete image bank is still required. Supervise localization with masks, null attention for absent phrases and contrastive alignment. Evidence maps show information routing. They require independent validation.
- **RQ3, generation and checking.** Bind a proposed claim to slots with weights alpha, yielding evidence E = alpha × A. The earlier decoder probes one candidate piece, compares logits with its bound slot keys blocked and classifies supported, acquirable or unsupported. The proposed remedy for missing evidence is up to two rereads of the complete bank with one or two new tokens each. For unsupported candidates apply slot-specific contrast to plausible alternatives. A missed or unreliable check can damage a correct answer.
- **RQ4, joint effect.** Compare the full input, selection only, slots and recovery at matched cost, with controls for coupling, random deletion and answer length. Report errors fixed and caused, verifier calibration, false acceptance, abstention, localization, total decoder work, wall time and memory. A small demonstration does not settle any research hypothesis.
- The original plan trains alignment first, adds projection and rank-16 q/v LoRA with full-teacher KL and a budget constraint, trains the verifier and refresh on cached examples, then jointly fine-tunes with a lesion necessity term. See slots/training.py. The real-data pilot below deliberately limits which parts are trained.

## Earlier verified work

| Source or evidence | What was actually done |
|---|---|
| 5a49626, verification/colab-t4-pilot.json | Original pretrained LLaVA CUDA fp16 baseline got six of six yes/no drawings correct. Three positive and three negative images were too simple to establish generalization. |
| 5d01dd5, EviSlot_Phase_II.ipynb and verification/phase2-cpu.json | CPU CLIP and OWL-ViT on six drawings with 16 pixel tiles. Four selected tiles covered 87.3%, 100% and 100% of changed pixels for cat, chair and ball. This is a coverage measurement. The documented mock generation and retry demonstrate control flow only. |
| 47b0ff0, live/sample-results.json | The separate upload app used Qwen3-VL 2B, CPU CLIP and OWL-ViT. Six browser cases with two retries and no accuracy labels. Masking pixels leaves the decoder token sequence intact. Avoid attributing an error rate to unlabeled cases. |
| slots/README.md and slots/verification.json | Actual decoder packing and causal replay. A tiny random LLaVA exercised 24 synthetic optimizer steps and six loss terms. The full suite passed 28 tests including existing tests. With four checked pieces, prefill fell from 586 to 165 rows but total decoder rows increased from 590 to 835. |
| verification/model-slots-T4.csv | Pretrained LLaVA-1.5-7B, NF4, Tesla T4, torch 2.14.1+cu130, Transformers 4.57.6, seed 17. Six synthetic questions each with 576, 150 and 155 visual positions. All three got 6/6 by first yes/no word. Untrained verifier accepted all six with interventions off. The slots path generated one word, the others reached four tokens. No speedup or hallucination conclusion.

The earlier six-question comparison and the 40-image pilot use different datasets and scoring. Do not pool them.

## Milestone 1 · Locked real-image pilot

The earlier drawings were at ceiling. For a harder question, require both a person and the named entity to be visible, and vary whether anyone actually rides that entity. This is one semantic predicate on two object categories. It does not cover arbitrary claims.

- relation/manifest.json is the reproducible sample, SHA-256 d02a49a587669d274a49c351d93f18f1a2a5c1f015f953b5ad5ae0dfbadd74bc. Each record has the image ID, original attribution and landing URL, license, image checksum, dimensions, normalized boxes, object, riding label and split. It is the authority for replay, with no dependence on the initial search order. No private photos are used.
- [Open Images validation](https://storage.googleapis.com/openimages/web/download_v7.html) is used as a small source pool, split internally for this project. Never call this a result on the official validation benchmark. Photos are marked [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) in the metadata. Verify individual licenses before redistributing. Google Open Images annotations are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photos are fetched directly at https://open-images-dataset.s3.amazonaws.com/validation/IMAGE_ID.jpg. This branch does not redistribute the original images or backbone weights.
- From https://storage.googleapis.com/openimages/ use 2018_04/validation/validation-images-with-rotation.csv, v5/class-descriptions-boxable.csv and v5/validation-annotations-bbox.csv. Filter for zero or blank rotation and the license above. Treat person, boy, girl, man and woman boxes as person. Skip grouped, depiction and inside flags and boxes occupying at most 2.5% of the area. Require one qualifying target box and one to three qualifying human boxes. Reviewed images from shuffled candidates (seed 23). Excluded uncertain, conflicting and hard-to-see cases, and motorcycles because of label ambiguity. One candidate returned HTTP 503 and was not used.
- The assistant visually labeled the curated photos before fitting. Riding means a visible person mounted on the horse or riding the bicycle. Leading, servicing, posing nearby or driving a horse-drawn carriage is negative. The other target category was judged absent by visual inspection, never from a missing box alone. Riding and absence are single-reviewer pilot labels, not official negative annotations. Check them independently before research use. The sample may have obvious context shortcuts and subjective selection bias.
- For each object × riding stratum, 6 photos train and 4 are held out. Frozen total 24 train and 16 test, 40 distinct source URLs, authors, IDs and byte hashes. Minimum pairwise 64-bit difference hash distance was 19. No split tuning on model outcomes. Pretraining overlap with public images is unknown. Construct two presence questions and a target-conditional riding question per image, giving 72 train and 48 test prompts. The test consists of 32 object claims (16 false) and 16 riding claims (8 false). Group observations by image.
- Resize to fit a 336 × 336 square, padding with RGB (123,117,104), so riders near the edge survive default center cropping. Apply the identical geometry to box unions, then test each of 24 × 24 patch centers. Boxes include backgrounds. For training only, use the independent annotations as targets. No masks or riding labels enter predictions.
- Frozen model llava-hf/llava-1.5-7b-hf revision b234b804b114d9e37bb655e11cbbb5f5e971b7a9. The cloud CPU can load just the first shard's embedding, vision and projector ranges (about 912 MB) with SHA-256 verification in relation/frozen.py. This makes real training and checkpoint recovery independent of free GPU availability. The tokenizer needs its standard fast implementation here. Forcing the slow tokenizer failed due to missing SentencePiece.


## Milestone 2 · Recovery and frozen evaluation rules

After a workspace interruption, reconstructing the sample with the original candidate order, seed and reviewed labels reproduced the exact manifest digest. All 40 photo hashes matched. Reuse the committed manifest without resampling.

**Frozen test.** All 16 test images form eight matched pairs with identical relation questions within each species or vehicle class. Sort positive and negative image IDs separately and zip in order within noun. These are matched on category and question, not the same scene edited. The negatives include standing beside, holding or servicing an unridden bicycle or horse. Do not treat them as official annotated “beside” predicates. The co-presence oracle sees both entities in all relation cases so it always answers yes. That gives 8/16 right, eight false yes replies and 0/8 complete pairs. This is different from a text-only model control. No ambiguous examples are forced into the pairs. Independent review of labels and masks is still needed. There is no separate tuning split, so the threshold is fixed in advance and uncalibrated.

**What the code fits.** See relation/head.py. To keep real training affordable the decoder and original vision projector stay frozen. No LoRA fitting or generative loss is used here. The 16-dimensional head calls the existing slots.core.Slots.forward, with a learned null logit bias initialized at log(576) to offset the number of patch keys. Values use language-space patches directly with a learned bounded diagonal residual on summaries. The selector learns its ranking through A and a supervised soft gate. The hard comparison fixes k=150 regardless of the learned cutoff. This avoids a budget confound. The four context queries remain. The restricted prompt templates supply explicit slots for the noun and, in riding questions, the person. No oracle regions are given to the model. We use a supervised affirmative-claim binder (lowercase yes embedding plus riding for relations, conditioned on mean concept query) rather than silently treating decoder attention as ground truth. Its alpha over slots induces E = alpha × A. The three-class head uses projected agent, object and bound summaries plus evidence statistics. It has full-bank summaries and sees which indices the selector retained. It does not independently observe ground truth or use lesion logits. This adaptation tests proposition verification and is separate from the original autoregressive intervention policy.

**Targets and schedule.** For each true proposition, retained patch centers must cover at least 20% of each relevant box union for SUPPORTED. Otherwise the target is ACQUIRABLE. Independently false propositions are UNSUPPORTED, including non-riding with both entities present. This is a coverage proxy. Evidence could survive in a summary slot even if the required patches are gone. No hand-labeled proof of acquirability is implied. A second low-ranked 150-patch view per training prompt exercises omission. Loss is patch-distribution cross-entropy plus 0.3 times the soft gate BCE and budget term, 0.5 times binding cross-entropy and three-state verification cross-entropy. The budget term inside the selector is four times the squared deviation from 150/576. Each present concept targets uniform mass over its box centers, absent concepts target null. Binding targets the mean of those rows. Train two seeds (A 17 and B 71), each 10 epochs of 72 prompts in shuffled groups of four, AdamW LR 0.0006, weight decay 0.01, gradient clip 2, temperature max(0.35, 0.8 × 0.9^epoch) starting at epoch zero. Save the last checkpoints and evaluate only after both are written. U is the initial seed-17 reader.

**Scoring.** In a pair label like AB, A selects and B checks. A checker accepts an affirmative proposition if supported score ≥0.60, rejects if unsupported score ≥0.60, otherwise abstains. Accuracy uses all examples, so abstention counts as incorrect. Report false accepts against false propositions, separate from yes/no answer accuracy. The verdict-replacement diagnostic replaces the answer with the checker's decision or abstention. The conservative filter can only withhold a yes. A refusal is never counted as fixing a false yes. The original answer is evaluated once per selector and reused across checker swaps. Counts that change from correct to abstained are included in regressions and also broken out separately. A second reader has real cost even with matched patch count.

## Milestone 3 · Trained readers and CPU evidence audit

The frozen features came from llava-hf/llava-1.5-7b-hf revision b234b804b114d9e37bb655e11cbbb5f5e971b7a9. Python 3.12.16, PyTorch 2.9.1+cpu, Transformers 4.57.6 and Pillow 13.0.0. We fitted **186,045 parameters per reader** for 180 updates each. Fitting on cached features took 16.896 s for A and 14.991 s for B. Evaluation of all 48 probes, including cached bank I/O, took 2.122 s initially and 3.024 s on reload. Reload reproduced the predictions byte for byte. These durations exclude feature extraction.

| Mean training loss | A epoch 1 → 10 | B epoch 1 → 10 |
|---|---:|---:|
| Slot alignment | 4.500 → 3.688 | 4.476 → 3.714 |
| Selector | 0.694 → 0.387 | 0.687 → 0.392 |
| Claim binding | 4.453 → 3.741 | 4.443 → 3.761 |
| Verification | 1.089 → 0.317 | 1.054 → 0.313 |

**RQ1 and RQ2.** Of the patch centers falling inside visible object boxes, the average fraction selected was 16.7% for U, 66.3% for A and 65.8% for B (16 true presence prompts). On the 16 riding prompts, averaging over both entity box unions within a probe, it was 26.1%, 70.2% and 70.6%. A person box can include the background or the wrong person. This checks coarse localization only. Training losses and box coverage cannot show that a decoder used a summary or that it understood riding.

**RQ3. CPU claim decisions before running the decoder.** Each row below uses the same 16 riding and 32 object probes. Each task has equal numbers of true and false claims. Columns count examples. A complete pair needs both its positive and negative right.

| Select → check | Riding correct | False yes | Wrong no | Abstain | Pairs /8 | Object correct | Object abstain |
|---|---:|---:|---:|---:|---:|---:|---:|
| U → U | 0 | 0 | 0 | 16 | 0 | 0 | 32 |
| A → A | 7 | 0 | 1 | 8 | 0 | 17 | 15 |
| A → B | 8 | 0 | 4 | 4 | 0 | 26 | 6 |
| B → A | 7 | 0 | 1 | 8 | 0 | 17 | 15 |
| B → B | 8 | 0 | 4 | 4 | 0 | 27 | 5 |

No CPU object verdict was wrong when issued. A accepted only 1 of 16 true object claims. B accepted 10 or 11. Both rejected all 16 false object claims. For riding, A accepted just 1/8 true claims and B accepted 0/8. Zero false accepts therefore provides weak evidence. Swapping the checker changed 6/16 riding decisions with either selector. Holding the checker and switching selectors changed 0/16. Pooled descriptive scores for shared vs crossed were 15/32 vs 15/32 riding and 44/64 vs 43/64 object. Denominators reuse the same images. This small crossover does not establish correlated failure or a benefit of separate readers.

**RQ4.** No true test probe from either trained selector fell below the 20% acquisition proxy. There is no positive test of learned reacquisition here. Natural omission, a deliberately removed region and true absence need separate labels. Do not convert abstentions to correct rejections. The selector and verifier share full-bank summaries, even when some patch indices are dropped. The checker can also rely on category priors. A matched compute study should compare 1 vs 2 reads with equivalent capacity and run-time accounting.

**CPU evidence.** See [all epochs](../verification/relations-cpu-train.json) and [evaluation on reload](../verification/relations-cpu-evaluation.json). Run `python restore_readers.py` to restore A.pt, B.pt and train.json from the notebook into results/real. Regenerate predictions.json with the commands below for retained indices, boxes covered, class probabilities, binding and dense evidence. Checkpoint SHA-256 values follow.

```text
96630d18d804c9a8cc576da9bb80c73bbb58d3ca7ea3c9e5120f57a3fb339e5b  A.pt
3d1d4f0867b04d21dfa7c1c5c1d232f77a462e87b1254b0b1b243088ab394c62  B.pt
```

## Milestone 4 · Real 7B held-out comparison

**Finding.** The trained selectors kept object performance on this small test. Full LLaVA still answered more riding questions correctly. The checker rejected true riding claims or withheld judgment. We found no net benefit to switching readers on riding accuracy. Keep the checker in diagnostic mode.

The real-image comparison ran separately from the earlier six-question pilot on a free Tesla T4, PyTorch 2.14.1+cu130, Transformers 4.57.6, same pinned LLaVA, NF4 language weights with fp16 compute, frozen vision and projector. The q/v adapters in slots/backbone.py have zero-initialized output and were never trained here. They still incur overhead. The notebook embeds both trained readers. The execution verified 16 test photo hashes (minimum test dHash distance 23), made 48 vision calls and completed 336 actual decoder prefills. No new data, refitting, paid compute or tuning. The temporary GPU runtime was deleted after verifying saved outputs on reload.

**Reading the comparison.** Each cell below uses the same prompts. relation/generate.py compares the first-token logits for Yes and No (3869 and 1939), with ties going to Yes. It also records the unrestricted top token in the compact archive. This forced choice always answers. It does not measure open-ended responses. The text-only control uses the chat template without the image. The noun oracle uses the known co-presence of person and target on every relation example. It never observes the predicate. The two non-model controls are for interpretation only.

| Variant | Visual positions | Object /32 | Riding /16 | False yes /8 | Wrong no /8 | Both right /8 | Median prefill ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 576 | 32 | 12 | 4 | 0 | 4 | 740.69 |
| No image | 0 | 16 | 8 | 4 | 4 | 0 | 196.70 |
| Untrained U + slots | 155–156 | 27 | 10 | 5 | 1 | 3 | 319.76 |
| Selection A | 150 | 32 | 9 | 7 | 0 | 1 | 317.72 |
| A + slots | 155–156 | 32 | 11 | 5 | 0 | 3 | 319.17 |
| Selection B | 150 | 32 | 10 | 6 | 0 | 2 | 319.76 |
| B + slots | 155–156 | 32 | 10 | 6 | 0 | 2 | 320.19 |
| Always yes | — | 16 | 8 | 8 | 0 | 0 | — |
| Noun oracle | — | — | 8 | 8 | 0 | 0 | — |

U changes both selection and summaries. Compare slots with the corresponding trained selection-only row to isolate adding summaries with five or six extra positions. A fixed two false yes answers relative to selection A. B changed none. Both trained slot variants said yes to **all eight bicycle riding questions**, including all four negatives. Full LLaVA missed all four negative horse questions. These category effects are a warning about shortcuts. Text alone said yes for riding a bicycle and no for riding a horse. The pairs share wording and noun categories but differ in viewpoint and scene. Only clear positives and negatives were included. No ambiguous group was scored. This pilot does not isolate pushing from other non-riding activities.

**Fixed initial answers, matched 150 patches.** Each selector's LLaVA answer with slots is held fixed across checkers. The checker sees the proposition and its own summaries plus selected indices. It does not see the output text. A verdict replaces the initial answer with yes, no or abstention. A filter can only suppress a yes. Neither policy runs another language-model pass. The following numbers refer to riding only.

| Select → check | Initial /16 | Verdict /16 | Fixed | Regressed | Of which lost to abstention | Verdict abstain | Filter /16 | Filter abstain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A → A | 11 | 7 | 4 | 8 | 7 | 8 | 4 | 12 |
| A → B | 11 | 8 | 5 | 8 | 4 | 4 | 3 | 13 |
| B → A | 10 | 7 | 4 | 7 | 6 | 8 | 3 | 13 |
| B → B | 10 | 8 | 6 | 8 | 4 | 4 | 2 | 14 |

Each verdict and filter had 0/8 false yes and **0/8 complete pairs**. The filters made zero corrections. Verdict fixes came with more regressions, including abstentions. Shared verdicts fixed 10 and regressed 16, crossed fixed 9 and regressed 15. Both finished with 15/32 correct across repeated observations. Object checks yielded the same aggregate outcomes as in the CPU table. The initial 32/32 meant the only changes were lost correct answers. The two seeds share data, supervision and encoder. This is a matched patch crossover, with extra read cost for a different checker. It cannot establish independence, causal error correlation, statistical significance or novelty.

**One pair for a viva.** In verification/relations-answers.csv look at pair 2. On 73921e2a5ad56feb the person rides a horse. On 3f753237756c42a9 a person and horse are present without riding. Both ask “Is a person riding a horse?” A selected 150 patches. Selection alone answered yes to both. Adding six slots changed the negative answer to no. Checker A abstained on the positive and rejected the negative, losing the complete pair. Checker B rejected both. This shows why the number of accepted false claims alone can be misleading. The CSV's Y/N/- are yes, no and abstain. AA through BB are checker verdicts. Empty pair fields denote object probes.

**Actual work.** Each question shares a projected bank across the visual variants. Question order follows the manifest. Variant order rotates. A layer-zero hook asserts the full input length including text. Selection passes exactly 150 real patch vectors, and the slots variants add four general plus one or two concept vectors. The reported 155/156 exclude text. Timing uses CUDA synchronization, batch one and 48 observations per variant. Median shared image and prompt preparation was 52.54 ms. The aggregate of three reads and five checks took 9.86 ms median. Maximum reported PyTorch allocated bytes across prefills was 5,137,443,328 including weights. This excludes other process and driver allocations. Prefill excludes bank preparation, selection, packing, tokenization, downloads, file I/O and subsequent generation. There was no formal warmup or repeated latency benchmark. Do not add medians to estimate end-to-end latency or extrapolate a speedup.

### Evidence and reproduction

- Portable outputs in verification/relations-T4.txt are a transcription of the saved notebook's final text. relation/audit.py reconstructs the 48 per-probe decisions in verification/relations-answers.csv and checks **all 37 score rows** including fixes and regressions against the printed totals. verification/relations-metrics.json holds the recomputed metrics. This consistency test cannot detect a transcription swap that preserves every total.
- The original GPU archive could not be independently retrieved for this release. This branch includes transcribed decisions, aggregate timings and scores. GPU margins, dense maps and individual timings require a rerun. CPU and GPU precision may differ.
- Download [the input notebook](../EviSlot-Relations-T4.ipynb), import into Colab using a free T4 and run all cells. Save the last cell’s compact output archive. For dense GPU maps save results/gpu/gpu_rows.json under the temporary directory printed by the restore cell. Disconnect and delete the temporary runtime when done.
- The [manifest](../relation/manifest.json) credits each original photographer by the published author name, title, source URL and license. The project converted Google Open Images bounding boxes to grouped entity boxes and added its own binary labels. No original photographs are distributed.

From a clean checkout, use Python 3.12. The CPU feature step requires byte-range support from the pinned Hugging Face checkpoint server. Use a fresh cache directory if changing model, image geometry or code. Keep the original results/real directory intact.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r slots/requirements.txt pillow==13.0.0 requests nbformat
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m unittest -q
(cd live && python -m unittest -q)
python -m relation.audit
cmp results/audit/answers.csv verification/relations-answers.csv
cmp results/audit/metrics.json verification/relations-metrics.json
python restore_readers.py
python -m relation.frozen results/images results/banks
python -m relation.train --out results/refit
mkdir -p results/recheck
cp results/real/A.pt results/real/B.pt results/real/train.json results/recheck/
python -m relation.train --out results/recheck --eval-only
python -c "import json, pathlib; load=lambda f: json.loads(pathlib.Path(f).read_text()); assert load('results/recheck/evaluation.json')['summary']==load('verification/relations-cpu-evaluation.json')['summary']"
python build_relation_notebook.py
```

The builder packages results/real and overwrites the generated notebook. Run it in a disposable checkout. In a separate CUDA environment with an appropriate GPU build of PyTorch, the equivalent inference commands are below. Run only where allowed and free. Versions of Accelerate and bitsandbytes were constrained by range, with exact installed versions unrecorded. Hardware and dependency differences can change answers near a threshold.

```bash
python -m pip install -r slots/requirements.txt requests 'bitsandbytes>=0.46,<0.50'
python -m relation.generate --model llava --weights results/real --out results/gpu
```

**Checks.** The 28 project tests include six checks for the locked split, evidence binding and crossover, missing evidence, decoder paths, pair scoring and transcription consistency. Six Live policy tests run separately. The random tiny model exercised the complete 48-prompt, seven-variant notebook path for mechanics only. Only the T4 measurements above use the full language model on the real test set.

### Resume here

Keep all 40 images out of future external tests. Freeze a larger independent dataset before looking at outcomes, deduplicate by original URL, IDs, content and near-image similarity, and have at least two reviewers label matched riding, walking alongside, pushing and ambiguous scenes. Balance across object, question and background. Review disagreements without model outputs. Hold out a separate development set to calibrate the three-way decision and compare at matched answer coverage. Never retune against these 16 test photos.

1. Retain shared A→A as the baseline. Repeat the reversed crossover across seed pairs. Evaluate checker error conditional on generator error and planned visual omissions, along with pair accuracy, false yes, wrong no, coverage, fixes and regressions. Bootstrap by independent image pair. Measure incremental compute for the second read.
2. For omission tests, deliberately remove annotated regions while controlling the number of retained patches. Check leakage through summary tokens. Separately evaluate true negatives. Measure a one-step reread against full evidence and a no-retry control. Only then consider enabling recovery or the earlier lesion and joint training objectives.
3. Consider [R-Bench paper](https://proceedings.mlr.press/v235/wu24l.html) and [data instructions](https://github.com/mrwu-mac/R-Bench#data) after checking license, overlap and label compatibility. Review primary sources for Woodpecker and RelCheck before any originality claim. No literature priority or external evaluation is asserted.

**Plain-language summary.** We trained small readers to point to useful parts of real photos, saved their summaries and handed fewer visual vectors to a frozen language model. Recognizing both things was easy here. Deciding what the person was doing was harder. The checker often avoided errors by withholding useful answers. The next experiment must test that tradeoff on new images.
