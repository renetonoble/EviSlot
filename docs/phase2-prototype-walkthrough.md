# EviSlot Phase II · explain one answer from start to finish

[Open the notebook](../EviSlot_Phase_II.ipynb) · [Inspect real CPU scores](../verification/phase2-cpu.json) · [Inspect the earlier baseline run](../verification/colab-t4-pilot.json)

**The central idea** is to ask which parts of a picture matter for one question, let a model answer from a limited view, and reveal more if a separate visual check gives us reason to doubt the answer. The evidence map stays the same throughout one question. The set of visible pixels can grow.

## What we can show today

The baseline at [5a49626](https://github.com/renetonoble/EviSlot/commit/5a496267160a93cb47b089808f91084dc909aa57) ran ordinary LLaVA 1.5 on six synthetic drawings. Its two prompt routes agreed on input tensors and generated tokens. It answered all six correctly. That earlier result has no masked inputs.

We ran the new notebook in **maps** mode with real CLIP on CPU. We also ran its **owl_probe** function separately on the original six drawings and tried alternate CLIP questions on each positive drawing. No LLaVA generation was run in those CPU checks. The complete answer and recovery flow has been exercised with **mock** outputs. The real five-condition answer comparison still needs a GPU run. Never mix the previous baseline accuracy with new masked outputs in a results table.

[The Phase I notebook](https://github.com/VDeepak05/MMRL_Hallucination_Reduction/blob/6a3de59f8fe01a86bbf4cf21d1dca308875053eb/Token_Pruning/RQ1_RQ2_CLIP_Prototype.ipynb) explored region masking and detection. [A subsequent change](https://github.com/VDeepak05/MMRL_Hallucination_Reduction/commit/644516b2e052a5b64e673e5371783aa33b2a0290) replaced that file with a CROP demo. The team also has separate alignment and verification work. This notebook builds a small shared experiment from the verified private baseline. It does not import those pipelines, modify a decoder layer, or train a projector.

### One real example and its negative control

![Real cat-present map, selected pixels and random pixels](../verification/phase2-cat-present.png)

![Real cat-absent map, selected pixels and random pixels](../verification/phase2-cat-absent.png)

Read the panels from left to right. The **second** is the map. The **third** is what the selected-view model will actually receive. The orange overlay and numbers are for people only. Look at the blank wall in the second example. Its top row is bright even though no cat exists.

| CPU measurement | Cat | Chair | Ball |
| --- | ---: | ---: | ---: |
| Selected cells on positive | 10, 6, 5, 7 | 10, 5, 9, 6 | 10, 5, 6, 9 |
| Target pixels retained by selection | 87.28% | 100% | 100% |
| Target pixels retained by one seeded random draw | 0% | 0% | 0% |
| OWL-ViT score on positive | 0.6097 | 0.6075 | 0.6740 |
| OWL-ViT score on negative | 0.0025 | 0.0015 | 0.0015 |

All three targets are central and one random draw missed all three. A fixed **center four** mask could do very well here. Suggest it as another control before claiming that the text makes selection better. These are pixel-overlap and detector measurements. They say nothing yet about the accuracy of a generated answer.

## Reproduce the run

1. Download the private notebook. In Colab choose **File → Upload notebook**. It already includes the six PNGs, manifest and relevant baseline functions. There is no need to provide a GitHub token.
2. Start a fresh session. Leave `MODE = "mock"` and run all cells. Expect a simulation label, six case lines, metrics and a ZIP in the runtime's results directory. Run the final cell with `INDEX = 0`, then 1, then 2. Explain why one case skipped recovery.
3. To reproduce the heatmaps, start a fresh CPU session with `MODE = "maps"`. Use PyTorch 2.6+ with Pillow 10.1+ and IPython. The notebook installs Transformers 4.57.6 and Accelerate and downloads CLIP. If prompted to restart, restart and rerun from the beginning. Check that the printed mode is MAPS. No answer traces are expected.
4. For answers use a fresh **free CUDA GPU** session with enough memory for 7B FP16 weights and generation, and sufficient disk space for multiple checkpoints. Choose `MODE = "real"` and run all cells. CLIP and the detector run on CPU in sequence and are released before LLaVA loads. LLaVA uses the baseline revision and streams weights to the GPU. If memory is insufficient, save the available maps and retry on a suitable free runtime. Do not silently switch to smaller or quantized weights during a comparison.
5. Download the ZIP from the Files pane before disconnecting. Open `report.json` for settings, versions, labels and results. Each numbered directory contains PNG views and `concept-map.json`. In answer modes, inspect `trace.json`, `case.png`, `recovery.png` and `random_retry.png`. Make sure every screenshot includes the mode. A partial run without a report is incomplete.

For a local check, install Pillow 10.1+ in a Python 3.10+ environment and run `python -m unittest -v` from the repository root. The tests read the notebook itself. They check that its embedded image bytes and baseline logic match the original files. After a code change, clear stale notebook outputs, rerun the tests and run the notebook from a fresh session.

## Follow case 0 through the code

### A. Load the picture and extract the concept

`read_image` decodes the embedded file into a 384 × 384 RGB image. `samples` contains only pixels and a question. Neither the label nor the filename goes into the inference functions. This matters because the file name itself contains the answer.

`concept("Is there a cat?")` returns **cat**. A strict pattern also allows chair and ball. A question about a cat behind a sofa raises an error. That would require two objects and a spatial relation. The current one-concept row cannot answer it.

### B. Build the shared evidence map

`evidence` numbers cells from the top left. Each is 96 × 96 pixels.

```text
 0   1   2   3
 4   5   6   7
 8   9  10  11
12  13  14  15
```

Cell 10 begins at x = 192, y = 192 and ends just before 288 on both axes. The crop passed to `clip_scorer` extends from 144 to 336 along each axis. That extra context lets CLIP see more than a fragment. It also means a cell can score highly because of its neighbor. At borders the crop is clipped and resized to a square, which can distort shape.

CLIP turns the crop and “a drawing of a cat” into equal-length lists of numbers called embeddings. Both have length one in the geometric sense. Multiply matching components and sum them to get their cosine similarity. Two identical directions give 1 and perpendicular directions give 0. A score of 0.323 does **not** mean a 32.3% chance of a cat. See [CLIP's reference implementation](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/clip/modeling_clip.py).

The map contains the concept, all 16 boxes, context crops' coordinates, scores and sorted IDs. On this real image, cell 10 scored 0.32293, cell 6 scored 0.31973, cell 5 scored 0.30012 and cell 7 scored 0.29092. On the **same pixels**, asking about a chair changed the top four to 2, 9, 10, 5. This shows that the question affects the ranking. It does not establish that a chair is present.

### C. Select and align (RQ1 and RQ2)

`save_map` keeps the first four IDs, records the random control, and saves both with the same map. `masked` starts with neutral gray and copies only the selected 96 × 96 cells from the original image. Four out of sixteen expose 25% of the pixels. All 384 × 384 pixels, including gray ones, still enter the image processor. True token pruning would change the sequence of features processed inside the model. To claim efficiency we would need measured token counts, memory and end-to-end timings including scoring and retries.

RQ1 asks which cells to retain. RQ2 asks which regions are linked to the word “cat”. In this limited prototype both come from the same score row. The association includes all the candidate scores and coordinates, while selection makes a hard cutoff. This is a coarse alignment proxy with no learned word-to-patch training. `heatmap` rescales colors independently per image. A negative image still has a maximum. Equal values are sorted by ID.

### D. Generate, verify and retry (RQ3)

`run_answers` computes a separate full-image [OWL-ViT detection](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/owlvit) per object name. It has no access to CLIP scores, LLaVA replies or labels. We cache its highest score and box. The detector and CLIP can still share biases, and the detector gets a privileged full view. A small score cannot prove absence.

`infer` asks the selected view first. For a real run, `StreamedLlava` inherits the baseline's `evaluate`, `prepare` and `generate_ids`. Each call uses the same chat template, “Answer only yes or no.” instruction, greedy decoding and eight-token limit. `normalize` accepts isolated yes or no with optional period or exclamation. A reply such as “Yes, a cat” stays invalid.

| What comes back | When does check flag it? | Why? |
| --- | --- | --- |
| Invalid | Always | The required binary reply was missing. |
| Yes | Score below 0.15, no box, or center outside visible cells | Evidence for presence is weak or may be hidden. |
| No | Score at least 0.05 | A visible object might have been overlooked. |

The thresholds are provisional. In the middle interval either reply triggers a retry. A box center is only a rough overlap check. The detector does not see what the language model attended to.

**Real measurements, hypothetical answers.** The real cat detection scored 0.6097 and its center was near (219, 195), inside selected cell 10. A hypothetical “yes” would pass. A hypothetical “no” would trigger one retry adding 11, 9, 2 and 1 from the saved ranking. We have not measured either LLaVA answer here.

**Actual mock trace.** In a different run the mock ranking selected 5, 4, 6 and 3. `mock_answer` returns “Yes” when more than half the pixels are gray. The scripted cat probe scored 0.08. That triggered weak support for yes. The retry added 7, 2, 8 and 1. At half gray the script replied “No”, which the same probe still flagged as a possible miss. The trace preserved that unresolved flag. Since case 0 contains a cat, the retry harmed the answer. The script tests the logic and has no capacity to recognize objects.

The retry stops after one additional view. `remaining_flag` preserves disagreement. The policy reports the second reply even if unresolved, so the evaluation cannot hide failures. A second retry control starts from the **same** first view, uses the same trigger, and adds four random dropped cells. No retry means both policies reuse the first reply. Neither the full-image answer nor the expected answer decides whether to retry.

### E. Score the experiment (RQ4)

| Condition | Model input | Comparison |
| --- | --- | --- |
| full | Original image | Rerun the baseline in the same session |
| random | Four seeded random cells | Same visible area as selected |
| selected | Top four CLIP cells | Effect of selection alone |
| recovery | Selected plus next four when flagged | Effect of the complete policy |
| random_retry | Selected plus four random dropped cells when flagged | Does map order matter when restoring equal area? |

`paired_coverage` subtracts each absent drawing from its present partner **after** inference. It divides the changed pixels retained by all changed pixels. For the cat, 6,560 of 7,516 changed pixels remained. This shortcut requires identical backgrounds. For natural images use annotated masks or boxes. Never use the subtraction as an input to the selector.

`evaluate` compares answers with the gold labels only after predictions are complete. Accuracy divides correct answers by six, including invalid replies in the denominator. False yes counts predicted presence on absent cases. False no counts missed positives. Count invalid separately. Fixed and harmed compare each retry policy to the same initial answer. Unresolved counts cases that still fail the check. Reporting both fixes and harms prevents a net score from hiding regressions.

The first random control shares a seed within each pair. The retry control samples without replacement from unselected cells. In total the notebook makes three generations per case plus two per flagged case, including the experimental control. The comparison is deliberately small. A random mask can get lucky or unlucky. Report several seeds and include a center mask on more varied images before making comparative claims.

## Reproduce the two extra CPU checks

Run this optional cell after a **maps** run. It uses the notebook's functions and only the original images. The saved [CPU record](../verification/phase2-cpu.json) lists all scores and SHA-256 weight identifiers. We loaded public checkpoint files locally, so automatic revision fields were null. Model updates or package differences could change close rankings.

```python
probe = owl_probe()
for im, q in samples:
    print(q, probe(im, concept(q)))
del probe
gc.collect()
score = clip_scorer()
for im, original in samples[::2]:
    for _, alternative in samples[::2]:
        result = evidence(im, alternative, score)
        print(original, alternative, result["ranked"][:4])
del score
```

## Viva practice

**Why a single map?** It makes each decision traceable. The same IDs explain what we kept and what we later restored. A bad map can also repeat its error, which motivates the independent check and random retry.

**Why can an empty image get a bright heatmap?** Ranking always gives a best candidate, and the display stretches the range. The color does not say the object exists.

**Why use another model if the aim is efficiency?** The detector tests consistency in this first experiment. It adds work. The value of that work still needs measurement against simpler checks.

**Did recovery reduce hallucinations?** That is unanswered. Look for fewer false yes replies on negatives, but also measure misses, invalid replies and harmed answers. The mock path can illustrate these counts only.

**Is the method novel?** We have built a testable integration. Novelty needs a literature comparison and controlled experiments. Neither follows from a successful demonstration.

**What did you personally contribute?** Identify which decisions you made, which code was generated with assistance, what you ran yourself and what you verified. Demonstrate a change and explain the result.

## Exercises for every teammate

1. Cover the selected panel on the cat example. Use the printed grid and four IDs to sketch which part of the cat survives. Check your sketch against the saved view.
2. Keep the image fixed and change only the noun using the optional cell. Decide whether the new maximum proves presence. Explain the answer using the negative example.
3. In a fresh mock run change KEEP from four to two and leave EXTRA at four. Predict whether the mock reply after a retry will change. Six of sixteen visible cells still leave more than half gray.
4. Set a fictional detector score of 0.10. Explain why both yes and no trigger the check. Then try 0.20 with the object center outside the visible cells.
5. Before the next review, design a matched test with off-center targets, absent objects, clutter and multiple random seeds. Choose thresholds using separate validation images. Freeze them before evaluating the held-out set.
