# EviSlot · model-level relation pilot

[Research log and reproduction](docs/RESEARCH_LOG.md) · [T4 notebook](EviSlot-Relations-T4.ipynb) · [48 held-out responses](verification/relations-answers.csv) · [Scores](verification/relations-metrics.json) · [Image credits](relation/manifest.json)

Two small evidence readers trained on 24 photos. We tested them on 16 other photos with frozen LLaVA-1.5-7B. Each reader selected 150 of 576 patch vectors before the first decoder layer and added five or six summary vectors. All three configurations below answered all 32 object probes correctly. Recognizing the action was harder.

| Input | Riding correct /16 | False yes /8 | Matched pairs both correct /8 |
|---|---:|---:|---:|
| Full image | 12 | 4 | 4 |
| Reader A with slots | 11 | 5 | 3 |
| Reader B with slots | 10 | 6 | 2 |

The two readers share a backbone and training data. Swapping verifiers produced no net gain in riding accuracy. Replacing answers with verifier decisions lost more correct answers than it fixed. **This small pilot does not establish reduced hallucinations, general speedup or novelty.**

### Reproduce the pilot

- **Check the reported scores on CPU.** Install dependencies in the [reproduction section](docs/RESEARCH_LOG.md#evidence-and-reproduction), then run `python -m relation.audit`. This checks the transcription against the locked labels and reported totals without downloading the backbone.
- **Run the 7B comparison.** Download [EviSlot-Relations-T4.ipynb](EviSlot-Relations-T4.ipynb), upload it to a free Colab T4 and run all cells. It embeds the trained reader checkpoints and fetches the frozen backbone and 16 public test images. Save the final output archive before disconnecting.
- **Inspect or refit.** Run `python restore_readers.py` to extract the two checksum-verified reader state dictionaries locally. See the log for training commands, [epoch losses](verification/relations-cpu-train.json), [CPU verification](verification/relations-cpu-evaluation.json) and [sample selection and licenses](docs/RESEARCH_LOG.md#milestone-1--locked-real-image-pilot).

## Earlier Live app


**Model-level experiment** · [Start the LLaVA slot experiment](slots/README.md) · [CPU mechanics and cost checks](slots/verification.json). The separate experimental CLI leaves the live app below unchanged.

Upload an image and ask a question in a browser. The app runs on your own computer. Qwen3-VL 2B answers from the full image and from selected tiles. CLIP ranks regions for the question. OWL-ViT checks supported object claims and can trigger one retry with additional tiles.

[App source and walkthrough](live/README.md) · [Sanitized example results](live/sample-results.json) · [Browser tests](live/browser_test.py)

## Quick start

Use Linux with Python 3.11–3.13, venv support, curl and [Ollama](https://ollama.com/download) running locally. The first setup downloads several GB of public weights and packages.

```sh
git clone --single-branch --branch prototype/live-evislot https://github.com/renetonoble/EviSlot.git EviSlot-live
cd EviSlot-live/live
./setup.sh
./run.sh
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/) on that computer. Keep the terminal open. On subsequent runs use `./run.sh` from the same directory. For a ZIP download use `sh setup.sh` and `sh run.sh` if executable permissions were lost.

## What the checks establish

The sample runs show the app processing uploads, scoring tiles and making retry decisions. In the astronaut example the model said the astronaut was wearing a helmet. Both objects are visible, but the helmet is beside her. The detector checks object presence only. It cannot verify that relationship.

This prototype masks pixels. It does not remove internal visual tokens or establish speedup, accuracy gains or reduced hallucinations. The earlier [integrated LLaVA pilot](https://github.com/renetonoble/EviSlot/tree/5d01dd549e3b5caad619a23549e5266a0054fb24) used a different generator and fixed mask size. Its [notebook](EviSlot_Phase_II.ipynb), [teaching notes](docs/phase2-prototype-walkthrough.md) and baseline files remain at the branch root.
