# EviSlot · integrated Phase II pilot

**Start with [the standalone notebook](EviSlot_Phase_II.ipynb)** and [the team walkthrough](docs/phase2-prototype-walkthrough.md). Download the notebook from this private branch and choose **File → Upload notebook** in Colab. Run all cells in a fresh session. The fixtures and baseline inference functions are embedded. No GitHub credentials, Drive mount or separate uploads are required.

| Mode | What runs | What to inspect |
| --- | --- | --- |
| `mock` (default) | Offline simulation | Exercise flags, retry, no retry and metrics. All predictions are invented. |
| `maps` | Real CLIP on CPU | Compare the heatmaps and equal-area masks. No answers. |
| `real` | CPU CLIP and OWL-ViT, then FP16 LLaVA on CUDA | Compare the five conditions, including two random controls. Use a free GPU if available. |

**Scope.** This experiment hides image regions. It does not remove visual tokens or establish any speedup. The task is six synthetic yes/no object-presence cases. The prior baseline result below belongs to a different run.

Download the ZIP printed in section 8 before closing the session. Open `0/case.png` for a one-case explanation in either answer mode. Keep the mode label visible. For the offline regression suite use Python 3.10+ with Pillow 10.1+ and run `python -m unittest -v`. The suite executes the notebook cells in mock mode and checks the embedded baseline code and fixture bytes.

## CPU evidence from this branch

[See the six CPU measurements](verification/phase2-cpu.json) and [the negative example](verification/phase2-cat-absent.png). CLIP maps and the OWL-ViT detector ran on CPU. The end-to-end answer flow was tested in mock mode. The real LLaVA comparison is pending.

![Real CLIP cat map and controls](verification/phase2-cat-present.png)

## Original full-image baseline

The following notes describe the baseline at [5a49626](https://github.com/renetonoble/EviSlot/commit/5a496267160a93cb47b089808f91084dc909aa57). Its scripts and recorded results are unchanged.

First milestone for the Major Project. This code runs **unmodified LLaVA 1.5** on a tiny object-presence pilot. The proposed question-conditioned evidence map will later be shared across visual-token retention, fine-grained alignment, and claim verification/recovery. None of those three branches, or the new research hypothesis, is implemented or evaluated here.

### Run

Use Python 3.10+ and preferably a CUDA GPU with enough memory to load the 7B checkpoint. The weights are downloaded on first use. The CPU option uses float32 and is not a good fit for a laptop with limited RAM.

```sh
# No model or GPU needed for these two commands.
python -m unittest -v
python baseline.py --validate-only

# Use a fresh virtual environment for inference.
python -m pip install -r requirements.txt
python baseline.py --device cuda --parity --output results/full-image.json
```

Replace `--device cuda` with `--device auto` or `--device cpu` only on suitable hardware. Use `--revision <checkpoint-commit>` to pin the checkpoint before comparing runs. The report stores model/revision, packages, every raw reply, normalized answers, and counts of invalid replies and false positives/negatives. The stricter “yes” or “no” rule also allows one period or exclamation mark. An invalid response is scored as incorrect, never silently treated as “no.”

**Parity** means the chat-template route and the separately constructed LLaVA 1.5 reference prompt produce identical input tensors and generated token IDs. It is a plumbing check, not a model-quality or pruning result. References: [Hugging Face LLaVA usage](https://huggingface.co/docs/transformers/model_doc/llava) and [checkpoint chat template](https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/chat_template.json).

### Pilot

Three matched pairs of original synthetic drawings: cat, chair, and ball. Each pair asks the same question on images that differ only by the target object. The cat question is “Is there a cat?” The six labeled fixtures are a smoke test, not an evaluation benchmark. Regenerate them with `python make_pilot.py` after installing Pillow. Do not substitute the more complex “Is there a cat behind the sofa?” question in this pilot; spatial reasoning is a separate test.

Before adding any selection or recovery logic: run real-weight parity, visually verify labels, then add held-out real images with documented provenance and manually checked labels. Report this pilot separately from any benchmark or end-to-end EviSlot results.

### Verified run

Google Colab Tesla T4, float16, LLaVA revision `b234b804b114d9e37bb655e11cbbb5f5e971b7a9`: input and output token parity on 6/6 cases, and 6/6 correct on the synthetic pilot. See [the run report](verification/colab-t4-pilot.json). This is not a benchmark or an EviSlot architecture result.
