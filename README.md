# EviSlot Live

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
