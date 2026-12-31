# EviSlot Live

Open [the local app](http://127.0.0.1:8765/) on your own computer. Choose a picture, drop it into the window or paste it. Type a question and press Enter. Shift+Enter inserts a line break. Switch images with **Change image**. **Save trace** is optional and downloads a JSON file with the question, replies, coordinates, scores, decisions and elapsed time. The image is excluded.

This is a local research prototype. It uses Qwen3-VL 2B via Ollama for generation, CPU CLIP ViT-B/32 for selection and CPU OWL-ViT B/32 as a separate detector. The prior synthetic Colab comparison used LLaVA 1.5 7B. These are different experiments.

## Run locally

Follow the [quick start](../README.md) in the repository root. Run the following commands from the `live/` directory. The first two commands are for setup and the optional demo pictures. You can ask about your own images without downloading the demo pictures.

```sh
./setup.sh
.venv/bin/python get_examples.py
./run.sh
```

Open the loopback link above and keep the terminal running. Press Ctrl+C to stop. For later sessions just run `./run.sh`. Images and prompts are processed on this computer. The trace export includes the question and replies. Share only records that are safe to disclose.

- If Ollama is unavailable, check `ollama list`. If no daemon is running, start `ollama serve` in another terminal on loopback. The expected model is `qwen3-vl:2b`.
- If only the full-image answer appears, read the notice. Re-run `.venv/bin/python weights.py` if CLIP or OWL-ViT is missing. Run `.venv/bin/python -m unittest -v` to check policy wiring.
- First use loads weights. One question runs at a time. The app does not store an upload history. A saved trace may contain sensitive text. Keep it private.
- The browser accepts locally decodable raster images up to 25 MB. It keeps one frame and scales the long side to at most 1,024 pixels, which can lose fine print. Unsupported formats should be exported as JPEG or PNG. The text field accepts up to 1,000 characters. CLIP sees at most 77 tokens, and generation is capped at 256 tokens.

## Two-minute guide

1. **Start live.** Upload `examples/coffee.png` or a picture you just took. Ask “What drink is shown, and what is it served in?” The full-image answer is generated first. This is a control that never chooses which patches to reveal.
2. **Show the connection.** Switch between Original, Heatmap and Selected. Click a tile score under Query → regions. Change the question, for example “Is there a spoon?” The image stays fixed while the text fed to CLIP changes. The heatmap is relative within a single question.
3. **Challenge an answer.** Explain the initial masked reply and read the exact object claim, detector score and decision. A weak detection cannot prove the object is absent. Unsupported assertions are unassessed. A flagged initial claim adds four tiles once. Compare initial and final replies, then the separate full-view control. Never describe a changed reply as a correction without checking the photo.
4. **Change the image.** Upload `examples/astronaut.png` and ask “What is the person wearing?” The detector can assess a person mention, not the clothing description in general. Show the earlier pilot table for a measured counterexample to the claim that recovery always helps.

## How the four questions connect

**RQ1 · Selection.** In `vision.py`, `evidence` divides an arbitrary rectangular input into a 4 × 4 grid. Grid boundaries are rounded down, so tile areas can differ slightly. Each crop adds half a tile of context on each side and is resized to 224 × 224. CLIP compares normalized text and crop vectors by cosine similarity. `select` keeps cells at or above the minimum score plus 70% of the range, clamped to 4–8 cells. This heuristic is provisional. Ties use row-major tile IDs. `mask` copies only these squares to a gray image of the original dimensions. That changes the visible content. No internal token count reduction, latency gain or memory saving is established.

**RQ2 · Grounding.** The text query is the supported single object in a simple presence question or the question itself. The named object prompt uses “a photo of …”. The app shows the actual scoring text, crop geometry, IDs and score order. This is a candidate link. A top crop can borrow context from outside its visible tile. The map cannot establish which pixels the generator relied on. A free-form prompt gets a single question-level map, not a separate learned alignment for each phrase.

**RQ3 · Hallucination check.** `claims` extracts a yes/no assertion for simple supported object questions, or up to two positive noun mentions per free-form reply. Open **How it works** for the supported vocabulary. This conservative rule skips common negations and some ambiguous words but can still misread language. OWL-ViT sees the original image and each extracted noun, without CLIP ranks or a gold label. `assess` compares the strongest candidate with the claim and visible tile set. A score is a model output, not a calibrated probability.

| Claim | Result | Retry for masked answer |
| --- | --- | --- |
| Present, score ≥ 0.15 and box center visible | Supported by detector | No |
| Present with weak or out-of-view support | Uncertain | Yes |
| Absent, score ≥ 0.15 | Contradicted by detector | Yes |
| Absent, score from 0.05 to below 0.15 | Uncertain | Yes |
| Absent, lower score | Uncertain, absence unproven | No |
| Invalid answer on a supported presence question | Uncertain | Yes |
| No supported mention | Not assessed | No |

**RQ4 · Recovery and comparison.** `experiment` asks the same generator independently on full and selected images. Only the selected answer drives recovery. If any assessed initial claim triggers, reveal the next four ranked squares and ask once more. Re-extract claims and show the final assessment even if the disagreement remains. No retry means the initial answer is retained. A change in answer alone says nothing about whether it improved. No reference labels are available for arbitrary uploads.

## Evidence and boundaries

The earlier LLaVA pilot table on the page is historical. Its six centered fixtures never triggered a retry. On twelve additional off-center questions the initial four-cell mask answered 12/12 correctly. Two retries fixed zero answers and changed one correct “no” into a false “yes”. Those historical counts are displayed separately at the bottom of the app. The new adaptive rule and lightweight model cannot be evaluated by those numbers.

The next scientific test should use separately labeled natural images, a held-out set for threshold calibration, and fixed, random and full-view controls. Count false positives, false negatives, fixes, harms, unresolved flags and extra calls. No training or general reduction in hallucination is claimed.

## Local checks

```sh
# Keep the server running in a separate terminal.
.venv/bin/python get_examples.py
.venv/bin/python -m unittest -v
.venv/bin/python browser_test.py
# Additional question in Google Chrome, when installed
.venv/bin/python local_check.py
```

The unit suite checks policy behavior with controlled inputs. Browser tests use real browser uploads and local inference, saving only public sample traces and screenshots under `verification/`. A test pass confirms execution and trace consistency, not that every answer is correct. The coffee and astronaut photos come from [scikit-image sample data](https://github.com/scikit-image/scikit-image/tree/v0.22.0/skimage/data). The pilot cat comes from [the original pilot](../pilot/cat-yes.png). No user photos are bundled.

The main browser test expects Chromium at `/usr/bin/chromium`. The optional Chrome test expects `/usr/bin/google-chrome`. The sample download script checks SHA-256 digests against the photos used in the recorded runs. The generated images, traces, local environment and weights are ignored by Git.

## Reading the [sample results](sample-results.json)

The first five records are the browser suite. The last is a separate question on the coffee photo. These are six questions on three pictures, with two repeated subjects and no reference labels. Elapsed seconds include model loading or cache reuse. They are individual observations, not a benchmark.

- For the astronaut presence question, the detector center was outside the initial view. Adding four more tiles brought it into view. The answer stayed “yes”.
- On the separate spoon question, both detected centers started outside the selected tiles. After a retry the cup gained support and the spoon remained uncertain. The answer was unchanged. The saucer color was never checked.
- The model also claimed the astronaut was wearing a helmet. The helmet is beside her. This is an example of a relation the object detector cannot check.

The source contains no saved answers used by the inference path. The example JSON is for inspection only.
