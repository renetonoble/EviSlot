"""Upload the public coffee photograph to the laptop's loopback server via Chrome."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parent
out = root / "verification"
out.mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True)
    page = browser.new_page(viewport={"width":1440,"height":900})
    errors, external = [], []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("request", lambda req: external.append(req.url) if req.url.startswith("http") and
            not req.url.startswith("http://127.0.0.1:8765/") else None)
    page.goto("http://127.0.0.1:8765/")
    page.wait_for_selector("#scope:not(:empty)", state="attached")
    print("Status", page.inner_text("#status"),flush=True)
    page.set_input_files("#upload", str(root / "examples/coffee.png"))
    page.wait_for_selector("#canvas:visible")
    question = "What is lying beside the cup, and what color is the saucer?"
    page.fill("#question",question)
    page.click("#ask")
    page.wait_for_selector("#timing:not(:empty)",state="attached", timeout=600000)
    print("Answer",page.inner_text("#answer"),flush=True)
    if page.is_visible("#error"):
        print("Notice",page.inner_text("#error"),flush=True)
    assert page.is_visible("#export")
    with page.expect_download() as saved:
        page.click("#export")
    path = out / "laptop-coffee.json"
    saved.value.save_as(path)
    data = json.loads(path.read_text())
    assert data["question"] == question and data["full"]["text"].strip()
    print("Stages", list(data), "time", data["elapsedSeconds"],flush=True)
    if "map" in data:
        assert 4 <= len(data["map"]["ids"]) <= 8
        print("Tiles", data["map"]["ids"],flush=True)
        page.click('[data-view="Selected"]')
        page.click('[data-view="Heatmap"]')
    page.screenshot(path=str(out/"laptop-coffee.png"),full_page=True)
    assert not errors and not external,(errors,external)
    browser.close()
    assert "done" in data and "error" not in data and "notice" not in data, data.get('notice')
    assert "check" in data and bool(data.get("retry")) == data["check"]["retry"]
    print("Live Chrome upload, answer, evidence and gate passed")
