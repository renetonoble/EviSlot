"""Local browser test. Uses only the included non-private sample pictures."""
from pathlib import Path
import json
import sys
from playwright.sync_api import sync_playwright

base = Path(__file__).resolve().parent
out = base / "verification"
out.mkdir(exist_ok=True)
cases = [
    ("coffee", "What drink is shown, and what is it served in?"),
    ("astronaut", "What is the person wearing?"),
    ("coffee", "Is there a dog?"),
    ("astronaut", "Is there a person?"),
    ("pilot-cat", "Is there a cat?"),
]


def run(page, stem, question, number, mode):
    page.set_input_files("#upload", str(base / "examples" / (stem + ".png")))
    page.wait_for_selector("#canvas:visible")
    page.fill("#question", question)
    page.click("#ask")
    page.wait_for_selector("#timing:not(:empty)", state="attached", timeout=600000)
    if page.is_visible("#error"):
        print("Status:", page.inner_text("#error"))
    assert page.is_visible("#export"), page.inner_text("#answer")
    target = out / f"{mode}-{number}-{stem}"
    with page.expect_download() as download:
        page.click("#export")
    download.value.save_as(target.with_suffix(".json"))
    trace = json.loads(target.with_suffix(".json").read_text())
    assert trace["question"] == question and trace["full"]["text"].strip()
    print(stem, question, trace["full"]["text"], trace.get("selected",{}).get("text"),
          trace.get("check"), trace.get("retry"), trace["elapsedSeconds"], flush=True)
    if mode == "live":
        assert trace.get("done") and "notice" not in trace and "error" not in trace
        assert 4 <= len(trace["map"]["ids"]) <= 8
        assert trace["selected"]["ids"] == trace["map"]["ids"]
        assert bool(trace.get("retry")) == trace["check"]["retry"]
        if trace["check"]["retry"]:
            assert trace["retry"]["ids"] == trace["map"]["ranked"][:len(trace["map"]["ids"])+4]
        for view in ["Original", "Selected", "Detection", "Restored", "Heatmap"]:
            button = page.locator(f'[data-view="{view}"]')
            if button.is_enabled():
                button.click()
                assert button.get_attribute("aria-pressed") == "true"
        page.click("#link button >> nth=0")
        assert "cosine" in page.inner_text("#legend")
        if trace.get("retry"):
            page.click('[data-view="Restored"]')
    page.screenshot(path=str(target.with_suffix(".png")), full_page=True)
    return trace


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv)>1 else "live"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path="/usr/bin/chromium",headless=True)
        page = browser.new_page(viewport={"width":1366,"height":820})
        errors, external = [], []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: external.append(r.url) if r.url.startswith("http") and
                not r.url.startswith("http://127.0.0.1:8765/") else None)
        page.goto("http://127.0.0.1:8765/")
        page.wait_for_selector("#scope:not(:empty)", state="attached")
        page.screenshot(path=str(out / "start.png"),full_page=True)
        page.click("#about")
        page.click("#guide summary")
        assert "cat" in page.inner_text("#scope")
        page.click("#close")
        page.click(".prior summary")
        assert "one new false" in page.inner_text(".prior")
        page.click(".prior summary")
        page.set_input_files("#upload", {"name":"broken.jpg","mimeType":"image/jpeg","buffer":b"bad"})
        page.wait_for_selector("#error:visible")
        page.set_input_files("#upload", str(base/"examples/coffee.png"))
        page.wait_for_selector("#canvas:visible")
        assert page.is_disabled("#ask")
        page.click(".chips button >> nth=0")
        assert page.is_enabled("#ask")
        if mode == "preview":
            page.screenshot(path=str(out / "preview.png"),full_page=True)
        else:
            rows=[run(page, *case, i, mode) for i, case in enumerate(cases[:2] if mode=="vqa" else cases)]
            assert rows[0]["full"]["text"] != rows[1]["full"]["text"]
        for width in (1440, 1024, 780, 390, 320):
            page.set_viewport_size({"width":width, "height":800})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
            if width==390:
                page.screenshot(path=str(out/f"{mode}-mobile.png"), full_page=True)
        assert not errors and not external, (errors,external)
        browser.close()
        print(mode, "browser checks passed")
