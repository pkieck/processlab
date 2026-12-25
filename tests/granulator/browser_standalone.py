"""Optional Chromium smoke test. Run with Playwright and a fresh browser profile."""

import json
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).parents[2]


def check(page, url):
    """Load, run, stop and save cases in the page and check for errors and requests."""
    errors = []
    requests = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda r: requests.append(r.url) if r.url.startswith("http") else None)
    ui = page.locator
    page.goto(url)
    expect(ui("#design")).to_have_value("batch")
    ui("#openTheory").click()
    expect(ui("#topics button")).to_have_count(ui("#theory h3").count())
    ui("#topics button").last.click()
    expect(ui("#theory h3").last).to_be_in_viewport()
    ui("#closeTheory").click()
    expect(ui("#theory")).to_be_hidden()
    ui("#file").set_input_files(ROOT / "examples/granulator/bottom-spray.json")
    expect(ui("#design")).to_have_value("")
    ui("#run").click()
    expect(ui("#status")).to_have_text("Complete")
    expect(ui("#timestamp")).to_contain_text("40/40")
    expect(ui("#psd > path").first).to_be_visible()

    linked = url + "?design=gaps"
    page.goto(linked)
    expect(ui("#design")).to_have_value("gaps")
    ui("#run").click()
    expect(ui("#status")).to_have_text("Running")
    ui("#run").click()
    expect(ui("#status")).to_have_text("Stopped")
    ui("#run").click()
    expect(ui("#status")).to_have_text("Complete", timeout=30000)
    ui("#chamber").select_option("0")
    ui("#time").fill("20")
    expect(ui("#timestamp")).to_contain_text("20/120")
    with page.expect_download() as downloaded:
        ui("#saveResults").click()
    results = json.loads(downloaded.value.path().read_text())
    assert len(results["frames"]) == 121
    assert len(results["frames"][-1]["chambers"]) == 3

    page.goto(url)
    with page.expect_download() as downloaded:
        ui("#save").click()
    assert json.loads(downloaded.value.path().read_text())["nozzle"] == "bottom"
    assert not errors, errors
    assert requests == ([url, linked, url] if url.startswith("http") else [])


if __name__ == "__main__":
    target = (
        sys.argv[1] if len(sys.argv) > 1 else (ROOT / "standalone/granulator.html").as_uri()
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            check(browser.new_page(), target)
        finally:
            browser.close()
