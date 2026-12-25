"""Open every tab of the shell, run its model and save a screenshot.

    uv run --with playwright python tests/browser_shell.py [URL or HTML file] [folder]

Defaults to the server at http://127.0.0.1:8765/. Pass standalone/processlab.html
to check the page that needs no server.
"""

import re
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

APPS = ("spraydryer", "granulator", "beltdryer")


def check(page, folder):
    """Run every tab, then confirm that results outlast a change of tab."""
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    for app in APPS:
        tab = page.locator(f"#tab-{app}")
        tab.click()
        expect(tab).to_have_attribute("aria-selected", "true")
        assert page.url.endswith("#" + app)
        frame = page.frame_locator(f"#frame-{app}")
        expect(frame.locator("html")).to_have_class("embedded")
        expect(frame.locator("header h1")).to_be_hidden()
        status = frame.locator("#status")
        if app == "spraydryer":
            # Its default run starts with the page and takes minutes. Seeing it march is enough.
            expect(status).not_to_have_text("Ready", timeout=60_000)
            expect(frame.locator("main")).not_to_have_attribute("inert", "")
            page.wait_for_timeout(8000)
            expect(status).not_to_have_text(re.compile("fail|error", re.IGNORECASE))
        else:
            run = frame.locator("#run")
            expect(run).to_be_enabled(timeout=30_000)
            run.click()
            expect(status).to_have_text("Complete", timeout=120_000)
        if folder:
            page.screenshot(path=folder / f"{app}.png")
    # A finished run survives a visit to another tab, and hidden frames stay loaded.
    page.locator("#tab-granulator").click()
    expect(page.frame_locator("#frame-granulator").locator("#status")).to_have_text("Complete")
    expect(page.locator("#frame-granulator")).to_be_visible()
    expect(page.locator("#frame-beltdryer")).to_be_hidden()
    if folder:
        page.screenshot(path=folder / "back.png")
    assert not errors, errors


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765/"
    if "://" not in target:
        target = Path(target).resolve().as_uri()
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1500, "height": 950})
        page.goto(target)
        check(page, folder)
        browser.close()
    print("Shell checks passed")
