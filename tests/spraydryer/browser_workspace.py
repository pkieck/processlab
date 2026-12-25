"""Optional browser regression. Uses a fresh browser profile.

Checks the local server by default. Pass another address, or the path of the
standalone page, to check that instead.
"""

import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check_workspace(page, url):
    """Drive the dashboard and check that the workspace survives a reload."""
    runs = []
    errors = []
    page.on("pageerror", lambda error: errors.append(error))
    page.on("request", lambda r: runs.append(r.url) if "/api/run" in r.url else None)
    ui = page.locator
    # The standalone page starts one worker per run and needs no network.
    page.on("worker", lambda worker: runs.append(worker.url))
    if url.startswith("file:"):
        page.route("http*://**", lambda route: errors.append(route.request.url))
    page.goto(url)
    expect(ui("#status")).to_have_text("Complete", timeout=300000)  # the default run
    ui("#design").select_option("jet")
    ui('[data-tab="conditions"]').click()
    ui("#inlets").select_option("1")
    ui('input[aria-label="Dry air (kg/s)"]').fill("0.157")
    ui("#mesh").check()
    ui("#phase").select_option("particle")
    ui("#quantity").select_option("particle")
    expect(ui("#component")).to_have_value("magnitude")
    ui("#component").select_option("z")
    ui('[data-panel="outlet"]').click()
    ui("#interval").select_option("step_counts")
    ui('[data-panel="droplets"]').click()
    ui("#time").fill("60")  # after the drops launch
    expect(ui("#plot [data-ray]")).to_have_count(6)
    ui("#view").select_option("spatial")
    expect(ui("#plot [data-ray]")).to_have_count(3)
    ui("#orbit").fill("-60")
    ui("#tilt").fill("45")
    ui("#rayMetric").select_option("azimuth")
    expect(ui("#trend .axisTitle")).to_have_text(["Azimuth (°)", "Flight time (s)"])
    expect(ui("#histogram .axisTitle")).to_have_text(
        ["Particle share (%)", "Water loading (kg water/kg dry solids)"]
    )
    ui('[aria-label="Monitor metric"]').first.select_option("wall_energy")
    expect(ui("#charts .chart").first.locator(".axisTitle")).to_have_text(
        ["Wall energy (kJ)", "Simulation time (s)"]
    )
    stamp = ui("#timestamp").inner_text()
    ui("#monitor summary").click()
    page.reload()

    expect(ui("#status")).to_have_text("Inputs changed")
    expect(ui("#conditions")).to_be_visible()
    expect(ui("#inlets")).to_have_value("1")
    expect(ui('input[aria-label="Dry air (kg/s)"]')).to_have_value("0.157")
    expect(ui("#mesh")).to_be_checked()
    expect(ui("#view")).to_have_value("spatial")
    expect(ui("#orbit")).to_have_value("-60")
    expect(ui("#tilt")).to_have_value("45")
    expect(ui("#rayMetric")).to_have_value("azimuth")
    ui("#view").select_option("section")
    expect(ui("#plot .axisTitle")).to_have_text(["Depth z (m)", "Signed radius (m)"])
    expect(ui("#phase")).to_have_value("particle")
    expect(ui("#component")).to_have_value("z")
    expect(ui("#interval")).to_have_value("step_counts")
    expect(ui("#timestamp")).to_have_text(stamp)
    expect(ui("#balances")).to_be_visible()
    expect(ui("#download")).to_be_enabled()
    ui("#undoDesign").click()
    expect(ui("#design")).to_have_value("default")
    ui("#openTheory").click()
    expect(ui("#topics button")).to_have_count(ui("#theory h3").count())
    ui("#topics button").last.click()
    expect(ui("#theory h3").last).to_be_in_viewport()
    ui("#closeTheory").click()
    expect(ui("#theory")).to_be_hidden()
    assert len(runs) == 1
    assert not errors, errors


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765/spraydryer/"
    if "://" not in target:
        target = Path(target).resolve().as_uri()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            check_workspace(browser.new_page(), target)
        finally:
            browser.close()
