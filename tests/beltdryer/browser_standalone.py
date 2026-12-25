"""Optional Chromium smoke test. Run with Playwright and a fresh browser profile."""

import json
import re
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).parents[2]


def check(page, url):
    """Drive the standalone page and check what it shows."""
    errors = []
    requests = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda r: requests.append(r.url) if r.url.startswith("http") else None)
    ui = page.locator
    page.goto(url)
    expect(ui("#design")).to_have_value("default")
    ui("#openTheory").click()
    expect(ui("#topics button")).to_have_count(ui("#theory h3").count())
    ui("#topics button").last.click()
    expect(ui("#theory h3").last).to_be_in_viewport()
    ui("#closeTheory").click()
    expect(ui("#theory")).to_be_hidden()
    # The page opens on the flowchart. An edit brings up the bed, a price does not.
    expect(ui("#flowView")).to_be_visible()
    ui("[data-tab=costs]").click()
    ui("#costs input").first.fill("0.1")
    ui("#costs input").first.press("Tab")
    expect(ui("#flowView")).to_be_visible()
    ui("[data-tab=solids]").click()
    expect(ui("#psd rect[rx]")).to_have_count(8)
    ui("#solids label:has-text('Size classes') input").fill("9")
    ui("#solids label:has-text('Size classes') input").press("Tab")
    expect(ui("#psdInfo")).to_contain_text("9 size classes")
    expect(ui("#bedView")).to_be_visible()
    expect(ui("#cells")).to_have_text("Case preview")
    assert "isotherm" not in ui("#solids").inner_text()
    ui("#file").set_input_files(ROOT / "examples/beltdryer/sieve-table.json")
    expect(ui("#design")).to_have_value("")
    ui("#run").click()
    expect(ui("#status")).to_have_text("Complete", timeout=30000)
    expect(ui("#cells")).to_contain_text("5 size classes")
    expect(ui("#byClass rect")).to_have_count(5)
    expect(ui("#charts .chart")).to_have_count(3)
    expect(ui("#chart0")).to_be_visible()
    ui("#economyTab").click()
    expect(ui("#results #economics")).to_be_visible()
    expect(ui("#economics")).to_contain_text("€/kg")
    ui("[data-tab=feed]").click()
    ui("#feed input").first.fill("2900")
    ui("#feed input").first.press("Tab")
    expect(ui("#status")).to_have_text("Inputs changed")
    expect(ui("#cells")).to_contain_text("Previous run")
    ui("#feed input").first.fill("3000")
    ui("#feed input").first.press("Tab")
    expect(ui("#status")).to_have_text("Complete")
    # A reload restores the inputs and the run, and opens on the flowchart again.
    page.reload()
    expect(ui("#status")).to_have_text("Complete")
    expect(ui("#flowState")).to_have_text("Solved flows")
    ui("#view").select_option("section")
    expect(ui("#ticks span")).to_have_count(5)
    ui("#phase").select_option("air")
    ui("#field").select_option("pressure")
    expect(ui("#scaleTitle")).to_contain_text("Pa")
    ui("#mesh").check()
    expect(ui("#overlay .mesh")).to_have_count(1)
    ui("#sensitivityTab").click()
    expect(ui("#sensitivities .hint")).to_be_visible()
    ui("#sensitivityTab").press("ArrowRight")
    expect(ui("#costResults")).to_be_visible()
    ui("#economyTab").press("ArrowRight")
    expect(ui("#profiles")).to_be_visible()
    expect(ui("#profilesTab")).to_be_focused()
    ui("#monitor summary").click()
    expect(ui("#balances")).to_contain_text("Heat supplied")
    ui("#flowsTab").click()
    expect(ui("#view")).to_have_value("flowchart")

    linked = url + "?design=recovery&view=flowchart"
    page.goto(linked)
    expect(ui("#design")).to_have_value("recovery")
    expect(ui("#flowView")).to_be_visible()
    expect(ui("#flowState")).to_have_text("Case preview")
    expect(ui("#flowDiagram text.reuse")).to_have_text(["30%", "30%"])
    expect(ui("#flowDiagram text.fresh").first).to_have_text("Fresh 20%")
    ui("#flowDiagram button").last.click()
    expect(ui("#flowZone")).to_have_value("3")
    expect(ui("#flowDetails .reuse span")).to_have_text(["To Zone 1", "To Zone 2"])
    ui("[data-tab=solver]").click()
    ui("#method").select_option("adjoint")
    ui("#run").click()
    expect(ui("#status")).to_have_text(re.compile("Running|Sensitivities"))
    ui("#run").click()
    expect(ui("#status")).to_have_text("Stopped")
    ui("#run").click()
    expect(ui("#status")).to_have_text("Complete", timeout=30000)
    expect(ui("#flowsTab")).to_have_attribute("aria-selected", "true")
    ui("#airPaths").uncheck()
    expect(ui("#flowDiagram text.reuse").first).to_be_hidden()
    expect(ui("#flowDiagram .wet").first).to_be_visible()
    ui("#particlePaths").uncheck()
    expect(ui("#flowDiagram text.reuse").first).to_be_visible()
    expect(ui("#flowDiagram .wet").first).to_be_hidden()
    ui("#particlePaths").check()
    ui("#zonesTab").click()
    expect(ui("#zoneTable")).to_be_visible()
    expect(ui("#zoneTable th[scope=col]")).to_have_count(4)
    expect(ui("#zoneTable")).to_contain_text("Loading out")
    expect(ui("#flowState")).to_have_text("Solved flows")
    expect(ui("#flowDiagram .wet")).to_have_count(3)
    cooler = ui("#flowData .reuse strong").all_inner_texts()
    ui("#flowZone").select_option("0")
    expect(ui("#flowData .reuse")).to_contain_text("From Cooler")
    ui("#view").select_option("section")
    expect(ui("#overlay .wire")).to_have_count(2)
    ui("#exhaust").uncheck()
    expect(ui("#overlay .wire")).to_have_count(0)
    ui("#field").select_option("class2")
    ui("#station").fill("20")
    expect(ui("#scaleTitle")).to_contain_text("class")
    expect(ui("#profile > path").first).to_be_visible()
    ui("#view").select_option("flowchart")
    ui("#sensitivityTab").click()
    expect(ui("#sensitivityInfo")).to_contain_text("%/%")
    expect(ui("#tornado")).to_contain_text("Zone 1 · Air temperature")
    relative = ui("#tornado").text_content()
    ui("#sensitivityUnit").select_option("unit")
    expect(ui("#sensitivityInfo")).to_contain_text("kg/kg/%")
    assert ui("#tornado").text_content() != relative
    ui("#sensitivityOutput").select_option("*")
    ui("#tornado text", has_text="Cost per product").click()
    expect(ui("#sensitivityOutput")).to_have_value("specific_cost")
    expect(ui("#tornado")).to_contain_text("Heat source")
    expect(ui("#sensitivities .hint")).to_be_hidden()
    ui("#showHeat").click()
    expect(ui("#view")).to_have_value("section")
    expect(ui("#sensitivityTab")).to_have_attribute("aria-selected", "true")
    ui("#sensitivityOutput").select_option("heater")
    expect(ui("#scaleTitle")).to_contain_text("Heater duty · kW per % of heater duty")
    ui("#profilesTab").click()
    expect(ui("#profileTitle")).to_have_text("Heat influence by layer")
    with page.expect_download() as downloaded:
        ui("#saveResults").click()
    results = json.loads(downloaded.value.path().read_text())
    assert results["summary"]["sensitivities"]["residual"] < 1e-8
    assert len(results["frames"]) == 92
    zones = results["summary"]["zones"]
    assert len(zones) == 4
    # Inlet percentages are relative to the receiving zone. The source
    # has a different air rate, so its exhaust splits must be recomputed.
    assert len(cooler) == 2
    for target, text in zip(zones, cooler, strict=False):
        share, rate = text.split("%")
        expected = 0.3 * target["air"]
        assert abs(float(share) - 100 * expected / zones[-1]["air"]) < 0.01
        assert abs(float(rate.split()[0].replace(",", "")) - expected) < 0.1
    assert results["summary"]["moisture"] == results["frames"][-1]["moisture"]

    ui("#view").select_option("flowchart")
    ui("#design").select_option("turned")
    expect(ui("#flowState")).to_have_text("Case preview")
    expect(ui("#flowDiagram .wet")).to_have_count(0)
    expect(ui("#flowDiagram .transfer")).to_have_text("Mix bed")
    ui("#design").select_option("cascade")
    expect(ui("#flowDiagram text.reuse")).to_have_text(["70%", "70%"])
    ui("#design").select_option("fresh")
    expect(ui("#flowDiagram text.recycle")).to_have_count(0)
    expect(ui("#flowDiagram text.fresh")).to_have_count(3)

    page.goto(url)
    with page.expect_download() as downloaded:
        ui("#save").click()
    assert json.loads(downloaded.value.path().read_text())["distribution"] == "table"
    assert not errors, errors
    assert not requests or url.startswith("http")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else (ROOT / "standalone/beltdryer.html").as_uri()
    with sync_playwright() as playwright:
        # Installed Chrome matches any Playwright release.
        browser = playwright.chromium.launch(channel="chrome")
        try:
            check(browser.new_page(), target)
        finally:
            browser.close()
