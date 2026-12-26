"""Compare the worker shipped in granulator.html with the Python model."""

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from build import page
from processlab.granulator.adjoint import sensitivities
from processlab.granulator.api import defaults
from processlab.granulator.case import Case
from processlab.granulator.train import build
from processlab.server import WEB

ROOT = Path(__file__).parents[2]
PAGE = page("granulator")
DESIGNS = defaults()["designs"]


def embedded(name):
    """Return the content of an embedded script of the standalone page."""
    return PAGE.split(f'id="embedded-{name}"', 1)[1].split(">", 1)[1].split("</script>", 1)[0]


def test_bundle():
    """Check that the page is self-contained and carries the current defaults."""
    assert not re.search(r"<script[^>]+\bsrc=|<link rel=\"stylesheet\"", PAGE)
    assert "In browser · JS" in PAGE
    assert "new Worker(" in PAGE
    assert (WEB / "common/D3-LICENSE.txt").read_text() in PAGE
    data = json.loads(embedded("defaults"))
    assert data == json.loads(json.dumps(defaults()))


def worker(*inputs: Any, task="run"):
    """Run the actual bundled worker with Node standing in for the browser."""
    if not shutil.which("node"):
        pytest.skip("Node.js not installed")
    script = """
        const self = {postMessage:record=>console.log(JSON.stringify(record))};
        const defaults = JSON.parse(process.argv[2]);
    """
    script += embedded("solver")
    script += """
        for (const input of JSON.parse(process.argv[3]))
            self.onmessage({data:{input,defaults,task:process.argv[4]}});
    """
    done = subprocess.run(
        ["node", "-", embedded("defaults"), json.dumps(inputs), task],
        input=script,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    runs, records = [], []
    for line in done.stdout.splitlines():
        record = json.loads(line)
        if record is None:
            runs.append(records)
            records = []
        else:
            records.append(record)
    assert len(runs) == len(inputs) and not records
    return runs


def compare(actual, expected, tolerance, path=""):
    """Assert that two JSON values agree, with a relative tolerance for floats."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            if key == "errors":
                assert actual[key].keys() == expected[key].keys()
                assert max(map(abs, actual[key].values())) < 1e-9, path
            else:
                compare(actual[key], expected[key], tolerance, f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        if expected and isinstance(expected[0], float):
            scale = max(map(abs, expected))
            assert actual == pytest.approx(
                expected, rel=tolerance, abs=tolerance * scale + 1e-12
            ), path
        else:
            for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                compare(a, b, tolerance, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=tolerance, abs=1e-10), path
    else:
        assert actual == expected, path


CASES = {key: entry["case"] for key, entry in DESIGNS.items()}
CASES["geometric"] = {
    "grid": "geometric",
    "classes": 150,
    "overspray": 0.1,
    "dust_return": 0.4,
    "dust_integration": 0.5,
    "wall_loss": 10,
    "interval": 0.03,
    "duration": 0.1,
}
CASES["single"] = {
    "compartments": 1,
    "mode": "continuous",
    "outlet_diameter": 0.004,
    "duration": 0.2,
    "cut_diameter": 500,
}


@pytest.mark.parametrize("name", CASES)
def test_simulation(name):
    """Check that the worker reproduces the grid and frames of the Python model."""
    raw = CASES[name]
    case = Case.read(raw)
    model = build(case)
    header, *frames = worker(raw)[0]
    assert header["case"] == case.json()
    compare(header["grid"], model.grid(), 1e-10)
    # Roundoff can change the implicit step subdivisions in the initially dry cooler.
    tolerance = 2e-5 if name == "chambers" else 1e-7
    compare(frames, list(model.frames()), tolerance)


def test_validation():
    """Check that the worker rejects invalid cases with the messages of Case.read."""
    row = {"mode": "continuous", "discharge": "weir"}
    invalid = [
        {"feed": 1},
        {"classes": 50.5},
        {"mode": "fed-batch"},
        {"spray": -1},
        {"interval": 0.0001},
        {"seed_diameter": 1990},
        {"compartments": True},
        {"grid": "geometric", "min_diameter": 1200},
        {"outlet_height": 0.001},
        row,
        row | {"chambers": [{"air": 5}]},
        row | {"chambers": [{}, {}]},
        row | {"chambers": [{"weir": "underflow"}]},
        row | {"chambers": [{"velocity": 0}]},
    ]
    for raw, records in zip(invalid, worker(*invalid), strict=True):
        with pytest.raises(ValueError) as error:
            Case.read(raw)
        # JSON numbers do not retain Python's trailing .0 on whole limits.
        message = re.sub(r"(?<=\d)\.0\b", "", str(error.value))
        assert records == [{"error": message}]
    partial = row | {"chambers": [{"name": "A"}], "duration": 0.01}
    assert worker(partial)[0][0]["case"] == Case.read(partial).json()


@pytest.mark.parametrize("name", DESIGNS)
def test_adjoint_worker(name):
    """Compare every input derivative and the window value on each design."""
    case = CASES[name] | {"duration": 0.16, "interval": 0.05, "classes": 80, "compartments": 3}
    output = "bed_temp" if name in ("bottom", "wet", "chambers") else "d50"
    if name == "cycle":
        output = "recycle_rate"
    if name == "classifier":
        output = "d50_std"
    if name in ("oscillating", "gaps"):
        output = "product_d50"
    records = worker({"case": case, "output": output}, task="adjoint")[0]
    expected = list(sensitivities(Case.read(case), output))
    assert records[:-1] == expected[:-1]
    assert records[-1]["value"] == pytest.approx(expected[-1]["value"])
    result = records[-1]["sensitivities"]
    reference = expected[-1]["sensitivities"]
    assert result["inputs"] == reference["inputs"]
    for key, x in reference["inputs"].items():
        scale = max(abs(x), 0.01)
        assert result["gradients"][output][key] == pytest.approx(
            reference["gradients"][output][key],
            rel=1e-4,
            abs=1e-6 * expected[-1]["value"] / scale,
        ), key
