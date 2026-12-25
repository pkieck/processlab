"""Compare the worker shipped in beltdryer.html with the Python model."""

import json
import re
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest

from build import page
from processlab.beltdryer.adjoint import Adjoint
from processlab.beltdryer.api import defaults
from processlab.beltdryer.case import Case
from processlab.beltdryer.model import Belt, size_classes
from processlab.server import WEB

ROOT = Path(__file__).parents[2]
PAGE = page("beltdryer")
DESIGNS = defaults()["designs"]


def embedded(name):
    """Return the content of an embedded script of the page."""
    return PAGE.split(f'id="embedded-{name}"', 1)[1].split(">", 1)[1].split("</script>", 1)[0]


def test_bundle():
    """The page is self-contained and embeds the current defaults."""
    assert not re.search(r"<script[^>]+\bsrc=|<link rel=\"stylesheet\"", PAGE)
    assert "In browser · JS" in PAGE
    assert "new Worker(" in PAGE
    assert (WEB / "common/D3-LICENSE.txt").read_text() in PAGE
    data = json.loads(embedded("defaults"))
    assert data == json.loads(json.dumps(defaults()))


def worker(*inputs: object, task="run"):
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


# Local peaks can shift slightly when the two adaptive integrators take
# different steps. Absolute limits are in the units of the exported fields.
ABS = {
    "moisture": 0.001,
    "class_moisture": 0.003,
    "by_class": 0.001,
    "class_temp": 0.3,
    "solid_temp": 0.15,
    "gas_temp": 0.15,
    "exhaust_temp": 0.1,
    "temperature": 0.05,
    "gas_humidity": 0.0003,
    "exhaust_humidity": 0.0002,
    "exhaust_rh": 0.003,
    "gas_rh": 0.003,
    "drying_rate": 0.5,
    "bed_drop": 0.3,
    "belt_drop": 0.3,
    "pressure": 0.3,
    "velocity": 0.0003,
    "bed_height": 1e-5,
    "moisture_out": 0.00015,
    "inlet_humidity": 2e-5,
    "balance": 0.001,
    "evaporation": 0.25,
    "heater": 0.3,  # kW, see LOOSE below
    "by_layer": 0.0002,
    "moisture_max": 0.001,
    "energy": 1e-5,
    "specific_energy": 0.7,  # kJ/kg, 2e-4 as checked below
    "vent": 1.5,  # kg/h left of some 18,000 kg/h of air
    "vent_humidity": 2e-5,
}
# Heat flows in W to the same 0.3 kW as the heater duty.
HEATS = ("heat_input", "fuel_power", "powder_heat", "exhaust_loss", "unrecoverable_heat")
HEATS += ("recoverable_heat", "recoverable_sensible", "recoverable_latent")
ABS |= dict.fromkeys(HEATS, 300)
# The recirculation loop stops at a tolerance, and the two solvers can stop a few sweeps
# apart. Which sweep depends on the machine too, since Node and SciPy round differently on
# x86 and on ARM. Zone air flows and heater duties then differ by up to 3e-4.
LOOSE = 5e-4


def compare(actual, expected, key="", path=""):
    """Assert that two nested records agree within the solver tolerances."""
    # Costs per kg add up the solver differences of the heater, the product and the air.
    rel = 2e-4 if ".economics" in path else LOOSE if ".summary.zones" in path else 1e-4
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for field in expected:
            compare(actual[field], expected[field], field, f"{path}.{field}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        if expected and isinstance(expected[0], float):
            assert actual == pytest.approx(expected, rel=rel, abs=ABS.get(key, 1e-10)), path
        else:
            for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                compare(a, b, key, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=rel, abs=ABS.get(key, 1e-10)), path
    else:
        assert actual == expected, path


CASES = {key: entry["case"] for key, entry in DESIGNS.items()}
CASES["sieve"] = json.loads((ROOT / "examples/beltdryer/sieve-table.json").read_text())
CASES["rrsb"] = {
    "distribution": "rrsb",
    "layers": 3,
    "stations": 9,
    "classes": 4,
    "zones": [{"name": "Hot", "length": 1}, {"name": "Warm", "direction": "down", "length": 1}],
}
CASES["single"] = {"classes": 1, "stations": 4, "layers": 1, "zones": [{}]}


@pytest.mark.parametrize("name", CASES)
def test_simulation(name):
    """The JavaScript worker matches the Python forward solve."""
    raw = CASES[name]
    case = Case.read(raw)
    model = Belt(case)
    header, *records = worker(raw)[0]
    assert header["case"] == case.json()
    compare(header["grid"], model.grid())
    assert "error" not in records[-1], records[-1]
    expected = list(model.records())
    result = records[-1]["summary"]
    reference = expected[-1]["summary"]
    # Different adaptive steps can meet the loop tolerance one sweep apart.
    assert abs(result.pop("marches") - reference.pop("marches")) <= len(case.zones)
    compare(records, expected)
    assert result["moisture"] == pytest.approx(reference["moisture"], abs=2e-5)
    assert result["specific_energy"] == pytest.approx(reference["specific_energy"], rel=2e-4)
    # The heat balance closes as far as the recirculation loop has converged.
    assert abs(result["errors"]["energy"]) < 1e-5
    assert max(abs(result["errors"][key]) for key in ("water", "air")) < 1e-10


@pytest.mark.parametrize("name", CASES)
def test_size_distribution_on_the_page(name):
    """The chart beside the inputs shows the classes that the solver uses."""
    if not shutil.which("node"):
        pytest.skip("Node.js not installed")
    case = Case.read(CASES[name])
    library, page = (
        (WEB / file).read_text() for file in ("common/d3.min.js", "beltdryer/psd.js")
    )
    script = (
        f"const ui = {{}}, d3 = "
        f"(exports=>{{const module = 1;{library};return exports;}})({{}});"
    )
    script += page
    script += """
        const {list,passing} = psd.classes(JSON.parse(process.argv[2]));
        console.log(JSON.stringify([list,list.map(r=>passing(r.hi))]));
    """
    done = subprocess.run(
        ["node", "-", json.dumps(case.json())],
        input=script,
        capture_output=True, text=True, timeout=30, check=False,
    )  # fmt: skip
    assert not done.returncode, done.stderr[-600:]
    classes, finer = json.loads(done.stdout)
    d, share = size_classes(case)
    assert [r["d"] for r in classes] == pytest.approx(d * 1e6, rel=1e-9)
    assert [r["share"] for r in classes] == pytest.approx(share, rel=1e-6)
    assert all(a["hi"] == pytest.approx(b["lo"]) for a, b in pairwise(classes))
    assert finer == sorted(finer) and finer[-1] <= 1 + 1e-12


def test_validation():
    """The worker rejects invalid cases with the Python message."""
    invalid = [
        {"feed": 0},
        {"air_temp": 100},
        {"layers": 2.5},
        {"stations": 5.5},
        {"zones": []},
        {"zones": [{"humidity": 0.1}]},
        {"zones": [{}, {}]},
        {"zones": [{"supply": {"B": 0.5}}]},
        {"zones": [{"supply": [1]}]},
        {"zones": [{"direction": "sideways"}]},
        {"zones": [{"turn": 1}]},
        {"economics": {"price": 1}},
        {"economics": {"fan_efficiency": 0}},
        {"speed": 10},
        {"distribution": "table", "sizes": [[1000, 0]]},
        {"distribution": "table", "sizes": [[1000, 1], [1000, 2]]},
        {"zones": [{"name": "A", "recirculation": 0.6, "supply": {"B": 0.5}}, {"name": "B"}]},
    ]
    for raw, records in zip(invalid, worker(*invalid), strict=True):
        with pytest.raises((ValueError, TypeError)) as error:
            Case.read(raw)
        message = re.sub(r"(?<=\d)\.0\b", "", str(error.value))
        assert records == [{"error": message}]


def test_impossible_wiring():
    """The worker refuses impossible air wiring."""

    def case(part, back):
        return {
            "layers": 2,
            "classes": 2,
            "stations": 4,
            "zones": [
                {"name": "A", "supply": {"B": part}},
                {"name": "B", "velocity": 0.3, "supply": back},
            ],
        }

    closed, overdrawn = worker(case(1, {"A": 1}), case(0.9, {}))
    assert "without fresh air" in closed[-1]["error"]
    assert "is drawn from it" in overdrawn[-1]["error"]


@pytest.mark.parametrize("name", CASES)
def test_adjoint_matches_python(name):
    """The JavaScript adjoint matches the Python adjoint."""
    raw = CASES[name]
    if name != "single":
        raw = raw | {"layers": 3, "stations": 12, "classes": 3}
    case = Case.read(raw)
    model = Adjoint(case)
    header, *records = worker(raw, task="adjoint")[0]
    assert header["case"] == case.json()
    assert "error" not in records[-1], records[-1]
    expected = list(model.records())
    a = records[-1]["summary"].pop("sensitivities")
    b = expected[-1]["summary"].pop("sensitivities")
    compare(records, expected)
    assert a["inputs"] == b["inputs"]
    assert a["residual"] < 1e-8
    assert a["gradients"].keys() == b["gradients"].keys()

    def scaled(line):
        return [line[k] * (abs(v) or 1) for k, v in b["inputs"].items()]

    for output, gradient in b["gradients"].items():
        ref = scaled(gradient)
        assert scaled(a["gradients"][output]) == pytest.approx(
            ref, abs=max(map(abs, ref)) * 2e-6 + 1e-11
        )
        assert len(a["heat"][output]) == len(records) - 1
        for row, reference in zip(a["heat"][output], b["heat"][output], strict=True):
            assert row == pytest.approx(reference, rel=1e-5, abs=1e-8)
