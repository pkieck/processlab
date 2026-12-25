"""The JavaScript port must reproduce the Python solver, defaults and input checks."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from processlab.spraydryer import steady as steady_module
from processlab.spraydryer.api import defaults
from processlab.spraydryer.case import Case
from processlab.spraydryer.mesh import build_mesh
from processlab.spraydryer.model import Dryer
from processlab.spraydryer.steady import OUTPUTS, SOURCES, Steady, read_inputs, records

ROOT = Path(__file__).parents[2]
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")

DEFAULTS = defaults()
EXAMPLES = {
    p.stem: json.loads(p.read_text()) for p in (ROOT / "examples/spraydryer").glob("*.json")
}
WALLS = {
    "nr": 7,
    "nz": 13,
    "duration": 0.215,
    "trajectory_step": 5,
    "economics": {"energy_price": 0.11, "other_cost": 4, "condenser_temperature": 25},
    "patches": [
        {**p, "heat_transfer": 25} if p["kind"] == "wall" else p
        for p in DEFAULTS["omitted"]["patches"]
    ],
}
VALID = [{}, WALLS, *EXAMPLES.values()]
VALID += [DEFAULTS["case"], *(d["case"] for d in DEFAULTS["designs"].values())]


def node(*tasks: tuple):
    """Run tasks with the JavaScript solver and return one result per task."""
    data = json.dumps({"defaults": DEFAULTS, "tasks": tasks})
    script = str(ROOT / "tests/spraydryer/standalone.mjs")
    done = subprocess.run(
        ["node", script], input=data, capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def assert_close(actual, expected, path=""):
    """Compare arrays against their largest entry. Skip accumulated roundoff."""
    if path.endswith(("errors", "continuity", "_counts")):
        return
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_close(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        if expected and all(type(v) in (int, float) for v in expected):
            scale = max(map(abs, expected))
            assert actual == pytest.approx(expected, rel=1e-6, abs=1e-6 * scale + 1e-12), path
        else:
            for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                assert_close(a, b, f"{path}[{i}]")
    elif type(expected) is float:
        assert actual == pytest.approx(expected, rel=1e-6, abs=1e-12), path
    else:
        assert actual == expected, path


def mask_empty(frame):
    """Properties of nearly empty cells are placeholders, hidden by the viewer."""
    loaded = [c > 1e-10 for c in frame["fields"]["concentration"]]
    for key, values in frame["fields"].items():
        if key.startswith(("particle_", "diameter", "moisture", "drop_")):
            frame["fields"][key] = [
                v if on else 0 for v, on in zip(values, loaded, strict=False)
            ]


@needs_node
@pytest.mark.parametrize("name", ["walls", "starting", *EXAMPLES, *DEFAULTS["designs"]])
def test_simulation_matches_python(name):
    """The JavaScript transient run reproduces the Python frames."""
    named = {"walls": WALLS, "starting": DEFAULTS["case"], **EXAMPLES}
    source = named.get(name) or DEFAULTS["designs"][name]["case"]
    raw = {**source}
    if name != "walls":
        raw["duration"] = 40 * raw.get("dt", 0.01)
        raw["trajectory_step"] = min(raw.get("trajectory_step", 0), 10)
    case = Case.read(raw)
    expected = json.loads(json.dumps(list(Dryer(build_mesh(case), case).frames())))
    header, *actual = node(("run", raw))[0]
    assert header["case"] == case.json()
    assert "error" not in actual[-1], actual[-1]
    for frame in (*expected, *actual):
        mask_empty(frame)
    assert_close(actual, expected)
    assert max(actual[-1]["errors"].values()) < 1e-12
    assert actual[-1]["continuity"] < 1e-11


STEADY = {"nr": 6, "nz": 18, "turbulence": "k-epsilon", "dt": 0.02}


def with_input(raw, name, value):
    """The case with one input, named '<patch name>.<field>', set to value."""
    patch, field = name.rsplit(".", 1)
    patches = [
        {**p, field: value} if p["name"] == patch else p for p in DEFAULTS["omitted"]["patches"]
    ]
    return {**raw, "patches": patches}


@pytest.fixture(scope="module")
def newton():
    """Steady state of one case from the JavaScript and the Python solver."""
    case = Case.read(STEADY)
    header, *records = node(("steady", STEADY))[0]
    return case, header, records, Steady(build_mesh(case), case).solve()


@needs_node
def test_newton_steady_state_matches_the_python_steady_solver(newton):
    """The JavaScript Newton solve reproduces the Python steady state."""
    case, header, records, steady = newton
    assert header["steady"] and header["case"] == case.json()
    assert all("fields" in r or "note" in r for r in records)
    last = records[-1]
    assert last["converged"] and last["residual"] < header["tolerance"] == 1e-9
    assert last["step"] == steady.iterations
    assert all(ray[-1]["z"] == pytest.approx(2) for ray in last["trajectories"])
    report = steady.report()
    for key, value in report.items():
        if key not in ("iterations", "residual", "errors"):
            # Heat storage is zero but for roundoff in streams of tens of kW.
            floor = 1e-6 if key == "heat_storage" else 1e-12
            assert last[key] == pytest.approx(value, rel=1e-9, abs=floor), key
    assert max(last["errors"].values()) < 1e-9
    for key, values in steady.fields().items():
        expected = values.flatten().tolist()
        scale = max(map(abs, expected))
        assert last["fields"][key] == pytest.approx(expected, rel=1e-7, abs=1e-9 * scale), key


@needs_node
def test_adjoint_gradients_match_the_python_steady_solver(newton):
    """JavaScript gradients and influence maps match the Python ones."""
    case, _, records, steady = newton
    found = records[-1]["sensitivities"]
    inputs = {k: v.item() for k, v in read_inputs(case).items()}
    assert found["inputs"] == inputs and "approximate" not in found
    assert list(found["gradients"]) == list(OUTPUTS)
    for output, slopes in found["gradients"].items():
        exact = steady.gradient(output)
        assert list(slopes) == list(exact)
        # Against the largest change that a rise of any input by its own size causes.
        size = max(abs(exact[k] * max(abs(v), 0.01)) for k, v in inputs.items())
        for name, value in inputs.items():
            error = abs(slopes[name] - exact[name]) * max(abs(value), 0.01)
            assert error < 1e-6 * size, (output, name)
    # The influence maps are the adjoint itself, scaled to 1 kW, 1 g/s and 1 N.
    fields = records[-1]["fields"]
    assert len([k for k in fields if k.startswith("influence_")]) == len(OUTPUTS) * len(SOURCES)
    for output in ("moisture", "temperature"):
        influence = steady.influence(output)
        for unknown, name, size in SOURCES:
            expected = (size * influence[unknown]).flatten().tolist()
            actual = records[-1]["fields"][f"influence_{output}_{name}"]
            assert actual == pytest.approx(
                expected, rel=1e-5, abs=1e-6 * max(map(abs, expected))
            )


@needs_node
def test_coarse_meshes_first_match_python(monkeypatch):
    """Both solvers use the same coarse meshes and reach the same result."""
    monkeypatch.setattr(steady_module, "DIRECT_CELLS", 200)
    raw = {**STEADY, "nr": 12, "nz": 36}
    case = Case.read(raw)
    expected = list(records(build_mesh(case), case))
    header, *found = node(("steady", raw, {"direct": 200}))[0]
    grids = [r["grid"] for r in [header, *found] if "grid" in r]
    assert [(g["nr"], g["nz"]) for g in grids[1:]] == [
        (r["grid"]["nr"], r["grid"]["nz"]) for r in expected if "grid" in r
    ]
    last, exact = found[-1], expected[-1]
    assert last["converged"] and "warning" not in last and "warning" not in exact
    assert last["step"] == exact["step"]
    for key in ("moisture", "temperature", "evaporation", "pressure"):
        assert last[key] == pytest.approx(exact[key], rel=1e-7), key


@needs_node
def test_field_sensitivities_match_the_python_steady_solver(newton):
    """JavaScript field sensitivities match the Python tangents."""
    _, _, records, steady = newton
    found = records[-1]["tangents"]
    assert list(found) == list(steady.inputs)
    wet = steady.fields()["concentration"].flatten() > 1e-10
    exact = steady.tangents()
    # As for the gradients: against the largest change of a field that a rise of
    # any input by its own size causes. Some inputs barely move a field at all.
    rise = {k: max(abs(v.item()), 0.01) for k, v in steady.inputs.items()}
    size = {
        key: max(exact[k][key].flatten()[wet].abs().max().item() * rise[k] for k in exact)
        for key in exact[next(iter(exact))]
    }
    for name, fields in exact.items():
        for key, values in fields.items():
            actual = torch.tensor(found[name][key], dtype=torch.float64)[wet]
            error = (actual - values.flatten()[wet]).abs().max().item() * rise[name]
            # The page receives five digits.
            assert error <= 2e-4 * size[key], (name, key)


@needs_node
@pytest.mark.parametrize("name", ["Hot air.air_temp", "Nozzle.diameter", "Hot air.air"])
def test_adjoint_gradients_match_finite_differences_of_the_javascript_solver(newton, name):
    """JavaScript gradients agree with its own central differences."""
    _, _, records, _ = newton
    found = records[-1]["sensitivities"]
    value = found["inputs"][name]
    step = 1e-4 * value
    high, low = (
        stream[-1]
        for stream in node(
            *(("steady", with_input(STEADY, name, value + h)) for h in (step, -step))
        )
    )
    for output, slopes in found["gradients"].items():
        difference = (high[output] - low[output]) / (2 * step)
        assert slopes[name] == pytest.approx(difference, rel=2e-5), output


@needs_node
def test_marched_steady_state_and_slopes_agree_with_the_python_steady_solver():
    """The marched JavaScript result is close to the Python steady state."""
    # The page marches where Newton's method finds no steady state or lacks memory.
    raw = STEADY
    case = Case.read(raw)
    header, *records, slopes = node(("steady", raw, {"method": "march"}))[0]
    assert header["steady"] and header["case"] == case.json()
    last = [r for r in records if "fields" in r][-1]
    assert [r["sensitivity"]["done"] for r in records if "sensitivity" in r] == list(range(22))
    assert last["converged"] and last["residual"] < header["tolerance"]
    assert all(ray[-1]["z"] == pytest.approx(2) for ray in last["trajectories"])
    assert last["recovery"] == pytest.approx(1, abs=1e-5)
    steady = Steady(build_mesh(case), case).solve()
    report = steady.report()
    assert last["temperature"] == pytest.approx(report["temperature"], abs=0.5)
    assert last["evaporation"] == pytest.approx(report["evaporation"], rel=0.02)
    assert last["moisture"] == pytest.approx(report["moisture"], rel=0.06)
    # One march per input stands in for the adjoint. The inputs are the same, and
    # the slopes differ as the two models do on this coarse mesh.
    found = slopes["sensitivities"]
    assert found["inputs"] == {k: v.item() for k, v in read_inputs(case).items()}
    for output in ("moisture", "temperature"):
        exact = steady.gradient(output)
        for name in ("Hot air.air_temp", "Hot air.air", "Nozzle.feed", "Nozzle.diameter"):
            assert found["gradients"][output][name] == pytest.approx(exact[name], rel=0.3)
        assert found["gradients"][output]["Barrel.ambient"] == 0


@needs_node
def test_mesh_and_case_match_python():
    """Both languages build the same case and mesh."""
    for raw, actual in zip(VALID, node(*(("mesh", c) for c in VALID)), strict=True):
        case = Case.read(raw)
        # The dashboard compares serialized cases, so key order matters too.
        assert actual["case"] == case.json()
        assert list(actual["case"]) == list(case.json())
        for a, b in zip(actual["case"]["patches"], case.json()["patches"], strict=True):
            assert list(a) == list(b)
        assert_close(actual["grid"], build_mesh(case).grid())


@needs_node
def test_rejects_the_same_inputs():
    """Both languages reject invalid input with the same message."""
    patches = DEFAULTS["omitted"]["patches"]

    def patched(kind, **values: object):
        """Case with values changed on the default patches of one kind."""
        return {"patches": [{**p, **values} if p["kind"] == kind else p for p in patches]}

    invalid = [
        [],
        {"unknown": 1},
        {"dt": 0},
        {"dt": "0.1"},
        {"nr": 4.5},
        {"turbulence": "les"},
        {"fit_nozzle": 1},
        {"trajectory_step": 600},
        {"profile": [[0.5, 0.1], [0.5, 1]]},
        {"profile": [[0.5, 0], [0.5, 1]]},
        {"air": 0.3},
        {"walls": ["A", "B", "C"]},
        {"economics": {"price": 1}},
        {"economics": 3},
        {"economics": {"heater_efficiency": 0}},
        {"economics": {"condenser_temperature": 10}},
        patched("atomizer", spin=1),
        {"patches": patches[1:]},
        {"patches": [{"kind": "toString", "name": "x"}]},
        patched("atomizer", depth=3),
        patched("atomizer", depth=None),
        patched("atomizer", inner_diameter=0.5),
        patched("atomizer", inner_angle=5),
        patched("atomizer", name="Axis"),
        patched("atomizer", unknown=1),
        patched("atomizer", equilibrium_moisture=0.04),
        patched("atomizer", gab_k=1),
        patched("atomizer", monolayer_moisture=-0.1),
        patched("atomizer", critical_moisture=-1),
        patched("gas_inlet", outer=0.9),
        patched("wall", segment=0),
    ]
    for raw, actual in zip(invalid, node(*(("mesh", c) for c in invalid)), strict=True):
        with pytest.raises(ValueError) as error:
            Case.read(raw)
        # Python writes small limits as 1e-05, JavaScript as 0.00001.
        assert actual == {"error": str(error.value).replace("1e-05", "0.00001")}, raw


def test_build_is_self_contained(tmp_path):
    """The built page embeds the defaults and needs no server."""
    from build import page, solver

    html = page("spraydryer")
    assert not re.search(r"<(script|link)[^>]*(src|href)=\"(?!data:)", html)
    assert "/api/" not in html
    embedded = re.search(r'<script id="embedded-defaults"[^>]*>(.*?)</script>', html, re.DOTALL)
    assert json.loads(embedded[1]) == json.loads(json.dumps(DEFAULTS))
    if shutil.which("node"):
        # Concatenated modules share one scope. Duplicate names fail to parse.
        path = tmp_path / "solver.js"
        path.write_text(solver("spraydryer"))
        subprocess.run(["node", "--check", str(path)], check=True, timeout=20)
