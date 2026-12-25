"""Cases with several gas inlet patches."""

import json
from math import pi

import pytest
import torch

from processlab.spraydryer.case import Case, GasInlet
from processlab.spraydryer.mesh import build_mesh
from processlab.spraydryer.model import Dryer
from processlab.spraydryer.physics import CA, CV, LATENT


def dual():
    """Case with a swirling hot inlet inside an annular cooling air inlet."""
    case = Case(duration=0.4)
    case.inlets[0].outer = 0.57
    case.patches.insert(
        0, GasInlet("Cooling air", inner=0.57, air=0.09, air_temp=43, humidity=0.02, swirl=-1)
    )
    return case


def test_independent_annuli():
    """Each annular inlet keeps its own state, and the budgets close."""
    case = dual()
    case.atomizer.feed = 0
    assert Case.read(json.loads(json.dumps(case.json()))) == case
    mesh = build_mesh(case)
    run = Dryer(mesh, case)
    initial = run.inventory.clone()
    assert {0.38, 0.57} <= set(mesh.x.tolist())
    for p in case.inlets:
        area = pi * case.profile[0][0] ** 2 * (p.outer**2 - p.inner**2)
        assert mesh.grid()["areas"][p.name] == pytest.approx(area)
        band = mesh.inlet_rings[p.name]
        assert run.flow.rate[band].sum().item() == pytest.approx(p.air)
        assert run.gas_in[band, 1].sum().item() == pytest.approx(p.air * p.humidity)
        torch.testing.assert_close(
            run.flow.bc[band, 2], p.swirl * mesh.centers[band] ** 2 / p.outer * mesh.radius[0]
        )
        assert (run.fields()["temperature"][:, band] - p.air_temp).abs().max() < 1e-10
    # Inlet tubes exchange material through the solved radial face fluxes.
    released = torch.zeros(3, dtype=run.gas.dtype)
    for _ in range(40):
        run.step(case.dt)
        released += run.out * case.dt
    last = run.report()
    assert last["gas_inlets"] == pytest.approx(
        {"Hot air": 0.45 * 1.008, "Cooling air": 0.09 * 1.02}
    )
    vapour = sum(p.air * p.humidity for p in case.inlets)
    sensible = sum(p.air * (CA + CV * p.humidity) * p.air_temp for p in case.inlets)
    change = run.inventory - initial
    # The cold annulus warms up, so the chamber sheds some of its dry air.
    assert change[0] < 0
    assert (change[0] + released[0]).item() == pytest.approx(0.54 * run.time)
    assert (change[1] + released[1]).item() == pytest.approx(vapour * run.time)
    assert (change[-1] + released[2] + LATENT * released[1]).item() == pytest.approx(
        (sensible + LATENT * vapour) * run.time
    )
    assert run.flow.radial.abs().max() > 0
    assert run.fields()["temperature"].min() >= 42.99
    assert run.fields()["temperature"].max() <= 165.01


def test_split_at_existing_edge_preserves_solution():
    """Splitting an inlet at a mesh edge does not change the solution."""
    original = Case(duration=0.5)
    split = Case(duration=0.5)
    inner = split.inlets[0]
    x = split.atomizer.spray
    share = 2 * x * x - x**4
    split.patches.append(GasInlet("Outer", inner=x, air=inner.air * (1 - share)))
    inner.outer = x
    inner.air *= share
    inner.swirl *= x
    a, b = (Dryer(build_mesh(c), c) for c in (original, split))
    for _ in range(50):
        a.step(original.dt)
        b.step(split.dt)
    torch.testing.assert_close(a.gas, b.gas)
    torch.testing.assert_close(a.p, b.p)
    torch.testing.assert_close(a.flow.pressure, b.flow.pressure)
    assert a.flow.drop == pytest.approx(b.flow.drop)


def test_multi_inlet_spray_budget():
    """Spray with two inlets keeps its budgets and changes the pressure."""
    c = dual()
    s = Dryer(build_mesh(c), c)
    for frame in s.frames():
        assert max(frame["errors"].values()) < 1e-12
    assert frame["evaporated"] > 0
    ref = Case(duration=c.duration)
    base = Dryer(build_mesh(ref), ref)
    list(base.frames())
    assert frame["pressure"] != pytest.approx(base.flow.drop)


@pytest.mark.parametrize("inner", [0.5, 0.6, 1, -1, None])
def test_bad_partition(inner):
    """Inlets that overlap or leave gaps raise ValueError."""
    c = dual()
    c.inlets[1].inner = inner
    with pytest.raises(ValueError):
        build_mesh(c)


def test_extra_rings_fit_patches():
    """The mesh adds rings to fit the inlet edges."""
    c = Case(nr=4)
    c.inlets[0].outer = 0.25
    for i in range(1, 4):
        c.patches.append(GasInlet(f"Band {i}", i / 4, (i + 1) / 4))
    mesh = build_mesh(c)
    assert mesh.volume.shape == (c.nz, 5)
    assert mesh.grid()["nr"] == 5
    solver = Dryer(mesh, c)
    solver.step(c.dt)
    assert solver.error.max() < 1e-12


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"kind": "typo", "name": "x"},
        {"kind": "wall", "name": "x"},
        {"kind": "wall", "name": "x", "segment": 0},
        {"kind": "outlet", "name": "Extra"},
        {"kind": "axis", "name": "Other", "air": 1},
    ],
)
def test_invalid_patch(bad):
    """A malformed extra patch raises ValueError."""
    obj = Case().json()
    obj["patches"].append(bad)
    with pytest.raises(ValueError):
        Case.read(obj)


def test_boundary_conditions_belong_on_patches():
    """Boundary values outside the patches are rejected."""
    assert Case.read({"nr": 20}).patches == Case().patches
    for bad in ({"air": 0.5}, {"walls": ["A", "B", "C"]}, {**Case().json(), "feed": 0}):
        with pytest.raises(ValueError):
            Case.read(bad)
    obj = Case().json()
    next(p for p in obj["patches"] if p["kind"] == "atomizer")["spin"] = 1
    with pytest.raises(ValueError):
        Case.read(obj)
