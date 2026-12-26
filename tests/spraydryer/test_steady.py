"""The steady solver against the transient model, analytic results and finite differences."""

import json
from math import pi

import pytest
import torch

from cases import flat
from processlab.spraydryer import steady as steady_module
from processlab.spraydryer.flow import Flow
from processlab.spraydryer.mesh import FP, build_mesh
from processlab.spraydryer.model import Dryer
from processlab.spraydryer.physics import (
    CL,
    CS,
    blown,
    bound,
    density,
    dry,
    transfer,
    wet_bulb_rate,
)
from processlab.spraydryer.steady import Steady, blowing, carried, drying, records, wet_bulb
from processlab.spraydryer.transport import operator

SPRAYED = {"nr": 10, "nz": 30, "turbulence": "k-epsilon", "dt": 0.01, "duration": 60}


@pytest.fixture(scope="module")
def sprayed():
    """Small sprayed case with its mesh and solved steady state."""
    case = flat(SPRAYED)
    mesh = build_mesh(case)
    return case, mesh, Steady(mesh, case).solve()


def test_frame_uses_one_evaluation(sprayed, monkeypatch):
    """The scalar report and the fields come from the same evaluation."""
    _, _, steady = sprayed
    evaluate = steady.evaluate
    calls = []

    def track(x, v=None):
        calls.append(x)
        return evaluate(x, v)

    monkeypatch.setattr(steady, "evaluate", track)
    frame = steady.frame()
    assert len(calls) == 1
    assert "temperature" in frame and "temperature" in frame["fields"]


def test_upwind_balance_matches_transient_operator():
    """The steady balance equals that of the transient operator."""
    torch.manual_seed(1)
    nz, nr, dt = 7, 5, 0.3
    volume = torch.rand(nz, nr, dtype=FP) + 1
    z, r = torch.randn(nz + 1, nr, dtype=FP), torch.randn(nz, nr + 1, dtype=FP)
    dz, dr = torch.rand(nz + 1, nr, dtype=FP), torch.rand(nz, nr + 1, dtype=FP)
    phi = torch.randn(nz, nr, 3, dtype=FP)
    for diffusion in ((), (dz, dr)):
        w = operator(volume, dt, z, r, *diffusion).weights[..., None]
        expected = (w[..., 0, :] - volume[..., None]) * phi
        expected[1:] -= w[1:, :, 1] * phi[:-1]
        expected[:-1] -= w[:-1, :, 2] * phi[1:]
        expected[:, 1:] -= w[:, 1:, 3] * phi[:, :-1]
        expected[:, :-1] -= w[:, :-1, 4] * phi[:, 1:]
        torch.testing.assert_close(carried(phi, z, r, *diffusion), expected / dt)
        torch.testing.assert_close(
            carried(phi[..., 0], z, r, *diffusion), expected[..., 0] / dt
        )


def test_blowing_and_wet_bulb_match_transient_closures():
    """Blowing factor and wet-bulb rate match the transient closures."""
    g = torch.tensor([3e-7, 5e-7, 2e-6], dtype=FP)
    e = torch.tensor([0.0, 1e-13, 4e-10], dtype=FP)
    torch.testing.assert_close(blowing(g, e), blown(g, e), rtol=1e-10, atol=0)
    gas_temp = torch.tensor([60.0, 120.0, 180.0], dtype=FP)
    humidity = torch.tensor([0.03, 0.01, 0.05], dtype=FP)
    k = torch.tensor([2e-10, 3e-10, 1e-9], dtype=FP)
    lo = torch.full_like(gas_temp, -30.0)
    expected = wet_bulb_rate(gas_temp, humidity, lo, g, k)
    torch.testing.assert_close(
        k * wet_bulb(gas_temp, humidity, g / k), expected, rtol=1e-8, atol=0
    )

    # The root is found without gradients. Its derivatives must still be exact.
    inputs = [a.clone().requires_grad_() for a in (gas_temp, humidity, g / k)]
    grads = torch.autograd.grad(wet_bulb(*inputs).sum(), inputs)
    for n, grad in enumerate(grads):
        h = 1e-6 * inputs[n].detach().abs()
        shifted = [a.detach() for a in inputs]
        up, down = list(shifted), list(shifted)
        up[n], down[n] = shifted[n] + h, shifted[n] - h
        estimate = (wet_bulb(*up) - wet_bulb(*down)) / (2 * h)
        torch.testing.assert_close(grad, estimate, rtol=1e-5, atol=0)


@pytest.mark.parametrize("moisture", [2.0, 0.6, 0.1])
def test_drying_rate_is_the_small_step_limit_of_the_transient_drop(moisture):
    """The drying rates equal those of one very short transient step."""
    case = flat({})
    nozzle = case.atomizer
    one = torch.ones(1, dtype=FP)
    grain = 3e-10 * one  # kg solids in one drop
    gas_temp, humidity, drop_temp = 140 * one, 0.02 * one, 44 * one
    d, rho, slip = 1e-4 * one, 0.85 * one, 0.5 * one
    critical = torch.tensor(float(nozzle.critical_moisture), dtype=FP)
    sorption = tuple(torch.tensor(float(a), dtype=FP) for a in nozzle.sorption)
    rate, warming = drying(
        d, slip, rho, gas_temp, humidity, drop_temp, moisture * one, critical, sorption
    )

    dt = 1e-7
    heat, vapour = transfer(d, 1, slip, rho, gas_temp, drop_temp)
    cp = (CS + CL * moisture) * grain
    wet, span = bound(gas_temp, humidity, grain, moisture * grain, critical, sorption)
    none = torch.zeros(1, dtype=FP)
    q, evaporated, _ = dry(
        gas_temp, humidity, none, none, cp * drop_temp, cp, wet, span, dt * heat, dt * vapour
    )
    torch.testing.assert_close(rate, evaporated / dt, rtol=2e-3, atol=0)
    torch.testing.assert_close(warming, q / dt, rtol=2e-3, atol=0)


def test_pipe_reaches_poiseuille_flow_like_the_transient_model():
    """Steady pipe flow matches Poiseuille and the transient solver."""
    radius, length, air, mu = 0.012, 0.18, 0.001, 1.81424862e-5
    flow = air * 1.008 / density(20, 0.008)
    theory = 8 * mu * length * flow / (pi * radius**4)
    case = flat(
        {
            "nr": 16,
            "nz": 48,
            "profile": [[radius, 0], [radius, length]],
            "walls": ["Pipe"],
            "air": air,
            "air_temp": 20,
            "swirl": 0,
            "dt": 0.002,
            "feed": 0,
        }
    )
    mesh = build_mesh(case)
    steady = Steady(mesh, case).solve()
    assert steady.iterations < 15
    report = steady.report()
    assert abs(report["pressure"] / theory - 1) < 0.04
    mean = flow / (pi * radius**2)
    expected = mean * (2 - mesh.x[1:] ** 2 - mesh.x[:-1] ** 2)
    assert (steady.x[-1, :, 0] - expected).abs().mean() < 0.01 * mean

    transient = Flow(mesh, case)
    for _ in range(150):
        transient.step(case.dt)
    assert abs(report["pressure"] / transient.drop - 1) < 0.04
    assert (steady.x[..., 0] - transient.uz).abs().max() < 0.03 * mean
    assert max(report["errors"].values()) < 1e-9


def test_gas_only_chamber_keeps_the_inlet_state():
    """Without feed or heat loss the gas keeps its inlet state."""
    case = flat({"nr": 8, "nz": 24, "feed": 0})
    steady = Steady(build_mesh(case), case).solve()
    report = steady.report()
    assert report["temperature"] == pytest.approx(165, abs=1e-8)
    assert report["humidity"] == pytest.approx(0.008, abs=1e-12)
    assert report["gas_out"] == pytest.approx(report["gas_in"], rel=1e-12)
    assert "moisture" not in report


def test_sprayed_chamber_agrees_with_a_long_transient_run(sprayed):
    """The steady solution is close to a settled transient run."""
    case, mesh, steady = sprayed
    report = steady.report()
    assert report["residual"] < 1e-9
    assert max(report["errors"].values()) < 1e-9
    assert report["recovery"] == pytest.approx(1, abs=1e-9)

    dryer = Dryer(mesh, case)
    for _ in range(2500):
        dryer.step(case.dt)
    before = dryer.report()
    for _ in range(100):
        dryer.step(case.dt)
    transient = dryer.report()
    # The transient run has itself settled.
    assert transient["moisture"] == pytest.approx(before["moisture"], rel=1e-4)

    # The two discretizations differ in the pressure coupling, the wall-function
    # blend and the time splitting. They agree to within a few percent.
    assert report["temperature"] == pytest.approx(transient["temperature"], abs=1.0)
    assert report["humidity"] == pytest.approx(transient["humidity"], rel=0.02)
    assert report["evaporation"] == pytest.approx(transient["evaporation"], rel=0.02)
    assert report["moisture"] == pytest.approx(transient["moisture"], rel=0.08)
    assert report["pressure"] == pytest.approx(transient["pressure"], rel=0.1)
    assert report["gas_out"] == pytest.approx(transient["gas_out"], rel=1e-3)
    ours, theirs = steady.fields(), dryer.fields()
    assert set(ours) <= set(theirs)
    assert (ours["temperature"] - theirs["temperature"]).abs().mean() < 1.0
    assert (ours["gas_z"] - theirs["gas_z"]).abs().mean() < 0.05

    # Continuing from the transient state lands on the same steady state.
    warm = Steady(mesh, case).solve(start=dryer)
    assert warm.iterations < steady.iterations
    torch.testing.assert_close(warm.x[..., :6], steady.x[..., :6], rtol=1e-6, atol=1e-7)
    assert warm.report()["moisture"] == pytest.approx(report["moisture"], rel=1e-8)


def test_adjoint_gradients_match_finite_differences(sprayed):
    """Steady gradients agree with central differences."""
    case, mesh, steady = sprayed
    names = [
        "Hot air.air_temp",
        "Hot air.air",
        "Hot air.swirl",
        "Nozzle.diameter",
        "Nozzle.feed",
        "Nozzle.critical_moisture",
    ]
    gradients = {out: steady.gradient(out) for out in ("moisture", "temperature", "pressure")}
    assert set(gradients["moisture"]) == set(steady.inputs)
    for name in names:
        base = steady.inputs[name].item()
        h = 1e-5 * max(abs(base), 1e-2)
        results = []
        for sign in (1, -1):
            shifted = Steady(mesh, case)
            shifted.inputs[name] = torch.tensor(base + sign * h, dtype=FP)
            shifted.solve(start=steady.x, cfl=1e12, tolerance=1e-11)
            results.append(shifted.outputs())
        for out, gradient in gradients.items():
            estimate = ((results[0][out] - results[1][out]) / (2 * h)).item()
            assert gradient[name] == pytest.approx(estimate, rel=1e-5, abs=1e-9), (out, name)
    # Hotter air dries further, and more feed leaves the powder wetter.
    assert gradients["moisture"]["Hot air.air_temp"] < 0
    assert gradients["moisture"]["Nozzle.feed"] > 0


def test_gradient_of_a_custom_output_and_chosen_inputs(sprayed):
    """A function of the outputs can be differentiated for chosen inputs."""
    _, _, steady = sprayed
    names = ["Hot air.air_temp", "Nozzle.feed"]

    def heat_per_water(out):
        """Gas supplied per unit of water evaporated."""
        return out["gas_in"] / out["evaporation"]

    gradient = steady.gradient(heat_per_water, names)
    assert list(gradient) == names
    assert gradient["Hot air.air_temp"] < 0


def test_field_sensitivities_match_finite_differences(sprayed):
    """Field tangents agree with central differences in wet cells."""
    case, mesh, steady = sprayed
    name = "Hot air.air_temp"
    found = steady.tangents([name])[name]
    step = 1e-3
    fields = []
    for sign in (1, -1):
        other = Steady(mesh, case)
        other.inputs[name] = steady.inputs[name] + sign * step
        fields.append(other.solve(tolerance=1e-11).fields())
    wet = steady.fields()["concentration"] > 1e-10
    for key, tangent in found.items():
        difference = (fields[0][key] - fields[1][key]) / (2 * step)
        scale = difference[wet].abs().max().item()
        assert (tangent - difference)[wet].abs().max().item() <= 1e-4 * scale + 1e-12, key


def test_wall_heat_loss_closes_the_energy_balance():
    """Wall losses cool the outlet and the balances still close."""
    case = flat({"nr": 8, "nz": 24, "turbulence": "k-epsilon"})
    for wall in case.walls:
        wall.heat_transfer, wall.ambient = 5.0, 20.0
    steady = Steady(build_mesh(case), case).solve()
    report = steady.report()
    assert report["wall_heat"] < -1000
    assert max(report["errors"].values()) < 1e-9
    insulated = flat({"nr": 8, "nz": 24, "turbulence": "k-epsilon"})
    warm = Steady(build_mesh(insulated), insulated).solve().report()
    assert report["temperature"] < warm["temperature"] - 1
    gradient = steady.gradient("temperature", ["Barrel.heat_transfer", "Barrel.ambient"])
    assert gradient["Barrel.heat_transfer"] < 0 < gradient["Barrel.ambient"]


def test_failure_to_settle_is_reported():
    """Running out of iterations raises an error."""
    case = flat({"nr": 8, "nz": 24, "turbulence": "k-epsilon"})
    with pytest.raises(ArithmeticError, match="No steady state"):
        Steady(build_mesh(case), case).solve(limit=3)


def test_influence_of_wall_heat_matches_the_gradient_in_ambient_temperature():
    """The enthalpy influence summed over wall cells gives the ambient gradient."""
    walls = ["Barrel", "Cone", "Duct"]
    case = flat({"nr": 6, "nz": 18, "turbulence": "k-epsilon", "walls": walls})
    for wall in case.walls:
        wall.heat_transfer = 4.0
    steady = Steady(build_mesh(case), case).solve()
    # Each wall cell receives ua (ambient - gas temperature) watts.
    heat = steady.influence("moisture")["enthalpy"][:, -1]
    expected = (heat * steady.boundary(steady.inputs).ua).sum().item()
    gradient = steady.gradient("moisture", [f"{name}.ambient" for name in walls])
    assert sum(gradient.values()) == pytest.approx(expected, rel=1e-9)
    assert expected < 0  # a warmer room dries the powder


def test_dashboard_records_end_with_paths_and_sensitivities():
    """The last record holds fields, drop paths and sensitivities."""
    case = flat({"nr": 6, "nz": 18, "turbulence": "k-epsilon"})
    *steps, last = records(build_mesh(case), case)
    json.dumps([*steps, last], allow_nan=False)
    assert [f["time"] for f in steps] == list(range(len(steps)))
    assert steps[0]["residual"] > 0.1 and not any("converged" in f for f in steps)
    assert last["converged"] and last["residual"] < 1e-9
    assert set(Dryer(build_mesh(case), case).fields()) - {"drop_diffusivity"} <= set(
        last["fields"]
    )
    # The transient model's diagnostic drops fly through the steady gas to the outlet.
    assert len(last["trajectories"]) == 3
    assert all(ray[-1]["z"] == pytest.approx(2) for ray in last["trajectories"])
    slopes = last["sensitivities"]["gradients"]
    assert (
        slopes["moisture"]["Hot air.air_temp"] < 0 < slopes["temperature"]["Hot air.air_temp"]
    )
    assert last["sensitivities"]["inputs"]["Hot air.air_temp"] == 165
    maps = [k for k in last["fields"] if k.startswith("influence_")]
    assert len(maps) == len(slopes) * 3
    assert all(len(last["fields"][key]) == 6 * 18 for key in maps)
    assert list(last["tangents"]) == list(last["sensitivities"]["inputs"])
    counts = last["outlet_moisture"]["step_counts"]
    assert sum(counts) > 0 and last["outlet_moisture"]["cumulative_mean"] == last["moisture"]


def test_records_solve_coarser_meshes_first(monkeypatch):
    """Coarser meshes are solved first without changing the answer."""
    monkeypatch.setattr(steady_module, "DIRECT_CELLS", 200)
    case = flat({"nr": 16, "nz": 48, "turbulence": "k-epsilon"})
    mesh = build_mesh(case)
    out = list(records(mesh, case))
    json.dumps(out, allow_nan=False)
    grids = [r["grid"]["nr"] * r["grid"]["nz"] for r in out if "grid" in r]
    assert len(grids) == 3 and grids == sorted(grids) and grids[-1] == mesh.volume.numel()
    last = out[-1]
    assert last["converged"] and "warning" not in last
    assert len(last["fields"]["temperature"]) == mesh.volume.numel()
    # The coarse guesses change the path, not the answer.
    direct = Steady(mesh, case).solve().report()
    assert last["moisture"] == pytest.approx(direct["moisture"], rel=1e-6)
    assert last["temperature"] == pytest.approx(direct["temperature"], rel=1e-6)


def test_records_keep_the_finest_mesh_that_converges(monkeypatch):
    """If the fine mesh fails, the finest converged one is returned with a warning."""
    monkeypatch.setattr(steady_module, "DIRECT_CELLS", 200)
    case = flat({"nr": 16, "nz": 48, "turbulence": "k-epsilon"})
    mesh = build_mesh(case)
    iterate = Steady.iterate

    def stubborn(self, *args: object, **options: object):
        """Fail on the requested mesh only."""
        if self.m is mesh:
            raise ArithmeticError("No steady state")
        return iterate(self, *args, **options)

    monkeypatch.setattr(Steady, "iterate", stubborn)
    out = list(records(mesh, case))
    last = out[-1]
    cells = len(last["fields"]["temperature"])
    assert last["converged"] and "16 × 48" in last["warning"] and cells < mesh.volume.numel()
    shown = [r["grid"] for r in out if "grid" in r][-1]
    assert shown["nr"] * shown["nz"] == cells
    assert all(len(v) == cells for v in last["tangents"]["Hot air.air_temp"].values())


def test_records_fall_back_to_a_transient_start(monkeypatch):
    """A failed cold start is retried from a transient run."""
    case = flat({"nr": 6, "nz": 18, "turbulence": "k-epsilon", "duration": 20, "dt": 0.02})
    iterate, calls = Steady.iterate, []

    def stubborn(self, start=None, **options: object):
        """Fail when there is no starting state."""
        calls.append(start)
        if start is None:
            raise ArithmeticError("No steady state")
        return iterate(self, start=start, **options)

    monkeypatch.setattr(Steady, "iterate", stubborn)
    out = list(records(build_mesh(case), case))
    assert calls[0] is None and isinstance(calls[1], Dryer)
    assert "Transient start" in out[0]["note"] and out[-1]["converged"]
