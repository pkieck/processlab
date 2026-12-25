"""Budgets, refinement and outlet statistics of the transient dryer."""

import pytest
import torch

from processlab.spraydryer.case import Case
from processlab.spraydryer.mesh import build_mesh
from processlab.spraydryer.model import Dryer

torch.set_num_threads(1)


def simulate(case):
    """Run a case, checking the budgets of every frame, and return the last one."""
    dryer = Dryer(build_mesh(case), case)
    for frame in dryer.frames():
        assert max(frame["errors"].values()) < 1e-12
        assert frame["inventory"]["solids"] + dryer.recovered == pytest.approx(
            frame["time"] * case.atomizer.feed * case.atomizer.solids, abs=1e-14
        )
    assert frame["time"] == pytest.approx(case.duration)
    return frame


def test_startup_refinement():
    """Outputs are plausible and change little with a finer mesh or time step."""
    base = simulate(Case())
    assert 0.2 < base["moisture"] < 0.6
    assert 0.7 < base["recovery"] < 0.95
    assert 120 < base["temperature"] < 150
    assert 0 < base["evaporation"] < 0.01
    assert base["humidity"] > Case().inlets[0].humidity
    assert all(0 <= x <= 1 and z == pytest.approx(2) for x, z in base["tracks"])
    for fine in (simulate(Case(nr=32, nz=96)), simulate(Case(dt=0.005))):
        print(
            f"moisture {base['moisture']:.5f} -> {fine['moisture']:.5f}, "
            f"drop {fine['pressure']:.5f} Pa"
        )
        assert fine["pressure"] == pytest.approx(base["pressure"], rel=0.02)
        assert fine["moisture"] == pytest.approx(base["moisture"], abs=0.08)
        assert fine["temperature"] == pytest.approx(base["temperature"], abs=1.5)


def test_inert_feed():
    """Saturated gas at the feed temperature evaporates nothing."""
    case = Case()
    case.inlets[0].air_temp = 25
    case.inlets[0].humidity = 0.03  # saturated at the feed temperature
    case.inlets[0].swirl = 0
    cold = simulate(case)
    assert cold["evaporated"] == 0
    assert cold["moisture"] == pytest.approx(0.68 / 0.32)
    assert cold["temperature"] == pytest.approx(25)
    assert max(cold["fields"]["particle_theta"]) == 0


def test_no_feed_and_final_partial_step():
    """Without feed the run ends at the duration with no powder results."""
    case = Case(duration=0.123)
    case.atomizer.feed = 0
    result = simulate(case)
    assert result["step"] == 13
    assert result["moisture"] is result["recovery"] is None
    assert sum(result["outlet_moisture"]["cumulative_counts"]) == 0
    assert result["temperature"] == pytest.approx(Case().inlets[0].air_temp)
    assert result["evaporated"] == 0
    assert result["gas_out"] == pytest.approx(result["gas_in"])


def test_integrated_open_chamber():
    """Reconstruct boundary budgets from reported rates, independently of the step check."""
    from processlab.spraydryer.physics import CA, CL, CS, CV, LATENT

    case = Case(dt=0.02, duration=2)
    inlet, nozzle = case.inlets[0], case.atomizer
    inlet.humidity = 0.003
    nozzle.feed = 0.006
    run = Dryer(build_mesh(case), case)
    initial = run.report()["inventory"]
    air = water = solids = energy = 0.0
    gas_in = inlet.air * ((CA + CV * inlet.humidity) * inlet.air_temp + LATENT * inlet.humidity)
    feed_in = nozzle.feed * (CS * nozzle.solids + CL * (1 - nozzle.solids)) * nozzle.feed_temp
    for _ in range(100):
        run.step(case.dt)
        f = run.report()
        dry = f["gas_out"] / (1 + f["humidity"])
        vapour = dry * f["humidity"]
        air += case.dt * (inlet.air - dry)
        water += case.dt * (
            inlet.air * inlet.humidity
            + nozzle.feed * (1 - nozzle.solids)
            - vapour
            - run.powder[1].item()
        )
        solids += case.dt * (nozzle.feed * nozzle.solids - run.powder[0].item())
        gas_out = (CA * dry + CV * vapour) * f["temperature"] + LATENT * vapour
        energy += case.dt * (gas_in + feed_in - gas_out - run.powder[3].item())
    for name, change in (
        ("air", air),
        ("water", water),
        ("solids", solids),
        ("energy", energy),
    ):
        assert f["inventory"][name] == pytest.approx(initial[name] + change, rel=1e-12)


def test_dry_solid_transport():
    """Dry solids reach the outlet unchanged, in the dry bin."""
    case = Case(duration=2.5)
    case.atomizer.solids = 1
    frame = simulate(case)
    assert frame["evaporated"] == frame["moisture"] == 0
    counts = frame["outlet_moisture"]["cumulative_counts"]
    assert sum(counts) == counts[0] > 0
    assert frame["powder_out"] > 0
    populated = [
        d
        for d, loading in zip(
            frame["fields"]["diameter"], frame["fields"]["concentration"], strict=True
        )
        if loading > 1e-10
    ]
    assert populated and all(d == pytest.approx(Case().atomizer.diameter) for d in populated)


def test_outlet_distribution_weights_counts_and_keeps_dry_bin():
    """The outlet distribution is weighted by drop number and keeps dry drops."""
    from processlab.spraydryer.model import OutletMoisture

    dist = OutletMoisture(0.5)
    assert dist.report()["cumulative_mean"] is None
    dist.add(
        torch.tensor(
            [[1.0, 0.0, 10.0], [2.0, 0.5, 20.0], [3.0, 3.0, 30.0]], dtype=torch.float64
        )
    )
    first = dist.report()
    assert first["step_counts"] == first["cumulative_counts"]
    assert first["step_counts"][0] == 10
    assert first["step_counts"][round(0.25 / first["bin_width"])] == 20
    assert first["step_counts"][-1] == 30
    dist.add(torch.tensor([[4.0, 1.0, 40.0]], dtype=torch.float64))
    second = dist.report()
    assert sum(second["step_counts"]) == 40
    assert sum(second["cumulative_counts"]) == 100
    assert second["cumulative_mean"] == pytest.approx(0.45)
    assert sum(first["cumulative_counts"]) == 60


def test_outlet_distribution_counts_between_frames_and_partial_step():
    """Every injected drop is either held or counted at the outlet."""
    c = Case(turbulence="k-epsilon", duration=1.255)
    run = Dryer(build_mesh(c), c)
    for frame in run.frames():
        dist = frame["outlet_moisture"]
        injected = run.inflow[3].item() * frame["time"]
        discharged = sum(dist["cumulative_counts"])
        assert frame["inventory"]["number"] + discharged == pytest.approx(injected, rel=1e-10)
    assert discharged > 0
    assert sum(dist["step_counts"]) == pytest.approx(0.005 * run.powder[2].item())
    # Check the mean using the upper edge of each nonempty bin.
    upper = (
        sum(i * n for i, n in enumerate(dist["cumulative_counts"]))
        * dist["bin_width"]
        / discharged
    )
    assert upper - dist["bin_width"] <= dist["cumulative_mean"] <= upper
