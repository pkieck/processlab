"""Diagnostic drops use their own water and heat, without affecting chamber budgets."""

from itertools import pairwise
from math import pi

import pytest
import torch

from cases import flat
from processlab.spraydryer.case import Case
from processlab.spraydryer.mesh import build_mesh
from processlab.spraydryer.model import Dryer
from processlab.spraydryer.physics import (
    CA,
    CV,
    RHO_SOLID,
    RHO_WATER,
    drag_factor,
    equilibrium_moisture,
    transfer,
)


def test_history_integrates_to_drop_water_loss_and_ends_at_outlet():
    """Drop rates integrate to the water lost up to the outlet."""
    c = Case(duration=3, turbulence="k-epsilon")
    n = c.atomizer
    n.angle = 12
    run = Dryer(build_mesh(c), c)
    frames = list(run.frames())
    mass = (
        pi
        * (n.diameter * 1e-6) ** 3
        / (6 * (n.solids / RHO_SOLID + (1 - n.solids) / RHO_WATER))
    )
    for k in range(3):
        points = [p for f in frames for p in f["trajectories"][k]]
        first, last = points[0], points[-1]
        assert first["age"] == first["evaporation"] == 0
        assert first["water"] == pytest.approx((1 - n.solids) * mass, abs=1e-22)
        assert first["diameter"] == pytest.approx(n.diameter)
        assert first["temperature"] == pytest.approx(n.feed_temp)
        assert last["age"] < c.duration
        assert last["z"] == c.profile[-1][1]
        assert 0 < last["diameter"] < first["diameter"]
        lost = dried = 0
        for a, b in pairwise(points):
            dt = b["age"] - a["age"]
            assert dt > 0
            assert b["evaporation"] >= 0 and b["drying_rate"] >= 0
            assert 0 <= b["water"] <= a["water"]
            lost += b["evaporation"] * dt
            dried += b["drying_rate"] * dt
        assert lost == pytest.approx(first["water"] - last["water"], abs=1e-22)
        assert dried == pytest.approx(first["moisture"] - last["moisture"], rel=1e-12)
    assert max(frames[-1]["errors"].values()) < 1e-12


def test_passive_heat_and_water_balance():
    """Diagnostic drops heat and dry without changing the gas."""
    c = Case()
    run = Dryer(build_mesh(c), c)
    d = run.drops
    gas = run.gas[0, :3].clone()
    # The second drop sits in gas too humid to take up water below 96 °C.
    gas[1, 1] = 5 * gas[1, 0]
    gas[1, 2] = (CA * gas[1, 0] + CV * gas[1, 1]) * c.inlets[0].air_temp
    initial = gas.clone()
    cp = d.capacity.clone()
    h, water, size = d.heat.clone(), d.water.clone(), d.diameter.clone()
    still = torch.zeros_like(h)
    hot = torch.full_like(h, c.inlets[0].air_temp)
    rho = torch.ones_like(h)
    conductance = 0.1 * transfer(size, 1, still, rho, hot, h / cp)[0]
    d.advance(gas, torch.tensor([0.1, 0.1, 0.0], dtype=gas.dtype), still, rho)
    temp = d.heat / d.capacity
    assert d.water[0] < water[0] and d.diameter[0] < size[0]
    assert c.atomizer.feed_temp < temp[0] < 46
    # Implicit heating without evaporation.
    assert d.water[1] == water[1]
    gained = conductance[1] * (c.inlets[0].air_temp - temp[1])
    assert (d.heat[1] - h[1]).item() == pytest.approx(gained.item(), rel=1e-9)
    assert d.water[2] == water[2] and d.heat[2] == h[2]
    assert torch.equal(gas, initial)
    # The first drop settles at the wet-bulb temperature, then dries to equilibrium.
    for _ in range(300):
        d.advance(gas, torch.tensor([0.02, 0.0, 0.0], dtype=gas.dtype), still, rho)
        if d.water[0] > 0.5 * water[0]:
            wet_bulb = (d.heat[0] / d.capacity[0]).item()
    assert 38 < wet_bulb < 46
    moisture = (d.water[0] / d.solid[0]).item()
    bound = equilibrium_moisture(hot[0], gas[0, 1] / gas[0, 0], c.atomizer.sorption)
    assert 0 < bound < 0.01
    assert moisture == pytest.approx(bound.item(), abs=1e-6)
    assert (d.heat[0] / d.capacity[0]).item() == pytest.approx(c.inlets[0].air_temp, abs=0.01)


def test_partial_exit_and_no_feed():
    """Drops can leave within one step, and without feed there are none."""
    c = flat(
        {
            "profile": [[0.5, 0], [0.5, 0.01]],
            "walls": ["Shell"],
            "nz": 2,
            "dt": 0.01,
            "duration": 0.02,
            "air_temp": 25,
            "humidity": 0.03,  # saturated at the feed temperature
        }
    )
    _, first, final = Dryer(build_mesh(c), c).frames()
    for points in first["trajectories"]:
        assert len(points) == 1
        assert 0 < points[0]["age"] < c.dt
        assert points[0]["evaporation"] == 0
    assert final["trajectories"] == [[], [], []]
    c.atomizer.feed = 0
    assert all(not f["trajectories"] for f in Dryer(build_mesh(c), c).frames())


def test_delayed_launch_starts_fresh_at_exact_step_without_changing_flow():
    """A delayed launch starts fresh drops and leaves the chamber solution unchanged."""
    # 101 steps save every other field. Force an extra snapshot on odd step 75.
    c = Case(nr=8, nz=20, dt=0.005, duration=0.502, trajectory_step=75, turbulence="k-epsilon")
    c.atomizer.depth = 0.1
    assert Case.read(c.json()) == c
    delayed = Dryer(build_mesh(c), c)
    frames = list(delayed.frames())
    before = [f for f in frames if f["step"] < 75]
    assert before and all(
        not f["tracks"] and not f["path"] and not f["trajectories"] for f in before
    )
    launch = frames[len(before)]
    assert launch["step"] == 75
    assert launch["inventory"]["solids"] > 0
    assert len(launch["tracks"]) == len(launch["trajectories"]) == 3
    for (p,) in launch["trajectories"]:
        assert p["z"] == c.atomizer.depth
        assert p["time"] == pytest.approx(75 * c.dt)
        assert p["age"] == p["evaporation"] == 0
        assert p["temperature"] == pytest.approx(c.atomizer.feed_temp)
        assert p["diameter"] == pytest.approx(c.atomizer.diameter)
    for k in range(3):
        points = [p for f in frames[len(before) :] for p in f["trajectories"][k]]
        assert points[1]["age"] == pytest.approx(c.dt)
        assert points[-1]["age"] == pytest.approx(c.duration - 75 * c.dt)
        assert all(p["time"] == pytest.approx(75 * c.dt + p["age"]) for p in points)

    early = Case.read(dict(c.json(), trajectory_step=0))
    reference = Dryer(build_mesh(early), early)
    for _ in reference.frames():
        pass
    assert torch.equal(reference.gas, delayed.gas)
    assert torch.equal(reference.p, delayed.p)
    assert torch.equal(reference.flow.u, delayed.flow.u)
    assert not torch.equal(reference.z, delayed.z)


@pytest.mark.parametrize("step", [-1, 1.5, True, None, 3])
def test_bad_launch_step(step):
    """Invalid launch steps raise ValueError."""
    with pytest.raises(ValueError, match="launch step"):
        Case.read({"dt": 0.01, "duration": 0.025, "trajectory_step": step})


def test_launch_before_short_final_step():
    """A drop launched before a short last step ages by that step."""
    c = Case(dt=0.01, duration=0.025, trajectory_step=2)
    frames = list(Dryer(build_mesh(c), c).frames())
    for (p,) in frames[-1]["trajectories"]:
        assert p["age"] == pytest.approx(0.005)
        assert p["time"] == pytest.approx(c.duration)


def test_cartesian_tracks_follow_drag_and_reverse_with_swirl():
    """Reversing the swirl mirrors the drop tracks."""

    def simulate(swirl):
        """All trajectory points of a run with the given swirl."""
        case = flat(
            {
                "swirl": swirl,
                "trajectory_step": 8,
                "duration": 0.4,
                "dt": 0.005,
                "angle": 8,
                "diameter": 70,
            }
        )
        return [
            p
            for frame in Dryer(build_mesh(case), case).frames()
            for ray in frame["trajectories"]
            for p in ray
        ]

    forward, reverse, still = (simulate(v) for v in (2, -2, 0))
    assert max(p["azimuth"] for p in forward) > 0.2
    assert min(p["azimuth"] for p in reverse) < -0.2
    for a, b, c in zip(forward, reverse, still, strict=True):
        assert a["radius"] ** 2 == pytest.approx(a["x"] ** 2 + a["y"] ** 2)
        assert a["x"] == pytest.approx(b["x"])
        assert a["y"] == pytest.approx(-b["y"])
        assert a["azimuth"] == pytest.approx(-b["azimuth"])
        assert a["tangential_speed"] == pytest.approx(-b["tangential_speed"])
        assert c["y"] == c["azimuth"] == c["tangential_speed"] == 0
        if a["age"] == 0 or a["radius"] == 0:
            assert a["azimuth"] == a["tangential_speed"] == 0


def test_free_flight_with_tangential_velocity_rotates_basis():
    """The azimuth of a drop with tangential speed follows drag."""
    from math import atan2, exp

    c = Case()
    d = Dryer(build_mesh(c), c)
    d.flow.u.zero_()
    d.trace_velocity[:, 2] = 2
    r = d.trace_radius[-1].item()
    mu = d.flow.mu[0, 0]
    speed = d.trace_velocity[-1].norm()
    rho = d.flow.rho
    reynolds = rho[0, 0] * speed * c.atomizer.diameter * 1e-6 / mu
    tau = d.feed_inertia / mu.item() / drag_factor(reynolds).item()
    lateral = 2 * tau * (1 - exp(-c.dt / tau))
    d._trace(c.dt, rho)
    assert d.azimuth[-1].item() == pytest.approx(atan2(lateral, r), rel=1e-12)
