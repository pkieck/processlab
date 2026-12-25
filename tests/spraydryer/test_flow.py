"""Independent checks for the transient momentum and pressure solve."""

import json
from math import pi
from pathlib import Path

import pytest
import torch

from cases import flat
from processlab.spraydryer.case import Case
from processlab.spraydryer.flow import Flow
from processlab.spraydryer.mesh import build_mesh
from processlab.spraydryer.model import Dryer, totals
from processlab.spraydryer.physics import CA, CV, density
from processlab.spraydryer.transport import divergence


def check_continuity(flow):
    """Check that the face fluxes conserve volume and no flow crosses axis or wall."""
    assert flow.continuity < 1e-11
    torch.testing.assert_close(flow.z[0], flow.inlet)
    # Each row sheds the gas that no longer fits it at ambient pressure.
    through = flow.inlet.sum() + torch.cat(
        (flow.excess.new_zeros(1), flow.excess.sum(1).cumsum(0))
    )
    torch.testing.assert_close(flow.z.sum(1), through, rtol=1e-11, atol=1e-13)
    assert flow.radial[:, [0, -1]].abs().max() == 0


@pytest.mark.parametrize(("temperature", "mu"), [(20, 1.81424862e-5), (165, 2.43976375e-5)])
def test_pipe_develops_and_converges(temperature, mu):
    """Pipe flow converges to the Poiseuille pressure drop and profile."""
    radius, length, air = 0.012, 0.18, 0.001
    # Dry air per second. The gas also carries the default inlet humidity.
    rho = density(temperature, 0.008)
    flow = air * 1.008 / rho
    theory = 8 * mu * length * flow / (pi * radius**4)
    errors = []
    for n in (8, 16, 32):
        c = flat(
            {
                "nr": n,
                "nz": 3 * n,
                "profile": [[radius, 0], [radius, length]],
                "walls": ["Pipe"],
                "air": air,
                "air_temp": temperature,
                "swirl": 0,
                "dt": 0.002,
            }
        )
        m = build_mesh(c)
        f = Flow(m, c)
        # Projection from rest gives an almost uniform initial outlet profile.
        mean = flow / (pi * radius**2)
        expected = mean * (2 - m.x[1:] ** 2 - m.x[:-1] ** 2)
        assert (f.uz[-1] - expected).abs().max() > 0.5 * mean
        for _ in range(150):
            f.step(c.dt)
        check_continuity(f)
        assert (f.uz[-1] - expected).abs().mean() < 0.01 * mean
        errors.append(abs(f.drop / theory - 1))
        print(n, f.drop, theory, errors[-1])
    assert errors[2] < errors[1] < errors[0]
    assert errors[-1] < 0.01


def test_projection_removes_divergence_in_taper():
    """Projection leaves no divergence in the tapered chamber."""
    c = Case(nr=13, nz=27)
    c.atomizer.depth = 1.48
    m = build_mesh(c)
    f = Flow(m, c)
    uz = torch.sin(f.r * 13)
    ur = torch.cos(f.r * 8)
    z, r = f.g.flux(uz, ur)
    assert divergence(z, r).abs().max() > 0.001
    z, r, p, _ = f.projection.project(uz, ur, f.inlet, c.dt)
    assert divergence(z, r).abs().max() < 1e-11
    assert p.abs().max() > 0


def test_core_jet_generates_internal_recirculation():
    """The jet example develops reverse flow and stays near ambient pressure."""
    c = Case.read(
        json.loads((Path(__file__).parents[2] / "examples/spraydryer/jet.json").read_text())
    )
    m = build_mesh(c)
    run = Dryer(m, c)
    f = run.flow
    assert f.uz.min() > 0
    for _ in range(60):
        run.step(c.dt)
        check_continuity(f)
    assert f.z[1:-1].min() < 0
    assert f.z[-1].min() > 0
    assert run.report()["reverse_volume"] > 0.05
    assert run.error.max() < 1e-12
    # The mixing streams keep every cell close to ambient pressure.
    dry, vapour, h = run.gas.unbind(-1)
    fitting = m.volume * density(h / (CA * dry + CV * vapour), vapour / dry)
    torch.testing.assert_close(dry + vapour, fitting, rtol=0.03, atol=0)
    assert (dry / m.volume).max() > 1.1 * (dry / m.volume).min()


def test_outlet_backflow_budget_and_exhaust_sampling():
    """Exhaust values sample outgoing gas only and backflow is budgeted."""
    c = Case()
    c.atomizer.feed = 0
    run = Dryer(build_mesh(c), c)
    f = run.flow
    # Route a return stream through the innermost two outlet rings.
    q = f.z[-1, 0].item() + 0.02
    f.z[-1, 0] -= q
    f.z[-1, 1] += q
    f.radial[-1, 1] += q
    check_continuity(f)
    run.gas[-1, :, 2] *= 0.6
    run.gas[-1, :, 1] *= 2
    outward = f.z[-1].clamp_min(0)
    run.inventory = totals(run.gas, run.p)
    run.step(c.dt)
    report = run.report()
    # Directly sample outgoing fluxes, excluding the incoming reservoir.
    mass = run.gas[-1, :, :2].sum(-1, keepdim=True)
    dry, vapour, h = ((run.gas[-1] / mass) * outward[:, None]).sum(0)
    assert run.backflow[0].item() == pytest.approx(0.02 / 1.008)
    net = (dry + vapour).item() - run.backflow[:2].sum().item()
    assert net == pytest.approx(c.inlets[0].air * 1.008)
    assert report["temperature"] == pytest.approx((h / (CA * dry + CV * vapour)).item())
    assert report["humidity"] == pytest.approx((vapour / dry).item())
    assert report["gas_out"] + report["gas_backflow"] == pytest.approx((dry + vapour).item())
    assert max(report["errors"].values()) < 1e-12


def test_swirl_reversal_and_momentum_feedback():
    """Reversing swirl mirrors the flow, and swirl and feed both change it."""

    def simulate(swirl, feed):
        """Flow after 45 steps with the given swirl and feed."""
        c = Case()
        c.inlets[0].swirl = swirl
        c.atomizer.feed = feed
        run = Dryer(build_mesh(c), c)
        for _ in range(45):
            run.step(c.dt)
        return run.flow

    a, b = simulate(2, 0), simulate(-2, 0)
    assert a.ut.abs().max() > 1
    torch.testing.assert_close(a.ut, -b.ut)
    torch.testing.assert_close(a.pressure, b.pressure)
    assert not torch.allclose(a.ur, simulate(0, 0).ur)
    assert not torch.allclose(a.uz, simulate(2, 0.01).uz)


def test_fine_angle_and_mesh():
    """A fine mesh takes fractional angles and reports the expected Courant number."""
    c = Case(nr=100, nz=257, dt=0.0005, duration=0.01)
    c.inlets[0].swirl_angle = 35.25
    c.atomizer.angle = 7.125
    run = Dryer(build_mesh(c), c)
    f = run.flow
    assert f.uz.shape == (257, 100)
    z, r = f.z, f.radial
    # Outflow equals half the sum of absolute fluxes for projected cells.
    traffic = z[1:].abs() + z[:-1].abs() + r[:, 1:].abs() + r[:, :-1].abs()
    expected = 0.5 * c.dt * (traffic / f.mass).max().item()
    run.step(c.dt)
    assert run.report()["peak_courant"] == pytest.approx(expected)
    check_continuity(f)
    assert run.error.max() < 1e-12


def test_viscosity_tracks_local_temperature_and_wall_cooling():
    """Viscosity follows the local temperature, including wall cooling."""
    c = Case()
    c.atomizer.feed = 0
    c.walls[0].heat_transfer = 350
    run = Dryer(build_mesh(c), c)
    start = run.flow.mu.clone()
    run.step(c.dt)
    fields = run.fields()
    t = fields["temperature"] + 273.15
    expected = 1.716e-5 * (t / 273) ** 1.5 * 384 / (t + 111)
    torch.testing.assert_close(fields["viscosity"], expected, rtol=1e-12, atol=1e-16)
    assert run.flow.mu[0, -1] < start[0, -1]
    assert run.flow.side_nu[0, -1] > run.flow.mu[0, -1]
    assert run.flow.side_nu[0, -1] < run.flow.mu[0, -2]
    check_continuity(run.flow)


def test_cooled_gas_contracts_and_slows():
    """Gas cooled by the wall becomes denser and slower at the same mass flow."""
    c = flat(
        {
            "nr": 8,
            "nz": 40,
            "profile": [[0.05, 0], [0.05, 2]],
            "walls": ["Pipe"],
            "air": 0.01,
            "air_temp": 200,
            "swirl": 0,
            "feed": 0,
            "dt": 0.02,
            "duration": 6,
        }
    )
    c.walls[0].heat_transfer = 120
    m = build_mesh(c)
    run = Dryer(m, c)
    for _ in range(c.steps):
        run.step(c.dt)
    f = run.flow
    check_continuity(f)
    report = run.report()
    assert report["temperature"] < 150
    # The same mass leaves, but the cooled gas is denser and slower.
    assert report["gas_out"] == pytest.approx(0.01 * 1.008, rel=1e-4)
    fields = run.fields()
    rho_in = density(200, 0.008)
    rho_out = (fields["density"][-1] * m.caps[-1]).sum().item() / m.caps[-1].sum().item()
    assert rho_out > 1.1 * rho_in
    speed_out = f.z[-1].sum().item() / (rho_out * m.caps[-1].sum().item())
    assert (f.uz[-1] * m.caps[-1]).sum().item() / m.caps[-1].sum().item() == pytest.approx(
        speed_out, rel=0.06
    )
    assert f.bc[:, 0].mean().item() > 1.1 * speed_out
    # Every cell holds the mass that fits it at ambient pressure.
    dry, vapour, h = run.gas.unbind(-1)
    fitting = m.volume * density(h / (CA * dry + CV * vapour), vapour / dry)
    torch.testing.assert_close(dry + vapour, fitting, rtol=1e-4, atol=0)
    # Dense gas at the cold wall sinks faster than the reference gas would.
    assert f.reference == pytest.approx(rho_in)
