"""Checks of the k-epsilon sources, wall treatment and spray dispersion."""

import json
from pathlib import Path

import pytest
import torch

from cases import flat
from processlab.spraydryer.case import Case
from processlab.spraydryer.mesh import build_mesh
from processlab.spraydryer.model import Dryer
from processlab.spraydryer.transport import transport
from processlab.spraydryer.turbulence import strain_squared


def example():
    """The turbulent example case."""
    return Case.read(
        json.loads(
            (Path(__file__).parents[2] / "examples/spraydryer/turbulent.json").read_text()
        )
    )


def test_inlet_conditions_and_wall():
    """Inlet k and epsilon and the wall treatment follow their formulas."""
    c = example()
    assert Case.read(c.json()) == c
    m = build_mesh(c)
    f = Dryer(m, c).flow
    t = f.turb
    for p in c.inlets:
        j = m.inlet_rings[p.name]
        speed2 = f.bc[j, 0] ** 2 + (f.bc[j, 2] / (m.radius[0] * m.centers[j])) ** 2
        k = 1.5 * (p.intensity / 100) ** 2 * speed2
        torch.testing.assert_close(t.inlet_k[j], k)
        torch.testing.assert_close(t.inlet_eps[j], 0.09**0.75 * k**1.5 / p.length_scale)
    torch.testing.assert_close(f.nu, f.mu + f.rho * t.nut)
    torch.testing.assert_close(t.nut, 0.09 * t.k**2 / t.epsilon)
    nu = f.mu[:, -1] / f.rho[:, -1]
    wall = t.wall_viscosity(nu)
    assert (wall >= nu).all()
    torch.testing.assert_close(wall[~t.log_layer], nu[~t.log_layer])
    torch.testing.assert_close(
        t.epsilon[:, -1],
        torch.where(t.log_layer, t.u_tau**3 / (0.41 * t.y), 2 * nu * t.k[:, -1] / t.y**2),
    )


@pytest.mark.parametrize(
    "data",
    [
        {"turbulence": "unknown"},
        {"intensity": -0.1},
        {"length_scale": 0},
        {"particle_schmidt": 0},
        {"drop_diffusion": 1},
    ],
)
def test_bad_inputs(data):
    """Invalid turbulence settings raise ValueError."""
    with pytest.raises(ValueError):
        flat(data)


def test_swirl_production_and_axial_shear():
    """Strain is zero for solid rotation and exact for simple shear."""
    c = Case(turbulence="k-epsilon")
    f = Dryer(build_mesh(c), c).flow
    f.u.zero_()
    f.u[..., 2] = 4 * f.r.square()
    # Solid-body rotation has zero strain. Exclude imposed inlet and stationary wall.
    assert strain_squared(f)[1:-1, :-1].max() < 1e-22
    f.u[..., 0] = 3 * f.r
    torch.testing.assert_close(
        strain_squared(f)[1:-1, 1:-1], torch.full_like(f.r[1:-1, 1:-1], 9)
    )
    f.u.zero_()
    z = (f.g.m.z[1:] + f.g.m.z[:-1]) / 2
    f.u[..., 2] = 2 * z[:, None] * f.r
    expected = 4 + (2 * z[:, None] / f.r).square()
    torch.testing.assert_close(strain_squared(f)[1:-1, 1:-1], expected[1:-1, 1:-1])


def test_homogeneous_decay():
    """Turbulence without shear decays at the implicit rate."""
    c = Case(turbulence="k-epsilon")
    f = Dryer(build_mesh(c), c).flow
    t = f.turb
    f.u.zero_()
    t.k.fill_(0.1)
    t.epsilon.fill_(0.2)
    t.nut.fill_(0.09 * 0.1**2 / 0.2)
    dt = 0.001
    t.advance(f, dt)
    # Interior, away from inlet and wall disturbances.
    assert t.k[10, 5].item() == pytest.approx(0.1 / (1 + 2 * dt), rel=1e-10)
    assert t.epsilon[10, 5].item() == pytest.approx(0.2 / (1 + 1.92 * 2 * dt), rel=1e-10)


def test_closed_diffusion_preserves_all_particle_inventories():
    """Diffusion alone conserves every particle quantity."""
    c = Case(turbulence="k-epsilon")
    run = Dryer(build_mesh(c), c)
    f, m = run.flow, run.m
    p = run.p
    p[5, 6] = torch.arange(1, 8)
    d = f.g.diffusion(f.turb.nut)
    mixed, out = transport(p, m.volume, c.dt, f.z * 0, f.radial * 0, diffusion=d)
    assert out.abs().max() == 0
    assert mixed.min() >= 0 and mixed[5, 7, 0] > 0
    torch.testing.assert_close(mixed.sum((0, 1)), p.sum((0, 1)), rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(mixed[..., 1], 2 * mixed[..., 0])


def test_dispersion_responds_to_local_drop_size_and_schmidt():
    """Smaller drops and a lower Schmidt number disperse more."""
    c = Case(turbulence="k-epsilon")
    run = Dryer(build_mesh(c), c)
    t = run.flow.turb
    torch.testing.assert_close(t.drop_diffusivity(0, 1), t.nut)
    run.p[:] = run.feed[0]
    large = run.drop_diffusivity()
    run.p[..., 2] *= 8  # halve local diameter with the same mass and density
    small = run.drop_diffusivity()
    assert ((large > 0) & (large < small) & (small < t.nut / c.particle_schmidt)).all()
    c.particle_schmidt *= 2
    torch.testing.assert_close(run.drop_diffusivity(), small / 2)


def test_spray_spread_and_balances():
    """Drop diffusion widens the spray with closed budgets."""

    def simulate(diffuse, dt):
        """Solid-weighted spray radius after 0.3 s."""
        c = example()
        c.drop_diffusion = diffuse
        c.dt = dt
        run = Dryer(build_mesh(c), c)
        for _ in range(round(0.3 / dt)):
            run.step(dt)
        assert run.error.max() < 1e-12
        assert run.flow.continuity < 1e-11
        fields = run.fields()
        for key in ("k", "epsilon", "eddy_viscosity"):
            assert torch.isfinite(fields[key]).all() and fields[key].min() > 0
        assert bool(fields["drop_diffusivity"].max() > 0) == diffuse
        solid = run.p[..., 0]
        return ((solid * run.flow.r.square()).sum() / solid.sum()).sqrt().item()

    radius = simulate(True, 0.003)
    assert radius > 1.1 * simulate(False, 0.003)
    assert simulate(True, 0.0015) == pytest.approx(radius, rel=0.02)


def test_laminar_ignores_turbulence_settings():
    """Turbulence settings have no effect on laminar runs."""
    c = Case()
    a = Dryer(build_mesh(c), c)
    c.inlets[0].intensity = 30
    c.drop_diffusion = False
    b = Dryer(build_mesh(c), c)
    assert b.flow.turb is None
    for run in (a, b):
        run.step(c.dt)
    assert "k" not in a.fields()
    for x, y in [(a.flow.u, b.flow.u), (a.p, b.p), (a.gas, b.gas)]:
        assert torch.equal(x, y)
