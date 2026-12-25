"""Inlet swirl, nozzle geometry and wall heat options."""

from math import exp, pi, radians, tan

import pytest
import torch

from cases import flat
from processlab.spraydryer.case import Case, GasInlet
from processlab.spraydryer.mesh import build_mesh
from processlab.spraydryer.model import Dryer
from processlab.spraydryer.physics import CA, CV, density


def test_angle_preserves_inlet_flow():
    """A swirl angle adds swirl without changing the inlet mass flow."""
    c = Case()
    c.inlets[0].outer = 0.6
    c.patches.append(GasInlet("Outer", inner=0.6, air=0.2, swirl_angle=-35))
    c.inlets[0].swirl_angle = 20
    m = build_mesh(c)
    run = Dryer(m, c)
    for p in c.inlets:
        band = m.inlet_rings[p.name]
        rho = density(p.air_temp, p.humidity)
        area = pi * m.radius[0] ** 2 * (p.outer**2 - p.inner**2)
        u = p.air * (1 + p.humidity) / (rho * area)
        expected = u * tan(radians(p.swirl_angle)) * m.centers[band] / p.outer
        torch.testing.assert_close(
            run.flow.bc[band, 2] / (m.centers[band] * m.radius[0]), expected
        )
        assert run.flow.rate[band].sum().item() == pytest.approx(p.air)


@pytest.mark.parametrize("depth", [0, 0.12, 1.2, 1.525, 1.85, 1.999])
def test_nozzle_plane_and_momentum(depth):
    """The nozzle sits on a mesh plane and the spray leaves with its cone angle."""
    c = Case(nr=5, nz=2)
    n = c.atomizer
    n.depth, n.angle = depth, 30
    m = build_mesh(c)
    i = m.nozzle_row
    assert m.z[i].item() == depth
    assert m.grid()["nz"] == len(m.z) - 1
    assert m.grid()["areas"][n.name] == pytest.approx(pi * (n.spray * m.radius[i].item()) ** 2)
    if depth == 1.525:
        assert m.radius[i].item() == pytest.approx(0.35)
    ref = build_mesh(Case()).grid()
    for w in c.walls:
        assert m.grid()["areas"][w.name] == pytest.approx(ref["areas"][w.name])
    run = Dryer(m, c)
    k = len(m.patches[n.name])
    frac = m.centers[:k] / n.spray
    axial, angular, radial = run.feed[:k, 4:].T
    torch.testing.assert_close(radial / axial, frac * tan(radians(n.angle)))
    assert angular.count_nonzero() == 0
    assert run.z.tolist() == [depth] * 3
    run.step(c.dt)
    assert run.p[:i].count_nonzero() == 0
    assert run.p[i, :, 0].sum() > 0
    assert (run.z > depth).all()
    assert run.error.max() < 1e-12


@pytest.mark.parametrize("ambient", [20, 165, 240, -10])
def test_wall_heat_matches_analytic_cell(ambient):
    """A wall cell relaxes to the ambient temperature exponentially."""
    c = Case()
    c.atomizer.feed = 0
    w = c.walls[1]
    w.heat_transfer, w.ambient = 25, ambient
    m = build_mesh(c)
    run = Dryer(m, c)
    i = len(m.patches[c.walls[0].name])
    gas = run.gas.clone()
    capacity = (CA * gas[i, -1, 0] + CV * gas[i, -1, 1]).item()
    ua = w.heat_transfer * m.sides[i, -1].item()
    t0 = c.inlets[0].air_temp
    expected = ambient + (t0 - ambient) * exp(-ua * c.dt / capacity)
    heat = run.walls.apply(run.gas, c.dt)
    assert run.fields()["temperature"][i, -1].item() == pytest.approx(expected)
    assert heat == pytest.approx((run.gas[..., 2] - gas[..., 2]).sum().item(), abs=1e-10)
    assert torch.equal(gas[:i], run.gas[:i])
    assert torch.equal(gas[:, :-1], run.gas[:, :-1])


def test_wall_budget_with_inserted_spray():
    """Energy closes with wall heat and an inserted nozzle."""
    c = Case(nz=12)
    c.atomizer.depth = 0.37
    c.atomizer.angle = 23
    for w in c.walls:
        w.heat_transfer = 15
        w.ambient = 10
    assert Case.read(c.json()) == c
    run = Dryer(build_mesh(c), c)
    energy = run.report()["inventory"]["energy"]
    wall = 0
    for _ in range(100):
        run.step(c.dt)
        f = run.report()
        wall += c.dt * f["wall_heat"]
        assert f["wall_heat"] < 0
        assert max(f["errors"].values()) < 1e-12
        # The external wall source is the only term beyond the flow budget.
        energy += (
            c.dt * (run.inflow[-1] - run.out[2] - run.powder[3] - 2.5e6 * run.out[1]).item()
        )
    assert f["wall_energy"] == pytest.approx(wall)
    assert f["inventory"]["energy"] == pytest.approx(energy + wall, rel=1e-12)


def test_close_edges_and_larger_mesh():
    """Nearly coincident patch edges do not make a sliver ring."""
    c = Case(nr=52, nz=125)
    c.inlets[0].outer = c.atomizer.spray - 1e-10
    c.patches.append(GasInlet("Outer", inner=c.inlets[0].outer))
    m = build_mesh(c)
    assert m.x.diff().min() > 1e-4
    assert m.grid()["areas"]["Nozzle"] == pytest.approx(
        pi * (0.5 * c.atomizer.spray) ** 2, rel=1e-13
    )
    run = Dryer(m, c)
    run.step(c.dt)
    assert run.error.max() < 1e-12


@pytest.mark.parametrize(
    ("attr", "value"), [("depth", -0.1), ("depth", 2), ("angle", 90), ("inner_angle", -90)]
)
def test_bad_nozzle(attr, value):
    """Invalid nozzle depth or angle raises ValueError."""
    c = Case()
    setattr(c.atomizer, attr, value)
    with pytest.raises(ValueError):
        build_mesh(c)


def test_hollow_cone_in_taper():
    """A hollow spray in the taper feeds only the annulus."""
    c = Case(nr=10, nz=25, duration=0.1)
    n = c.atomizer
    n.inner_diameter, n.depth, n.angle = 0.14, 1.525, 28
    assert Case.read(c.json()) == c
    m = build_mesh(c)
    run = Dryer(m, c)
    # R=0.35 m at this depth. The dry central opening has radius 0.07 m.
    assert c.spray_inner == pytest.approx(0.2)
    assert m.x[m.nozzle_rings.start].item() == pytest.approx(0.2)
    assert m.x[m.nozzle_rings.stop].item() == pytest.approx(n.spray)
    area = pi * ((0.35 * n.spray) ** 2 - 0.07**2)
    assert m.grid()["areas"][n.name] == pytest.approx(area)
    active = (m.centers > 0.2) & (m.centers < n.spray)
    assert run.feed[~active].count_nonzero() == 0
    mass = run.feed[active, :2].sum(1)
    torch.testing.assert_close(mass, n.feed * m.caps[m.nozzle_row, active] / area)
    assert mass.sum().item() == pytest.approx(n.feed)
    axial, angular, radial = run.feed[active, 4:].T
    frac = m.centers[active] / n.spray
    torch.testing.assert_close(radial / axial, frac * tan(radians(n.angle)))
    assert angular.count_nonzero() == 0
    assert run.x.tolist() == pytest.approx([0.2, 0.29, n.spray])
    for frame in run.frames():
        assert max(frame["errors"].values()) < 1e-12


def test_hollow_nozzle_coincident_inlet_and_coarse_grid():
    """Shared inlet and nozzle edges give one ring each on a coarse mesh."""
    c = Case(nr=2)
    c.atomizer.inner_diameter = 0.25
    c.inlets[0].outer = 0.25
    c.patches.append(GasInlet("Shroud", inner=0.25))
    m = build_mesh(c)
    assert m.x.tolist() == [0, 0.25, 0.38, 1]
    run = Dryer(m, c)
    assert run.feed[:, :2].sum(1).tolist() == pytest.approx([0, c.atomizer.feed, 0])
    assert run.flow.rate[0].item() == pytest.approx(c.inlets[0].air)


@pytest.mark.parametrize("inner", [-0.01, 0.38, 0.39, float("nan")])
def test_bad_inner_diameter(inner):
    """Invalid inner diameters raise ValueError."""
    with pytest.raises(ValueError):
        flat({"inner_diameter": inner})


def test_full_cone_default_and_local_diameter_limit():
    """The default is a full cone, limited by the local chamber diameter."""
    c = flat({"spray": 0.38})
    assert c.atomizer.inner_diameter == 0
    assert build_mesh(c).nozzle_rings.start == 0
    c.atomizer.inner_diameter = 0.2
    c.validate()
    c.atomizer.depth = 1.9
    with pytest.raises(ValueError, match="outer diameter"):
        build_mesh(c)


@pytest.mark.parametrize("inner_angle", [0, 12.5, 25])
def test_inner_cone_angle_controls_radial_momentum(inner_angle):
    """Radial momentum varies from the inner to the outer cone angle."""
    c = flat({"inner_diameter": 0.2, "angle": 25, "inner_angle": inner_angle, "depth": 0.3})
    assert Case.read(c.json()) == c
    m = build_mesh(c)
    run = Dryer(m, c)
    band = m.nozzle_rings
    axial, radial = run.feed[band, 4], run.feed[band, 6]
    fraction = (m.centers[band] - 0.2) / (0.38 - 0.2)
    expected = (1 - fraction) * tan(radians(inner_angle)) + fraction * tan(radians(25))
    torch.testing.assert_close(radial / axial, expected)
    c.atomizer.inner_angle = None
    original = Dryer(m, c)
    torch.testing.assert_close(run.feed[:, :6], original.feed[:, :6])
    assert not torch.allclose(radial, original.feed[band, 6])
    run.step(c.dt)
    assert run.error.max() < 1e-12


@pytest.mark.parametrize(
    ("diameter", "angle"), [(0, 1), (0.2, -1), (0.2, 26), (0.2, float("nan"))]
)
def test_invalid_inner_angle(diameter, angle):
    """Invalid inner cone angles raise ValueError."""
    with pytest.raises(ValueError):
        flat({"inner_diameter": diameter, "angle": 25, "inner_angle": angle})


@pytest.mark.parametrize("nr", [8, 24, 80])
@pytest.mark.parametrize("inner", [0.0, 0.075])
def test_chamber_grid_preserves_spray_moments(nr, inner):
    """Without nozzle fitting the spray area and momentum stay exact."""
    c = Case(nr=nr, fit_nozzle=False)
    n = c.atomizer
    n.spray, n.inner_diameter = 0.105, inner
    n.angle, n.inner_angle = 30, (15 if inner else 0)
    m = build_mesh(c)
    assert c == Case.read(c.json())
    torch.testing.assert_close(m.x.diff(), torch.full_like(m.x[:-1], 1 / nr))
    run = Dryer(m, c)
    # Independent integral over a disk or annulus, even inside one cell.
    a, b = inner / 2, n.spray * 0.5
    mean_r = (2 / 3) * (b**3 - a**3) / (b**2 - a**2)
    slope = tan(radians(n.inner_angle))
    slope += (mean_r - a) / (b - a) * (tan(radians(n.angle)) - slope)
    axial, angular, radial = run.feed[:, 4:].sum(0).tolist()
    assert m.grid()["areas"][n.name] == pytest.approx(pi * (b**2 - a**2))
    assert axial == pytest.approx(n.feed * n.speed)
    assert angular == 0
    assert radial == pytest.approx(axial * slope)


def test_tiny_nozzle_stays_inside_first_ring():
    """A nozzle smaller than one cell runs with closed budgets."""
    c = flat(
        {
            "nr": 32,
            "nz": 96,
            "fit_nozzle": False,
            "spray": 0.002,
            "inner_diameter": 0.001,
            "depth": 0.25,
            "speed": 25,
            "diameter": 30,
            "feed": 0.005,
            "angle": 30,
            "inner_angle": 18,
            "dt": 0.00025,
        }
    )
    m = build_mesh(c)
    assert m.nozzle_rings == slice(0, 1)
    run = Dryer(m, c)
    assert run.feed[1:].count_nonzero() == 0
    assert run.x.tolist() == pytest.approx([0.001, 0.0015, 0.002])
    for _ in range(40):
        run.step(c.dt)
    assert run.error.max() < 1e-12
    assert 0 < run.peak_courant < run.peak_spray_courant < 1
    assert run.evaporated > 0
    with pytest.raises(ValueError):
        Case.read({"fit_nozzle": "false"})


def test_shared_cell_has_distinct_launch_rays_and_zero_spin():
    """Drops in one cell launch at distinct angles without spin."""
    c = flat(
        {
            "fit_nozzle": False,
            "spray": 0.002,
            "inner_diameter": 0.001,
            "inner_angle": 18,
            "angle": 30,
            "speed": 25,
            "swirl": 2,
            "dt": 0.0001,
            "duration": 0.1,
        }
    )
    m = build_mesh(c)
    run = Dryer(m, c)
    assert m.nozzle_rings == slice(0, 1)
    vz, vr, vt = run.trace_velocity.T
    assert run.feed[:, 5].count_nonzero() == vt.count_nonzero() == 0
    inner, outer = tan(radians(18)), tan(radians(30))
    assert (vr / vz).tolist() == pytest.approx([inner, (inner + outer) / 2, outer])
    r0 = run.trace_radius.clone()
    run.step(c.dt)
    assert ((run.trace_radius - r0) / run.z).tolist() == pytest.approx(
        [inner, (inner + outer) / 2, outer], rel=0.005
    )
    assert run.p[..., 5].count_nonzero() == 0
    run.step(c.dt)
    assert run.p[..., 5].abs().max() > 0  # angular momentum from gas drag


def test_angle_drives_first_transport_step():
    """A wider spray spreads further in the first step."""

    def spread(angle):
        """Drop number outside the nozzle rings after one transport step."""
        c = flat(
            {"angle": angle, "swirl": 0, "profile": [[0.5, 0], [0.5, 2]], "walls": ["Shell"]}
        )
        m = build_mesh(c)
        run = Dryer(m, c)
        run._transport(c.dt)
        return run.p[:, m.nozzle_rings.stop :, 0].sum().item()

    assert spread(30) > spread(0) + 1e-8
