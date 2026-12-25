"""Checks of transport, drag, drop exchange and property closures."""

from math import exp, pi

import pytest
import torch

from processlab.spraydryer.mesh import FP
from processlab.spraydryer.physics import (
    CA,
    CL,
    CS,
    CV,
    LATENT,
    RHO_SOLID,
    RHO_WATER,
    density,
    diameter,
    drag,
    drag_factor,
    equilibrium_moisture,
    exchange,
    gas_temperature,
    relax,
    saturation_humidity,
    temperatures,
    transfer,
    viscosity,
)
from processlab.spraydryer.transport import transport


@pytest.mark.parametrize("seed", [3, 4375])
def test_large_courant_transport(seed):
    """Transport stays positive and conservative at large Courant numbers."""
    rng = torch.Generator().manual_seed(seed)
    old = torch.rand(12, 5, 3, dtype=FP, generator=rng)
    incoming = torch.rand(5, 3, dtype=FP, generator=rng)
    z = torch.randn(13, 5, dtype=FP, generator=rng) * 20
    z[0] = 0
    z[-1] = z[-1].abs()
    r = torch.randn(12, 6, dtype=FP, generator=rng) * 20
    r[:, 0] = r[:, -1] = 0
    new, out = transport(old, torch.ones_like(old[..., 0]), 1, z, r, incoming)
    assert (new >= 0).all()
    torch.testing.assert_close(
        old.sum((0, 1)) + incoming.sum(0), new.sum((0, 1)) + out.sum(0), rtol=1e-12, atol=1e-13
    )


def test_drag_reaction_and_vapour_momentum():
    """Drag and evaporation conserve momentum apart from the body force."""
    gas = torch.tensor([1.0, 2.0, -3.0], dtype=FP)
    spray = torch.tensor([4.0, -1.0, 2.0], dtype=FP)
    mg, mp, evap, tau = torch.tensor([1.2, 0.3, 0.1, 0.03], dtype=FP)
    accel = torch.tensor([9.81, 0.4, 0.0], dtype=FP)
    dt = 0.02
    new, delta = drag(gas, spray, mg, mp, evap, tau, accel, dt)
    before = (mg - evap) * gas + (mp + evap) * spray
    after = mg * (gas + delta) + mp * new
    torch.testing.assert_close(after - before, mp * accel * dt, rtol=1e-12, atol=1e-14)


def test_linear_slip():
    """Relaxation follows the exponential solution."""
    v = torch.tensor([2.0, 3.0, 4.0], dtype=FP)
    tau = torch.tensor(0.1, dtype=FP)
    initial = v.clone()
    for _ in range(10):
        v = relax(v, 1, tau, 0.01)
    torch.testing.assert_close(v, 1 + (initial - 1) * exp(-1), rtol=1e-13, atol=1e-14)


def cell(air_temp, humidity=0.0, air=1.0, s=0.001, liquid=0.002, d=1e-4, drop_temp=25):
    """One still cell of gas and drops of equal diameter."""
    gas = torch.tensor([[air, air * humidity, air * (CA + CV * humidity) * air_temp]], dtype=FP)
    n = 6 * (s / RHO_SOLID + liquid / RHO_WATER) / (pi * d**3)
    return gas, torch.tensor([[s, liquid, n, (s * CS + liquid * CL) * drop_temp]], dtype=FP)


GAB = (0.06, 10, 0.9)


def advance(gas, p, dt, critical=0.0, sorption=None, shell=0.0):
    """One still-gas exchange step. Returns the starting diameter and the vapour mass."""
    d = diameter(*p.T[:3], shell)
    still = torch.zeros_like(d)
    heat, vapour = transfer(d, p[:, 2], still, still + 1, *temperatures(gas, p))
    return d, exchange(gas, p, dt * heat, dt * vapour, critical, sorption)


def bound_moisture(gas):
    """Equilibrium moisture of the solids in this gas."""
    return equilibrium_moisture(gas_temperature(gas), gas[:, 1] / gas[:, 0], GAB).item()


def energy(gas, p):
    """Enthalpy of gas and drops, including the latent heat of the vapour."""
    return (gas[0, 2] + p[0, 3] + LATENT * gas[0, 1]).item()


def test_closed_cell():
    """A closed cell conserves water and energy while the drops dry out."""
    gas, p = cell(180)
    s, liquid, n = p[0, :3].tolist()
    initial = energy(gas, p)
    previous = 1e-4
    plateau = []
    for _ in range(200):
        d, _ = advance(gas, p, 0.01)
        assert d.item() <= previous + 1e-16
        previous = d.item()
        assert energy(gas, p) == pytest.approx(initial, rel=1e-12)
        assert (gas[0, 1] + p[0, 1]).item() == pytest.approx(liquid, rel=1e-12)
        tg, tp = temperatures(gas, p)
        assert 24.99 <= tp <= tg + 1e-10
        if p[0, 1] > 0.5 * liquid:
            plateau.append(tp.item())
    # The drops hold the wet-bulb temperature while free water remains.
    assert 38 < plateau[-1] < 46 and max(plateau) < 46
    assert p[0, 1] == 0
    assert diameter(*p.T[:3]).item() == pytest.approx((6 * s / (pi * RHO_SOLID * n)) ** (1 / 3))
    assert p[0, 0] == s and p[0, 2] == n


def test_falling_rate_stops_at_equilibrium_and_locks_diameter():
    """Drying ends at the equilibrium water loading with a fixed diameter."""
    # Humid gas at 90 °C holds a few percent of water in the solids.
    gas, p = cell(90, humidity=0.05)
    s = p[0, 0].item()
    initial = energy(gas, p)
    free, _ = cell(90, humidity=0.05)
    unhindered = p.clone()
    locked = None
    for _ in range(1000):
        limit = bound_moisture(gas)
        advance(gas, p, 0.02, critical=1.0, sorption=GAB, shell=1.0)
        advance(free, unhindered, 0.02)
        moisture = p[0, 1].item() / s
        assert moisture >= limit - 1e-15
        # Hindered drying never runs ahead of free evaporation.
        assert p[0, 1] >= unhindered[0, 1] - 1e-15
        if moisture < 1 and locked is None:
            locked = diameter(*p.T[:3], 1.0).item()
        assert energy(gas, p) == pytest.approx(initial, rel=1e-12)
    assert 0.03 < bound_moisture(gas) < 0.05
    assert p[0, 1].item() / s == pytest.approx(bound_moisture(gas), abs=1e-6)
    assert diameter(*p.T[:3], 1.0).item() == pytest.approx(locked, rel=1e-12)
    assert locked > diameter(*p.T[:3]).item()
    # Bound water lets the particle approach the gas temperature.
    tg, tp = temperatures(gas, p)
    assert tp.item() == pytest.approx(tg.item(), abs=0.01)


def test_small_gas_cell_saturates():
    """Little gas saturates at the drop temperature."""
    gas, p = cell(60, air=0.005)
    water = (gas[0, 1] + p[0, 1]).item()
    initial = energy(gas, p)
    for _ in range(300):
        advance(gas, p, 0.05)
    tg, tp = temperatures(gas, p)
    humidity = (gas[0, 1] / gas[0, 0]).item()
    assert p[0, 1] > 0.001
    assert humidity == pytest.approx(saturation_humidity(tp).item(), rel=1e-6)
    assert tg.item() == pytest.approx(tp.item(), abs=1e-6)
    assert (gas[0, 1] + p[0, 1]).item() == pytest.approx(water, rel=1e-12)
    assert energy(gas, p) == pytest.approx(initial, rel=1e-12)


def test_step_size_has_little_effect_on_drying():
    """The water loading depends weakly on the time step."""

    def moisture(dt):
        """Water loading of the drops after 0.3 s."""
        gas, p = cell(180)
        for _ in range(round(0.3 / dt)):
            advance(gas, p, dt, critical=1.0, sorption=GAB, shell=1.0)
        return (p[0, 1] / p[0, 0]).item()

    assert moisture(0.03) == pytest.approx(moisture(0.001), abs=0.08)


def test_closures():
    """Saturation, drag and transfer correlations match reference values."""
    # A psychrometric reference at 45 °C, and the cap above the boiling point.
    t = torch.tensor([45.0, 120.0, 150.0], dtype=FP)
    ws = saturation_humidity(t)
    assert ws[0].item() == pytest.approx(0.0650, rel=0.02)
    assert ws[1] == ws[2] and ws[2].item() == pytest.approx(0.622 * 999)
    re = torch.tensor([0.0, 1.0, 1000.0, 1000.0001, 4000.0], dtype=FP)
    factor = drag_factor(re)
    assert factor[0] == 1 and factor[1].item() == pytest.approx(7 / 6)
    assert factor[2].item() == pytest.approx(factor[3].item(), rel=1e-3)
    assert factor[4].item() == pytest.approx(0.424 * 4000 / 24)
    d, hot, cold = (torch.tensor(v, dtype=FP) for v in (1e-4, 165.0, 45.0))
    mu = viscosity((2 * cold + hot) / 3)
    rho = torch.tensor(0.8, dtype=FP)
    still = transfer(d, 1, torch.tensor(0.0, dtype=FP), rho, hot, cold)
    assert still[0].item() == pytest.approx(2 * pi * 1e-4 * mu.item() * CA / 0.7)
    assert still[1].item() == pytest.approx(2 * pi * 1e-4 * mu.item() / 0.6)
    moving = transfer(d, 1, torch.tensor(8.0, dtype=FP), rho, hot, cold)
    # The Reynolds number uses the gas density at the film temperature.
    film = 0.8 * (165 + 273.15) / (85 + 273.15)
    root = (film * 8e-4 / mu.item()) ** 0.5
    assert moving[0] / still[0] == pytest.approx(1 + 0.3 * root * 0.7 ** (1 / 3))
    assert moving[1] / still[1] == pytest.approx(1 + 0.3 * root * 0.6 ** (1 / 3))


def test_gas_density_and_sorption_isotherm():
    """Gas density and the GAB isotherm match reference values."""
    # Dry air at 20 °C, and the lighter humid air at the same temperature.
    assert density(20.0, 0.0) == pytest.approx(1.204, rel=1e-3)
    assert density(165.0, 0.0) == pytest.approx(0.8056, rel=1e-3)
    assert density(20.0, 0.01) < density(20.0, 0.0)
    # GAB reference values at 10% and 50% relative humidity, K = 0.9, C = 10.
    t = torch.tensor([60.0, 60.0, 60.0, 120.0], dtype=FP)
    ws = saturation_humidity(torch.tensor(60.0, dtype=FP)).item()
    vapour = 101325 * ws / (0.622 + ws)
    humid = [0.622 * f * vapour / (101325 - f * vapour) for f in (0.1, 0.5, 2.0)]
    x = equilibrium_moisture(t, torch.tensor([*humid, humid[1]], dtype=FP), GAB)
    assert x[0].item() == pytest.approx(0.06 * 10 * 0.09 / (0.91 * 1.81))
    assert x[1].item() == pytest.approx(0.06 * 10 * 0.45 / (0.55 * 5.05))
    # Supersaturated gas counts as saturated. Hotter gas binds less water.
    assert x[2].item() == pytest.approx(0.06 * 10 * 0.9 / (0.1 * 9.1))
    assert x[3] < 0.25 * x[1]


def test_no_feed_or_saturated():
    """Humid gas and empty cells exchange nothing."""
    # Gas more humid than saturation at the drop temperature, and an empty cell.
    gas = torch.tensor([[1, 0.2, (CA + 0.2 * CV) * 40], [1, 0, 1e5]], dtype=FP)
    p = torch.tensor([[0.01, 0.02, 1e6, (0.01 * CS + 0.02 * CL) * 40], [0, 0, 0, 0]], dtype=FP)
    before = p.clone()
    assert advance(gas, p, 1)[1].sum() == 0
    assert torch.isfinite(p).all() and torch.isfinite(gas).all()
    torch.testing.assert_close(p, before, rtol=1e-12, atol=0)


def test_transport_matrix_matches_face_balance():
    """The solved transport satisfies an independent finite-volume balance."""
    from processlab.spraydryer.transport import operator

    rng = torch.Generator().manual_seed(7)

    def rand(*shape: int):
        """Uniform random tensor from the seeded generator."""
        return torch.rand(*shape, generator=rng, dtype=FP)

    volume = 0.5 + rand(7, 4)
    z, r = rand(8, 4) - 0.5, rand(7, 5) - 0.5
    az, ar = rand(8, 4), rand(7, 5)
    rhs = rand(7, 4, 3) - 0.5
    dt = 0.25
    x = operator(volume, dt, z, r, az, ar).solve(rhs)

    # Independent FV balance using zero exterior states.
    def flux(u, q, d):
        """Upwind advective minus diffusive flux along the first axis."""
        faces = torch.cat((torch.zeros_like(u[:1]), u, torch.zeros_like(u[:1])))
        return q[..., None] * torch.where(q[..., None] > 0, faces[:-1], faces[1:]) - d[
            ..., None
        ] * faces.diff(dim=0)

    axial = flux(x, z, az).diff(dim=0)
    radial = flux(x.transpose(0, 1), r.T, ar.T).diff(dim=0).transpose(0, 1)
    torch.testing.assert_close(
        volume[..., None] * x + dt * (axial + radial), rhs, atol=1e-13, rtol=1e-12
    )
