"""Reduced closures in SI units. Thermal enthalpies use liquid water at 0 °C as reference."""

from collections.abc import Callable, Sequence
from math import pi, radians, tan
from typing import Any, cast, overload

import torch

from .case import Case
from .mesh import Mesh

RHO_SOLID, RHO_WATER = 1450, 1000
CA, CV, CS, CL = 1005, 1860, 1500, 4180
LATENT = 2.5e6
PRESSURE = 101325.0
GAS_CONSTANT = 287.05  # dry air, J/(kg K)
GRAVITY = 9.81
PRANDTL, SCHMIDT = 0.7, 0.6
# Bracket floor (°C), root-finding steps and tolerance (K) for the drop temperature.
COLDEST, ITERATIONS, TOLERANCE = -30.0, 64, 1e-9


def tangent(degrees: float | torch.Tensor) -> float | torch.Tensor:
    """Tangent of an angle in degrees, a number or a tensor.

    Parameters
    ----------
    degrees : float or torch.Tensor
        Angle in degrees.

    Returns
    -------
    float or torch.Tensor
        Tangent, a tensor if the input is one.
    """
    if torch.is_tensor(degrees):
        return torch.tan(torch.deg2rad(degrees))
    return tan(radians(degrees))


def power(x: torch.Tensor, p: float) -> torch.Tensor:
    """Raise x >= 0 to the power p < 1, with a zero derivative at x = 0, not an infinite one.

    Cells without drops have zero diameter and Reynolds number. Automatic
    differentiation would turn the infinite slope there into NaN.

    Parameters
    ----------
    x : torch.Tensor
        Base. Values that are not positive give zero.
    p : float
        Exponent below one.

    Returns
    -------
    torch.Tensor
        The power, elementwise.
    """
    positive = x > 0
    x = torch.where(positive, x, 1.0)
    return torch.where(positive, x.sqrt() if p == 0.5 else x.pow(p), 0.0)


def viscosity(temperature: torch.Tensor) -> torch.Tensor:
    """Air dynamic viscosity (Pa s) from gas temperature (°C), Sutherland's law.

    Parameters
    ----------
    temperature : torch.Tensor
        Gas temperature, °C.

    Returns
    -------
    torch.Tensor
        Dynamic viscosity, Pa s.
    """
    kelvin = temperature + 273.15
    t = kelvin / 273.0
    return 1.716e-5 * t * t.sqrt() * (273.0 + 111.0) / (kelvin + 111.0)


@overload
def density(temperature: float, humidity: float) -> float: ...
@overload
def density(temperature: torch.Tensor, humidity: float | torch.Tensor) -> torch.Tensor: ...
@overload
def density(temperature: float, humidity: torch.Tensor) -> torch.Tensor: ...
def density(
    temperature: float | torch.Tensor, humidity: float | torch.Tensor
) -> float | torch.Tensor:
    """Humid air density (kg/m³) at 1 atm from temperature (°C) and kg vapour/kg dry air.

    Parameters
    ----------
    temperature : float or torch.Tensor
        Gas temperature, °C.
    humidity : float or torch.Tensor
        Vapour per dry air, kg/kg.

    Returns
    -------
    float or torch.Tensor
        Density, kg/m³. A float if both inputs are.
    """
    kelvin = temperature + 273.15
    return PRESSURE * (1 + humidity) / (GAS_CONSTANT * kelvin * (1 + humidity / 0.622))


def vapour_pressure(temperature: torch.Tensor) -> torch.Tensor:
    """Saturation pressure of water (Pa) from the Antoine equation.

    Parameters
    ----------
    temperature : torch.Tensor
        Temperature, °C.

    Returns
    -------
    torch.Tensor
        Saturation pressure, Pa.
    """
    return 133.322 * 10 ** (8.07131 - 1730.63 / (233.426 + temperature))


def saturation_humidity(temperature: torch.Tensor) -> torch.Tensor:
    """Vapour per dry air (kg/kg) over water at 1 atm.

    The vapour pressure is capped just below ambient, as in OpenFOAM's
    liquidEvaporationBoil. A drop near 100 °C then boils as fast as heat arrives.

    Parameters
    ----------
    temperature : torch.Tensor
        Surface temperature, °C.

    Returns
    -------
    torch.Tensor
        Saturation humidity, kg/kg dry air.
    """
    vapour = vapour_pressure(temperature).clamp_max(0.999 * PRESSURE)
    return 0.622 * vapour / (PRESSURE - vapour)


def equilibrium_moisture(
    temperature: torch.Tensor,
    humidity: torch.Tensor,
    sorption: Sequence[float | torch.Tensor],
) -> torch.Tensor:
    """Bound water (kg/kg dry solids) in equilibrium with the gas, GAB isotherm.

    sorption holds the monolayer water loading and the GAB constants C and K. The
    water activity is the relative humidity of the gas at its own temperature.

    Parameters
    ----------
    temperature : torch.Tensor
        Gas temperature, °C.
    humidity : torch.Tensor
        Vapour per dry air, kg/kg.
    sorption : sequence of float or torch.Tensor
        Monolayer water loading (kg/kg dry solids), C and K.

    Returns
    -------
    torch.Tensor
        Equilibrium water loading, kg/kg dry solids.
    """
    monolayer, c, k = sorption
    vapour = PRESSURE * humidity / (0.622 + humidity)
    activity = k * (vapour / vapour_pressure(temperature)).clamp_max(1)
    return monolayer * c * activity / ((1 - activity) * (1 - activity + c * activity))


def drag_factor(reynolds: torch.Tensor) -> torch.Tensor:
    """Drag over Stokes drag, Cd Re / 24. Schiller–Naumann, then Newton above Re = 1000.

    Parameters
    ----------
    reynolds : torch.Tensor
        Particle Reynolds number.

    Returns
    -------
    torch.Tensor
        Drag factor.
    """
    return torch.where(reynolds > 1000, 0.424 / 24 * reynolds, 1 + power(reynolds, 2 / 3) / 6)


def transfer(
    d: torch.Tensor,
    number: float | torch.Tensor,
    speed: torch.Tensor,
    rho: torch.Tensor,
    gas_temp: torch.Tensor,
    drop_temp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Heat (W/K) and vapour (kg/s) conductances of drops slipping at speed (m/s).

    Ranz–Marshall for Nu and Sh. Gas properties are taken at the film
    temperature of the two-thirds rule, with fixed Prandtl and Schmidt numbers.
    rho is the density of the surrounding gas (kg/m³).

    Parameters
    ----------
    d : torch.Tensor
        Drop diameter, m.
    number : float or torch.Tensor
        Number of drops.
    speed : torch.Tensor
        Slip speed, m/s.
    rho : torch.Tensor
        Gas density, kg/m³.
    gas_temp : torch.Tensor
        Gas temperature, °C.
    drop_temp : torch.Tensor
        Drop temperature, °C.

    Returns
    -------
    heat : torch.Tensor
        Heat conductance, W/K.
    vapour : torch.Tensor
        Vapour conductance, kg/s.
    """
    film = (2 * drop_temp + gas_temp) / 3
    mu = viscosity(film)
    root = power(rho * (gas_temp + 273.15) / (film + 273.15) * speed * d / mu, 0.5)
    shape = pi * d * number * mu
    heat = (2 + 0.6 * PRANDTL ** (1 / 3) * root) * shape * CA / PRANDTL
    vapour = (2 + 0.6 * SCHMIDT ** (1 / 3) * root) * shape / SCHMIDT
    return heat, vapour


def gas_temperature(gas: torch.Tensor) -> torch.Tensor:
    """Gas temperature from the cell inventories.

    Parameters
    ----------
    gas : torch.Tensor
        Dry air (kg), vapour (kg) and sensible enthalpy (J) in the last dimension.

    Returns
    -------
    torch.Tensor
        Temperature, °C.
    """
    dry, vapour, h = gas.unbind(-1)
    return h / (CA * dry + CV * vapour)


def ratio(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-100) -> torch.Tensor:
    """Divide a by b, with zero for unpopulated cells.

    Parameters
    ----------
    a : torch.Tensor
        Numerator.
    b : torch.Tensor
        Denominator. Cells where it is not positive give zero.
    eps : float, optional
        Least denominator used in the division.

    Returns
    -------
    torch.Tensor
        The quotient, elementwise.
    """
    return torch.where(b > 0, a / b.clamp_min(eps), 0.0)


def diameter(
    solid: torch.Tensor,
    liquid: torch.Tensor,
    number: torch.Tensor,
    shell: float | torch.Tensor = 0.0,
) -> torch.Tensor:
    """Shrink drops with their water until the water loading falls to shell.

    Below it the outer diameter stays fixed and the particle turns porous.

    Parameters
    ----------
    solid : torch.Tensor
        Solids mass, kg.
    liquid : torch.Tensor
        Water mass, kg.
    number : torch.Tensor
        Number of drops.
    shell : float or torch.Tensor, optional
        Water loading where the diameter locks, kg/kg dry solids.

    Returns
    -------
    torch.Tensor
        Mean drop diameter, m. Zero without drops.
    """
    volume = solid / RHO_SOLID + torch.maximum(liquid, shell * solid) / RHO_WATER
    return power(6 / pi * ratio(volume, number), 1 / 3)


def relax(
    velocity: torch.Tensor,
    carrier: float | torch.Tensor,
    tau: torch.Tensor,
    dt: float | torch.Tensor,
    acceleration: float | torch.Tensor = 0,
) -> torch.Tensor:
    """Exact constant Stokes drag step with frozen carrier and body force.

    Parameters
    ----------
    velocity : torch.Tensor
        Particle velocity at the start, m/s.
    carrier : float or torch.Tensor
        Carrier velocity, m/s.
    tau : torch.Tensor
        Response time, s.
    dt : float or torch.Tensor
        Time step, s.
    acceleration : float or torch.Tensor, optional
        Body acceleration, m/s².

    Returns
    -------
    torch.Tensor
        Velocity at the end of the step, m/s.
    """
    return velocity + (carrier + acceleration * tau - velocity) * (-torch.expm1(-dt / tau))


def drag(
    gas_v: torch.Tensor,
    particle_v: torch.Tensor,
    gas_mass: torch.Tensor,
    mass: torch.Tensor,
    evaporated: torch.Tensor,
    tau: torch.Tensor,
    acceleration: torch.Tensor,
    dt: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coupled Stokes relaxation for (u_z, u_r, r u_theta).

    Masses are post-evaporation amounts. Vapour joins at the particle
    velocity. The remaining slip decays with both phases free to accelerate.

    Parameters
    ----------
    gas_v : torch.Tensor
        Gas velocity components.
    particle_v : torch.Tensor
        Particle velocity components.
    gas_mass : torch.Tensor
        Gas mass of each cell, kg.
    mass : torch.Tensor
        Particle mass of each cell, kg.
    evaporated : torch.Tensor
        Water evaporated in this step, kg.
    tau : torch.Tensor
        Drag response time, s.
    acceleration : torch.Tensor
        Body acceleration of the particles, per component.
    dt : float or torch.Tensor
        Time step, s.

    Returns
    -------
    velocity : torch.Tensor
        New particle velocity.
    reaction : torch.Tensor
        Change of the gas velocity.
    """
    entrained = (evaporated / gas_mass)[..., None] * (particle_v - gas_v)
    slip = particle_v - gas_v - entrained
    loading = (mass / gas_mass)[..., None]
    effective = tau[..., None] / (1 + loading)
    final = relax(slip, 0, effective, dt, acceleration)
    loss = (slip + dt * acceleration - final) / (1 + loading)
    return particle_v + dt * acceleration - loss, entrained + loading * loss


def temperatures(
    gas: torch.Tensor, particles: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gas and drop temperatures of all cells.

    Parameters
    ----------
    gas : torch.Tensor
        Gas inventories: dry air, vapour, sensible enthalpy.
    particles : torch.Tensor
        Spray inventories: solids, water, count, sensible enthalpy first.

    Returns
    -------
    gas_temp : torch.Tensor
        Gas temperature, °C.
    drop_temp : torch.Tensor
        Drop temperature, °C. Zero in cells without drops.
    """
    solid, liquid, _, hp = particles[..., :4].unbind(-1)
    return gas_temperature(gas), ratio(hp, CS * solid + CL * liquid)


def root(
    residual: Callable[[torch.Tensor], torch.Tensor], x1: torch.Tensor, x2: torch.Tensor
) -> torch.Tensor:
    """Bracketed root of a decreasing residual, elementwise.

    Chandrupatla's method: inverse quadratic steps where they are safe,
    bisection otherwise. The root stays bracketed by x1 and x2.

    Parameters
    ----------
    residual : callable
        Maps a tensor of arguments to a tensor of residuals of the same shape.
    x1 : torch.Tensor
        One end of each bracket.
    x2 : torch.Tensor
        Other end of each bracket.

    Returns
    -------
    torch.Tensor
        Root of each element.
    """
    f1 = residual(x1)
    if f1.requires_grad:
        # Automatic differentiation: find the root without it. One Newton step
        # of zero length then carries the exact derivatives of the root.
        with torch.no_grad():
            x = root(residual, x1, x2)
        x.requires_grad_()
        f = residual(x)
        (slope,) = torch.autograd.grad(f.sum(), x, retain_graph=True)
        return x.detach() - (f - f.detach()) / torch.where(slope != 0, slope, 1.0)
    f2 = residual(x2)
    x3, f3 = x2, f2
    step = torch.full_like(x1, 0.5)
    for _ in range(ITERATIONS):
        # Stop once every bracket is narrower than the tolerance.
        if not (((x2 - x1).abs() > TOLERANCE) & (f1 != 0)).any():
            break
        x = x1 + step * (x2 - x1)
        f = residual(x)
        same = (f < 0) == (f1 < 0)
        x3, f3 = torch.where(same, x1, x2), torch.where(same, f1, f2)
        x2, f2 = torch.where(same, x2, x1), torch.where(same, f2, f1)
        x1, f1 = x, f
        xi = (x1 - x2) / (x3 - x2)
        phi = (f1 - f2) / (f3 - f2)
        safe = (1 - (1 - xi).sqrt() < phi) & (phi < xi.sqrt())
        quadratic = f1 / (f1 - f2) * f3 / (f3 - f2) - (x3 - x1) / (x2 - x1) * f1 / (
            f3 - f1
        ) * f2 / (f2 - f3)
        limit = (0.1 * TOLERANCE / (x2 - x1).abs()).clamp_max(0.5)
        step = torch.where(safe, quadratic, 0.5)
        step = torch.maximum(torch.minimum(step, 1 - limit), limit)
    return torch.where(f1.abs() < f2.abs(), x1, x2)


def blown(g: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Bird correction: the leaving vapour thickens the thermal boundary layer.

    Parameters
    ----------
    g : torch.Tensor
        Heat conductance without blowing.
    e : torch.Tensor
        Evaporated amount in the matching units.

    Returns
    -------
    torch.Tensor
        Reduced heat conductance.
    """
    phi = ratio(CV * e, g).clamp_max(50)
    positive = phi > 0
    return g * torch.where(positive, phi / torch.expm1(torch.where(positive, phi, 1.0)), 1.0)


def unhindered(
    t: torch.Tensor, humidity: torch.Tensor, k: float | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaporation (kg) from a wet surface at t, and its slope in the humidity.

    Parameters
    ----------
    t : torch.Tensor
        Surface temperature, °C.
    humidity : torch.Tensor
        Gas humidity, kg/kg dry air.
    k : float or torch.Tensor
        Vapour conductance times the time step, kg.

    Returns
    -------
    evaporation : torch.Tensor
        Evaporated mass, kg.
    slope : torch.Tensor
        Evaporation per unit saturation excess.
    """
    excess = (saturation_humidity(t) - humidity).clamp_min(0)
    # Stefan flow: ln(1 + B) with B = (Ys - Y) / (1 - Ys) in mass fractions.
    a = k * torch.log1p(excess / (1 + humidity))
    return a, ratio(a, excess)


def wet_bulb_rate(
    gas_temp: torch.Tensor,
    humidity: torch.Tensor,
    lo: torch.Tensor,
    g: torch.Tensor,
    k: torch.Tensor,
) -> torch.Tensor:
    """Evaporation (kg) of fully wet drops that have settled at the wet-bulb temperature.

    Parameters
    ----------
    gas_temp : torch.Tensor
        Gas temperature, °C.
    humidity : torch.Tensor
        Gas humidity, kg/kg dry air.
    lo : torch.Tensor
        Lower end of the temperature bracket, °C.
    g : torch.Tensor
        Heat conductance times the step, J/K.
    k : torch.Tensor
        Vapour conductance times the step, kg.

    Returns
    -------
    torch.Tensor
        Evaporated mass, kg.
    """

    def residual(t: torch.Tensor) -> torch.Tensor:
        e = unhindered(t, humidity, k)[0]
        return blown(g, e) * (gas_temp - t) - e * (LATENT + (CV - CL) * t)

    return unhindered(root(residual, lo, gas_temp), humidity, k)[0]


def dry(
    gas_temp: torch.Tensor,
    humidity: torch.Tensor,
    inv_air: torch.Tensor,
    inv_cg: torch.Tensor,
    hp: torch.Tensor,
    cp: torch.Tensor,
    wet: torch.Tensor,
    span: torch.Tensor,
    g: torch.Tensor,
    k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward Euler step of the coupled drop heat and water balance.

    g (J/K) and k (kg) are the heat and vapour conductances times the step.
    inv_air and inv_cg are the reciprocal dry air mass and gas heat capacity
    of the cell. Both are zero for a passive drop in a fixed gas. wet (kg) is
    the water above the equilibrium loading and span (kg) is the water between
    the critical and equilibrium loadings. Returns the heat to the drops (J), the
    evaporated mass (kg) and the temperature at which the vapour leaves (°C).

    Parameters
    ----------
    gas_temp : torch.Tensor
        Gas temperature at the start of the step, °C.
    humidity : torch.Tensor
        Gas humidity at the start of the step, kg/kg dry air.
    inv_air : torch.Tensor
        Reciprocal dry air mass, 1/kg.
    inv_cg : torch.Tensor
        Reciprocal gas heat capacity, K/J.
    hp : torch.Tensor
        Sensible enthalpy of the drops, J.
    cp : torch.Tensor
        Heat capacity of the drops, J/K.
    wet : torch.Tensor
        Water above equilibrium, kg.
    span : torch.Tensor
        Water between the critical and equilibrium loadings, kg.
    g : torch.Tensor
        Heat conductance times the step, J/K.
    k : torch.Tensor
        Vapour conductance times the step, kg.

    Returns
    -------
    heat : torch.Tensor
        Heat to the drops, J.
    evaporated : torch.Tensor
        Evaporated mass, kg.
    temperature : torch.Tensor
        Temperature at which the vapour leaves, °C.
    """
    drop_temp = ratio(hp, cp)
    lo = torch.minimum(drop_temp, gas_temp).clamp_max(COLDEST)
    hi = torch.maximum(drop_temp, gas_temp)

    # Characteristic drying curve. Below critical moisture the rate is the
    # wet-bulb rate of the gas at the start of the step, scaled linearly with
    # the end-of-step moisture above equilibrium. The wet-bulb rate needs a
    # root find. Skip it where even all the heat the gas can supply, over at
    # least 1.8 MJ/kg of latent heat, leaves the drops above critical moisture.
    steady = torch.zeros_like(wet)
    slowing = (wet > 0) & (wet < span + g * (gas_temp - lo) / 1.8e6)
    if slowing.any():
        steady[slowing] = wet_bulb_rate(
            gas_temp[slowing], humidity[slowing], lo[slowing], g[slowing], k[slowing]
        )
    slowing = slowing & (wet < span + steady)
    falling = torch.where(slowing, steady * ratio(wet, span + steady), wet)

    def rates(t: torch.Tensor, i: Any = ...) -> tuple[torch.Tensor, torch.Tensor]:
        a, slope = unhindered(t, humidity[i], k[i])
        # The gas humidity at the end of the step limits the driving force.
        e = torch.minimum(a / (1 + slope * inv_air[i]), falling[i])
        heat = blown(g[i], e)
        return heat * (gas_temp[i] - t) / (1 + (CV * e + heat) * inv_cg[i]), e

    # With the drying curve in control the heat balance is linear in the
    # end temperature of the drops.
    heat = blown(g, falling)
    share = heat / (1 + (CV * falling + heat) * inv_cg)
    t = ratio(hp + share * gas_temp - falling * LATENT, share + cp + (CV - CL) * falling)
    # Elsewhere the surface is wet, and a bracketed root find gives the temperature.
    inside = torch.maximum(torch.minimum(t, hi), lo)
    free = (rates(inside)[1] < falling) | (inside != t)
    if free.any():

        def residual(x: torch.Tensor) -> torch.Tensor:
            q, e = rates(x, free)
            return hp[free] + q - e * (LATENT + CV * x) - (cp[free] - CL * e) * x

        t = t.masked_scatter(free, root(residual, lo[free], hi[free]))
    return *rates(t), t


def bound(
    gas_temp: torch.Tensor,
    humidity: torch.Tensor,
    solid: float | torch.Tensor,
    liquid: torch.Tensor,
    critical: float | torch.Tensor,
    sorption: Sequence[float | torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Water above equilibrium, and between the critical and equilibrium loadings (kg).

    Equilibrium follows the gas at the start of the step and never exceeds
    the critical water loading. Drops below equilibrium do not take up water.

    Parameters
    ----------
    gas_temp : torch.Tensor
        Gas temperature, °C.
    humidity : torch.Tensor
        Gas humidity, kg/kg dry air.
    solid : float or torch.Tensor
        Solids mass, kg.
    liquid : torch.Tensor
        Water mass, kg.
    critical : float or torch.Tensor
        Critical water loading, kg/kg dry solids.
    sorption : sequence or None
        GAB isotherm parameters. None means zero equilibrium water.

    Returns
    -------
    wet : torch.Tensor
        Water above equilibrium, kg.
    span : torch.Tensor
        Water between the critical and equilibrium loadings, kg.
    """
    equilibrium: float | torch.Tensor = 0.0
    if sorption is not None:
        equilibrium = equilibrium_moisture(gas_temp, humidity, sorption).clamp_max(critical)
    span = cast(torch.Tensor, (critical - equilibrium) * solid)
    return (liquid - equilibrium * solid).clamp_min(0), span


def exchange(
    gas: torch.Tensor,
    particles: torch.Tensor,
    g: torch.Tensor,
    k: torch.Tensor,
    critical: float | torch.Tensor = 0.0,
    sorption: Sequence[float | torch.Tensor] | None = None,
) -> torch.Tensor:
    """Local implicit heat exchange and evaporation, in place. Returns the vapour mass.

    Parameters
    ----------
    gas : torch.Tensor
        Gas inventories: dry air, vapour, sensible enthalpy. Changed in place.
    particles : torch.Tensor
        Spray inventories. Water and enthalpy are changed in place.
    g : torch.Tensor
        Heat conductance times the step, J/K.
    k : torch.Tensor
        Vapour conductance times the step, kg.
    critical : float or torch.Tensor, optional
        Critical water loading, kg/kg dry solids.
    sorption : sequence, optional
        GAB isotherm parameters.

    Returns
    -------
    torch.Tensor
        Evaporated water of each cell, kg.
    """
    # Read from copies. Automatic differentiation keeps the values it has seen.
    air, vapour, h = gas.clone().unbind(-1)
    solid, liquid, _, hp = particles[..., :4].clone().unbind(-1)
    cg, cp = CA * air + CV * vapour, CS * solid + CL * liquid
    wet, span = bound(h / cg, vapour / air, solid, liquid, critical, sorption)
    q, evaporated, t = dry(h / cg, vapour / air, 1 / air, 1 / cg, hp, cp, wet, span, g, k)
    carried = CV * evaporated * t
    particles[..., 3] += q - evaporated * LATENT - carried
    gas[..., 2] += carried - q
    gas[..., 1] += evaporated
    particles[..., 1] -= evaporated
    return evaporated


class WallExchange:
    """Exchange sensible heat between the outer gas cells and fixed ambient reservoirs.

    Parameters
    ----------
    m : Mesh
        Mesh with the wall patch areas.
    c : Case
        Case with the wall patches.
    """

    def __init__(self, m: Mesh, c: Case) -> None:
        areas = [m.patches[p.name] for p in c.walls]
        self.ua = torch.cat(
            [area * p.heat_transfer for p, area in zip(c.walls, areas, strict=True)]
        )
        self.ambient = torch.cat(
            [torch.zeros_like(area) + p.ambient for p, area in zip(c.walls, areas, strict=True)]
        )
        # A dead wall still has a derivative with respect to its conductance.
        self.active = bool(self.ua.any()) or self.ua.requires_grad
        self.total = torch.zeros((), dtype=self.ua.dtype)  # J added in the last step

    def apply(self, gas: torch.Tensor, dt: float | torch.Tensor) -> float:
        """Exact frozen-capacity update. Positive joules enter the gas.

        Parameters
        ----------
        gas : torch.Tensor
            Gas inventories. The enthalpy of the outer ring is changed in place.
        dt : float or torch.Tensor
            Time step, s.

        Returns
        -------
        float
            Heat added to the gas, J.
        """
        if not self.active:
            return 0.0
        dry, vapour, h = gas[:, -1].clone().unbind(-1)
        capacity = CA * dry + CV * vapour
        heat = (h - capacity * self.ambient) * torch.expm1(-dt * self.ua / capacity)
        gas[:, -1, 2] += heat
        self.total = heat.sum()
        return self.total.item()
