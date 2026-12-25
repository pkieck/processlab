"""Steady state of the dryer as one nonlinear system, differentiable in its inputs.

    python -m processlab.spraydryer.steady case.json --gradient moisture

The transient model marches the same balances in time. Here every cell holds
the gas velocity (u_z, u_r, r u_theta), gauge pressure, vapour mass fraction,
sensible enthalpy per kg gas, ln k and ln epsilon, the spray solids per
volume, and the moisture, heat and momentum of the drops per kg of solids.
Newton's method drives all balances to zero together. The Jacobian comes from
automatic differentiation, and one transposed solve then gives the gradient of
any output with respect to all inputs.
"""

import argparse
import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from math import isfinite, pi
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
import torch
from scipy.sparse import coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import splu
from torch.autograd import forward_ad

from .case import Case, GasInlet
from .economics import PER_PRODUCT, SENSITIVE, economics
from .flow import Flow, Geometry, Projection, avg
from .mesh import FP, Mesh, build_mesh
from .model import BALANCES, Dryer, OutletMoisture
from .physics import (
    CA,
    CL,
    COLDEST,
    CS,
    CV,
    GRAVITY,
    LATENT,
    RHO_SOLID,
    RHO_WATER,
    bound,
    density,
    diameter,
    drag_factor,
    root,
    transfer,
    unhindered,
    viscosity,
)
from .transport import divergence, outgoing
from .turbulence import C1, C2, C_MU, FLOOR, KAPPA, KEpsilon, strain_squared

INLET = ("air", "air_temp", "humidity", "intensity", "length_scale")
NOZZLE = (
    "feed",
    "solids",
    "feed_temp",
    "diameter",
    "speed",
    "angle",
    "critical_moisture",
    "monolayer_moisture",
    "gab_c",
    "gab_k",
)
WALL = ("heat_transfer", "ambient")
# The inlet gas carries this trace of fresh feed (kg solids/m³), so that drops
# have a moisture, a temperature and a velocity in every cell the gas reaches.
TRACE = 1e-12
FAINT = 1e-3 * TRACE  # least loading that weighs the mixing of drop properties
# Moisture span (kg/kg) over which drying stops when critical equals equilibrium moisture.
SPAN = 1e-3
BAND = 0.05  # of the drying span, above critical moisture, over which the limit lifts
REACH = 2  # cells between an unknown and the furthest balance that reads it
# Solids per chamber volume, then water, heat and momentum per kg of solids.
SPRAY = ("solids", "moisture", "drop_heat", "drop_axial", "drop_angular", "drop_radial")


class _Flow(Flow):
    """The transient flow's stress terms, evaluated on a state it does not own.

    Parameters
    ----------
    g : Geometry
        Mesh geometry.
    """

    def __init__(self, g: Geometry) -> None:
        self.g, self.r, self.turb = g, g.r, None


class _Turbulence(KEpsilon):
    """Wall function of KEpsilon without a state of its own.

    Parameters
    ----------
    g : Geometry
        Mesh geometry.
    """

    def __init__(self, g: Geometry) -> None:
        self.y = g.rdist[:, -1] / (1 + g.slope[:, -1].square()).sqrt()


def blowing(g: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Apply physics.blown with a series near zero, so that its gradient is finite there.

    Parameters
    ----------
    g : torch.Tensor
        Heat conductance without blowing, W/K.
    e : torch.Tensor
        Evaporation rate, kg/s.

    Returns
    -------
    torch.Tensor
        Reduced heat conductance, W/K.
    """
    phi = (CV * e / g).clamp_max(50)
    small = phi < 1e-5
    return g * torch.where(small, 1 - phi / 2, phi / torch.expm1(torch.where(small, 1.0, phi)))


def wet_bulb(
    gas_temp: torch.Tensor, humidity: torch.Tensor, gamma: torch.Tensor
) -> torch.Tensor:
    """Evaporation per unit vapour conductance of drops at the wet-bulb temperature.

    gamma is the heat conductance over the vapour conductance (J/(kg K)). The
    root is found without gradients. One Newton step from it then carries the
    exact derivatives of the root with respect to the three arguments.

    Parameters
    ----------
    gas_temp : torch.Tensor
        Gas temperature, °C.
    humidity : torch.Tensor
        Gas humidity, kg/kg dry air.
    gamma : torch.Tensor
        Heat over vapour conductance, J/(kg K).

    Returns
    -------
    torch.Tensor
        Evaporation per unit vapour conductance.
    """

    def residual(
        t: torch.Tensor, gas_temp: torch.Tensor, humidity: torch.Tensor, gamma: torch.Tensor
    ) -> torch.Tensor:
        e = unhindered(t, humidity, 1.0)[0]
        return blowing(gamma, e) * (gas_temp - t) - e * (LATENT + (CV - CL) * t)

    fixed = [a.detach() for a in (gas_temp, humidity, gamma)]
    with torch.no_grad():
        lo = fixed[0].clamp_max(COLDEST)
        t = root(lambda t: residual(t, *fixed), lo, fixed[0])
    with torch.enable_grad():
        t.requires_grad_()
        (slope,) = torch.autograd.grad(residual(t, *fixed).sum(), t)
    t = t.detach()
    t = t - residual(t, gas_temp, humidity, gamma) / slope
    return unhindered(t, humidity, 1.0)[0]


def drying(
    d: torch.Tensor,
    slip: torch.Tensor,
    rho: torch.Tensor,
    gas_temp: torch.Tensor,
    humidity: torch.Tensor,
    drop_temp: torch.Tensor,
    moisture: torch.Tensor,
    critical: torch.Tensor,
    sorption: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaporation (kg/s) and heat uptake (W) of one drop: the transient step as a rate.

    Characteristic drying curve: below the critical water loading the rate is the
    wet-bulb rate scaled with the loading above equilibrium. The transient
    step lifts that limit abruptly at the critical loading, which a drop warmer
    than the wet bulb feels as a jump. Here the limit lifts over BAND instead.

    Parameters
    ----------
    d : torch.Tensor
        Drop diameter, m.
    slip : torch.Tensor
        Slip speed, m/s.
    rho : torch.Tensor
        Gas density, kg/m³.
    gas_temp : torch.Tensor
        Gas temperature, °C.
    humidity : torch.Tensor
        Gas humidity, kg/kg dry air.
    drop_temp : torch.Tensor
        Drop temperature, °C.
    moisture : torch.Tensor
        Water loading of the drop, kg/kg dry solids.
    critical : torch.Tensor
        Critical water loading, kg/kg dry solids.
    sorption : sequence of torch.Tensor
        GAB isotherm parameters.

    Returns
    -------
    rate : torch.Tensor
        Evaporation rate, kg/s.
    heat : torch.Tensor
        Heat uptake, W.
    """
    conductance, vapour = transfer(d, 1.0, slip, rho, gas_temp, drop_temp)
    wet, span = bound(gas_temp, humidity, 1.0, moisture, critical, sorption)
    wetness = wet / (span + SPAN)
    free = unhindered(drop_temp, humidity, vapour)[0]
    slowed = vapour * wet_bulb(gas_temp, humidity, conductance / vapour) * wetness
    rate = torch.minimum(free, slowed + ((wetness - 1) / BAND).clamp(0, 1) * free)
    return rate, blowing(conductance, rate) * (gas_temp - drop_temp)


def carried(
    phi: torch.Tensor,
    z: torch.Tensor,
    r: torch.Tensor,
    dz: torch.Tensor | None = None,
    dr: torch.Tensor | None = None,
) -> torch.Tensor:
    """Net outflow of each field from each cell, first-order upwind with face diffusion.

    The same balance as transport.operator. Boundary faces carry the cell
    value out and bring nothing in. Boundary conductances pull towards zero.

    Parameters
    ----------
    phi : torch.Tensor
        Cell values, [axial, radial] with an optional field dimension.
    z : torch.Tensor
        Axial face flows.
    r : torch.Tensor
        Radial face flows.
    dz : torch.Tensor, optional
        Diffusive conductances of the axial faces. Give both dz and dr, or neither.
    dr : torch.Tensor, optional
        Diffusive conductances of the radial faces.

    Returns
    -------
    torch.Tensor
        Net outflow in the shape of phi.
    """
    faces: list[Any] = [z.clamp_min(0), z.clamp_max(0), r.clamp_min(0), r.clamp_max(0), dz, dr]
    if phi.dim() == 3:
        faces = [None if a is None else a[..., None] for a in faces]
    down, up, out, inward, dz, dr = faces
    net = (down[1:] - up[:-1] + out[:, 1:] - inward[:, :-1]) * phi
    net[1:] -= down[1:-1] * phi[:-1]
    net[:-1] += up[1:-1] * phi[1:]
    net[:, 1:] -= out[:, 1:-1] * phi[:, :-1]
    net[:, :-1] += inward[:, 1:-1] * phi[:, 1:]
    if dz is not None:
        net += (dz[1:] + dz[:-1] + dr[:, 1:] + dr[:, :-1]) * phi
        net[1:] -= dz[1:-1] * phi[:-1]
        net[:-1] -= dz[1:-1] * phi[1:]
        net[:, 1:] -= dr[:, 1:-1] * phi[:, :-1]
        net[:, :-1] -= dr[:, 1:-1] * phi[:, 1:]
    return net


TOLERANCE = 1e-9  # scaled residual of the balances at a steady state


def read_inputs(case: Case) -> dict[str, torch.Tensor]:
    """Every differentiable input of a case, by '<patch name>.<field>'.

    Parameters
    ----------
    case : Case
        The case.

    Returns
    -------
    dict of str to torch.Tensor
        Scalar tensors.
    """
    values = {}
    for p in case.inlets:
        for key in INLET:
            values[f"{p.name}.{key}"] = getattr(p, key)
        key = "swirl" if p.swirl_angle is None else "swirl_angle"
        values[f"{p.name}.{key}"] = getattr(p, key)
    nozzle = case.atomizer
    for key in NOZZLE:
        values[f"{nozzle.name}.{key}"] = getattr(nozzle, key)
    if nozzle.inner_angle is not None:
        values[f"{nozzle.name}.inner_angle"] = nozzle.inner_angle
    for wall in case.walls:
        for key in WALL:
            values[f"{wall.name}.{key}"] = getattr(wall, key)
    return {k: torch.tensor(float(v), dtype=FP) for k, v in values.items()}


class Steady:
    """Solve a case for its steady state, then report it or differentiate it.

    x holds the unknowns as [axial, radial, variable]. inputs maps
    '<patch name>.<field>' to scalar tensors. Edit them before solve().

    Parameters
    ----------
    mesh : Mesh
        Mesh of the case.
    case : Case
        The case.
    """

    def __init__(self, mesh: Mesh, case: Case) -> None:
        case.validate()
        self.m, self.c = mesh, case
        self.g = Geometry(mesh)
        self.flow = _Flow(self.g)
        self.turbulent = case.turbulence == "k-epsilon"
        self.spray = case.atomizer.feed > 0
        self.names = ["u_z", "u_r", "angular", "pressure", "vapour", "enthalpy"]
        if self.turbulent:
            self.turb = _Turbulence(self.g)
            self.names += ["ln_k", "ln_epsilon"]
        self.first = len(self.names)  # of the spray densities
        if self.spray:
            self.names += SPRAY
        self.inputs = read_inputs(case)
        self.x: torch.Tensor = None  # type: ignore[assignment]  # set by iterate()
        self.iterations = 0
        self.residual_norm = float("inf")
        self._factor: Any = None  # SuperLU of the scaled Jacobian at the solution
        self.lagged = False

    # Inputs and boundary values

    def boundary(self, v: dict[str, torch.Tensor]) -> SimpleNamespace:
        """Everything fixed by the inputs: inlet profiles, feed, wall data and scales.

        Parameters
        ----------
        v : dict of str to torch.Tensor
            Input values, laid out as inputs.

        Returns
        -------
        types.SimpleNamespace
            Boundary values and scales, as attributes.
        """
        m, c, g = self.m, self.c, self.g
        weights = m.x.square().diff() * ((1 - m.x[:-1] ** 2) + (1 - m.x[1:] ** 2))
        columns: dict[str, list[torch.Tensor]] = {
            key: [] for key in ("rate", *INLET[1:], "swirl")
        }
        for inlet in c.inlets:
            band = m.inlet_rings[inlet.name]
            w = weights[band]

            def inlet_input(key: str, inlet: GasInlet = inlet) -> torch.Tensor:
                return v[f"{inlet.name}.{key}"]

            columns["rate"].append(inlet_input("air") * w / w.sum())
            for key in INLET[1:]:
                columns[key].append(inlet_input(key).expand_as(w))
            if inlet.swirl_angle is None:
                rim = inlet_input("swirl")
            else:
                rho = density(inlet_input("air_temp"), inlet_input("humidity"))
                flux = inlet_input("air") * (1 + inlet_input("humidity"))
                bulk = flux / (rho * m.patches[inlet.name].sum())
                rim = bulk * torch.tan(torch.deg2rad(inlet_input("swirl_angle")))
            columns["swirl"].append(rim * m.centers[band] / inlet.outer)
        rate, temperature, humidity, intensity, length, swirl = (
            torch.cat(a) for a in columns.values()
        )
        b = SimpleNamespace(rate=rate, temperature=temperature)
        # rate is dry air, inlet is all gas (kg/s per ring).
        b.inlet = rate * (1 + humidity)
        b.inlet_rho = density(temperature, humidity)
        b.reference = b.inlet.sum() / (b.inlet / b.inlet_rho).sum()
        speed = b.inlet / (b.inlet_rho * m.caps[0])
        b.bc = torch.stack(
            (speed, torch.zeros_like(speed), m.radius[0] * m.centers * swirl), -1
        )
        b.inlet_mu = viscosity(temperature)
        # Vapour and sensible enthalpy per kg of inlet gas.
        b.gas = torch.stack((humidity, (CA + CV * humidity) * temperature), -1) / (
            1 + humidity[:, None]
        )
        total = b.inlet.sum()
        # Flow entering through the outlet has the mixed inlet composition.
        b.reservoir = (b.inlet[:, None] * b.gas).sum(0) / total
        k = (1.5 * (intensity / 100) ** 2 * (speed.square() + swirl.square())).clamp_min(FLOOR)
        epsilon = (C_MU**0.75 * k.pow(1.5) / length).clamp_min(FLOOR)
        b.k, b.epsilon, b.nut = k, epsilon, C_MU * k.square() / epsilon
        b.turbulence = torch.stack((k, epsilon), -1)
        b.turbulence_reservoir = (b.inlet[:, None] * b.turbulence).sum(0) / total

        nozzle = c.atomizer

        def get(key: str) -> torch.Tensor:
            return v[f"{nozzle.name}.{key}"]

        s = get("solids")
        volume = s / RHO_SOLID + (1 - s) / RHO_WATER
        # Solids in one drop (kg). All drops share it, so their number is not an unknown.
        b.grain = s * pi * (get("diameter") * 1e-6) ** 3 / (6 * volume)
        area = m.patches[nozzle.name]
        band = m.nozzle_rings
        inner = c.spray_inner
        if c.fit_nozzle:
            x = m.centers[band].clamp(inner, nozzle.spray)
        else:
            edges = m.x.clamp(inner, nozzle.spray)
            lo, hi = edges[:-1][band], edges[1:][band]
            x = (2 / 3) * (lo * lo + lo * hi + hi * hi) / (lo + hi)
        outer_slope = torch.tan(torch.deg2rad(get("angle")))
        if nozzle.inner_angle is None:
            radial = outer_slope * x / nozzle.spray
        else:
            inner_slope = torch.tan(torch.deg2rad(get("inner_angle")))
            fraction = (x - inner) / (nozzle.spray - inner)
            radial = inner_slope + fraction * (outer_slope - inner_slope)
        # Water, heat and momentum (axial, angular, radial) per kg of solids.
        moisture = (1 - s) / s
        heat = (CS + CL * moisture) * get("feed_temp")
        launch = (1 + moisture) * get("speed")
        zero = torch.zeros(len(m.centers), dtype=FP)
        pad = zero[: band.start], zero[band.stop :]
        b.fresh = torch.stack((moisture, heat))
        b.launch = torch.stack(
            (launch + zero, zero, torch.cat((pad[0], launch * radial, pad[1]))), -1
        )
        b.feed = torch.cat((pad[0], get("feed") * s * area / area.sum(), pad[1]))
        # The trace of feed in the inlet gas moves with that gas.
        b.seed = TRACE * b.inlet / b.inlet_rho
        b.seeded = (1 + moisture) * b.bc
        b.seeded = torch.stack((b.seeded[:, 0], b.seeded[:, 2], b.seeded[:, 1]), -1)
        b.critical = get("critical_moisture")
        b.shell = torch.minimum(b.critical, (1 - s) / s)
        b.sorption = get("monolayer_moisture"), get("gab_c"), get("gab_k")
        b.ua = torch.cat([m.patches[p.name] * v[f"{p.name}.heat_transfer"] for p in c.walls])
        b.ambient = torch.cat(
            [v[f"{p.name}.ambient"].expand_as(m.patches[p.name]) for p in c.walls]
        )

        # Pressure smoothing time for the face fluxes: one cell at the bulk
        # inlet speed. It plays the part of the time step in the transient model.
        bulk = total / (b.reference * m.caps[0].sum())
        b.smoothing = (g.dz * g.width).mean().sqrt() / bulk
        b.scales = self._scales(b, bulk.item(), get("speed").item())
        return b

    def _scales(
        self, b: SimpleNamespace, bulk: float, speed: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Typical sizes of each unknown and of each balance, for conditioning and tolerances.

        Parameters
        ----------
        b : types.SimpleNamespace
            Boundary values.
        bulk : float
            Bulk inlet speed, m/s.
        speed : float
            Spray launch speed, m/s.

        Returns
        -------
        unknown : torch.Tensor
            Size of each unknown.
        balance : torch.Tensor
            Size of each balance.
        """
        radius = self.m.radius[0].item()
        total = b.inlet.sum().item()
        vapour, enthalpy = b.reservoir.abs().tolist()
        vapour, enthalpy = max(vapour, 1e-3), max(enthalpy, 1e3)
        unknown = [bulk, bulk, bulk * radius, b.reference.item() * bulk**2, vapour, enthalpy]
        balance = [total * bulk, total * bulk, total * bulk * radius, total]
        balance += [total * vapour, total * enthalpy]
        if self.turbulent:
            k = max(b.turbulence_reservoir[0].item(), 0.01 * bulk**2)
            epsilon = C_MU**0.75 * k**1.5 / (0.1 * radius)
            unknown += [1.0, 1.0]
            balance += [total * k, total * epsilon]
        if self.spray:
            feed = b.feed.sum().item()
            moisture, heat = b.fresh.abs().tolist()
            launch = (1 + moisture) * speed
            sizes = [max(moisture, 0.01), max(heat, 1e3), launch, launch * radius, launch]
            unknown += [feed * b.reference.item() / total, *sizes]
            balance += [feed, *(feed * size for size in sizes)]
        return torch.tensor(unknown, dtype=FP), torch.tensor(balance, dtype=FP)

    def start(self, dryer: Dryer | None = None) -> torch.Tensor:
        """Make a first guess: the transient model's impulsive start, or the state of a run.

        Parameters
        ----------
        dryer : Dryer, optional
            Transient run to take the state from.

        Returns
        -------
        torch.Tensor
            State of all unknowns.
        """
        m = self.m
        b = self.boundary(self.inputs)
        x = torch.zeros((*m.volume.shape, len(self.names)), dtype=FP)
        if dryer is None:
            # Potential flow of the case as read, with each column full of its inlet gas.
            x[..., :2] = Flow(m, self.c).u[..., :2]
            x[..., 2] = b.bc[:, 2]
            x[..., 4:6] = b.gas
            if self.turbulent:
                x[..., 6:8] = b.turbulence.log()
            if self.spray:
                self._empty(x, b)
            return x
        f = dryer.flow
        x[..., :3] = f.u
        x[..., 3] = f.pressure
        mass = dryer.gas[..., :2].sum(-1, keepdim=True)
        x[..., 4:6] = dryer.gas[..., 1:] / mass
        if self.turbulent:
            assert f.turb is not None  # the run is of the same case
            x[..., 6] = f.turb.k.log()
            x[..., 7] = f.turb.epsilon.log()
        if self.spray:
            self._empty(x, b)
            solid, liquid, _, heat = dryer.p[..., :4].unbind(-1)
            loaded = solid > TRACE * m.volume
            per = (
                torch.stack((liquid, heat, *dryer.p[..., 4:].unbind(-1)), -1) / solid[..., None]
            )
            n = self.first
            x[..., n] = torch.where(loaded, solid / m.volume, x[..., n])
            x[..., n + 1 :] = torch.where(loaded[..., None], per, x[..., n + 1 :])
        return x

    def _empty(self, x: torch.Tensor, b: SimpleNamespace) -> None:
        """Fill the spray unknowns with the trace of fresh feed moving with the gas.

        Parameters
        ----------
        x : torch.Tensor
            State, changed in place.
        b : types.SimpleNamespace
            Boundary values.
        """
        n = self.first
        x[..., n] = TRACE
        x[..., n + 1 : n + 3] = b.fresh
        carrier = torch.stack((x[..., 0], x[..., 2], x[..., 1]), -1)
        x[..., n + 3 :] = (1 + b.fresh[0]) * carrier

    # Balances

    def evaluate(
        self, x: torch.Tensor, v: dict[str, torch.Tensor] | None = None
    ) -> SimpleNamespace:
        """Residuals of all balances (kg/s, N, W and so on per cell), and what built them.

        Parameters
        ----------
        x : torch.Tensor
            State of shape [axial, radial, variable].
        v : dict of str to torch.Tensor, optional
            Input values. Defaults to inputs.

        Returns
        -------
        types.SimpleNamespace
            The residual and the intermediate fields, as attributes.
        """
        b = self.boundary(self.inputs if v is None else v)
        m, g, flow = self.m, self.g, self.flow
        volume = m.volume
        uz, ur, angular, p, vapour, enthalpy = x[..., :6].unbind(-1)
        capacity = CA * (1 - vapour) + CV * vapour
        gas_temp = enthalpy / capacity
        humidity = vapour / (1 - vapour)
        rho = density(gas_temp, humidity)
        mass = rho * volume
        flow.u, flow.rho, flow.mass, flow.mu = x[..., :3], rho, mass, viscosity(gas_temp)
        flow.inlet, flow.inlet_rho, flow.inlet_mu = b.inlet, b.inlet_rho, b.inlet_mu
        flow.bc, flow.reference = b.bc, b.reference
        if self.turbulent:
            turb = flow.turb = self.turb
            k = turb.k = x[..., 6].exp()
            turb.inlet_nut = b.nut
            # Wall-function dissipation in the outer cells. The transient model
            # switches between the viscous and the logarithmic value at y+ = 11.5,
            # a fourfold jump that leaves no steady root near it. Blend instead.
            nu = flow.mu[:, -1] / rho[:, -1]
            turb.u_tau = C_MU**0.25 * k[:, -1].sqrt()
            turb.y_plus = turb.u_tau * turb.y / nu
            turb.log_layer = turb.y_plus > 11.5
            log_share = 1 / (1 + (11.5 / turb.y_plus) ** 4)
            near = log_share * turb.u_tau**3 / (KAPPA * turb.y)
            near = near + (1 - log_share) * 2 * nu * k[:, -1] / turb.y.square()
            epsilon = torch.cat((x[:, :-1, 7].exp(), near.clamp_min(FLOOR)[:, None]), 1)
            turb.epsilon = epsilon
            turb.nut = C_MU * k.square() / epsilon
        flow._update_diffusion()

        # Face mass fluxes: interpolated momentum, plus the difference between
        # the face pressure gradient and the interpolated cell gradients. That
        # difference ties each pressure to its neighbours on a collocated grid.
        gz, gr = Projection.gradient_flux(flow, p)  # type: ignore[arg-type]  # needs only .g
        axial = gz / m.caps
        axial = torch.cat((axial[1:2], axial[1:]))
        radial = p.diff(dim=1) / g.dr
        slope = torch.zeros_like(p)
        slope[:, 1:] += 0.5 * radial
        slope[:, :-1] += 0.5 * radial
        slope[:, -1] += 0.5 * radial[:, -1]
        grad = torch.stack((avg(axial), slope), -1)
        z, r = g.flux(rho * uz, rho * ur)
        hz, hr = g.flux(grad[..., 0], grad[..., 1])
        z = torch.cat((b.inlet[None], (z - b.smoothing * (gz - hz))[1:]))
        r = r - b.smoothing * (gr - hr)
        flow.z, flow.radial = z, r

        e = SimpleNamespace(b=b, z=z, r=r, rho=rho, gas_temp=gas_temp, humidity=humidity)
        e.grad = grad
        residual = torch.zeros_like(x)
        reaction: float | torch.Tensor = 0.0
        evaporated = heat = carried_heat = torch.zeros_like(p)
        if self.spray:
            evaporated, heat, carried_heat, reaction = self._spray(x, e, residual)
        e.evaporated = evaporated

        # Gas momentum. The transient model's explicit sources hold the inlet
        # momentum, buoyancy, swirl and the cross terms of the stress.
        momentum = carried(x[..., :3], z, r, flow.dz, flow.dr) - flow._sources() - reaction
        momentum[..., :2] += volume[..., None] * grad
        if self.turbulent:
            # The transient model treats these two curvature terms implicitly.
            momentum[..., 1] += volume * flow.nu * ur / g.r.square()
            torque = flow.side_nu * g.side[:, 1:-1]
            torque = torque * (angular[:, :-1] / g.r[:, :-1] + angular[:, 1:] / g.r[:, 1:])
            momentum[:, :-1, 2] += torque
            momentum[:, 1:, 2] -= torque
        # Each gas balance leaves out the part that only reflects a mass imbalance,
        # as the transient model does. Uniform fields then stay uniform on the way.
        excess = divergence(z, r) - evaporated
        residual[..., :3] = momentum - excess[..., None] * x[..., :3]
        residual[..., 3] = excess

        backflow = z[-1].clamp_max(0)[:, None]
        mixing = g.diffusion(rho * turb.nut / 0.85) if self.turbulent else ()
        scalars = carried(x[..., 4:6], z, r, *mixing) - excess[..., None] * x[..., 4:6]
        scalars[0] -= b.inlet[:, None] * b.gas
        scalars[-1] += backflow * b.reservoir
        scalars[..., 0] -= evaporated
        scalars[..., 1] -= carried_heat - heat
        e.wall = b.ua * (b.ambient - gas_temp[:, -1])
        scalars[:, -1, 1] -= e.wall
        residual[..., 4:6] = scalars

        if self.turbulent:
            production = turb.nut * strain_squared(flow)
            # Match production to the wall shear in the logarithmic layer.
            ut = angular[:, -1] / g.r[:, -1]
            speed = (uz[:, -1].square() + ur[:, -1].square() + ut.square() + 1e-30).sqrt()
            stress = turb.wall_viscosity(flow.mu[:, -1] / rho[:, -1]) * speed / turb.y
            near = log_share * stress * turb.u_tau / (KAPPA * turb.y)
            near = near + (1 - log_share) * production[:, -1]
            production = torch.cat((production[:, :-1], near[:, None]), 1)
            production = torch.minimum(production, 10 * epsilon)
            rate = epsilon / k
            both = torch.stack((k, epsilon), -1)
            parts = []
            for n, (source, sink, sigma) in enumerate(
                ((production, rate, 1.0), (C1 * rate * production, C2 * rate, 1.3))
            ):
                spread = g.diffusion(flow.mu + rho * turb.nut / sigma)
                parts.append(
                    carried(both[..., n], z, r, *spread) + mass * (sink * both[..., n] - source)
                )
            net = torch.stack(parts, -1) - excess[..., None] * both
            net[0] -= b.inlet[:, None] * b.turbulence
            net[-1] += backflow * b.turbulence_reservoir
            residual[..., 6:8] = net
            # The outer cells hold the wall-function dissipation instead.
            residual[:, -1, 7] = (x[:, -1, 7].exp() - epsilon[:, -1]) * b.scales[1][7]
            e.k, e.epsilon, e.nut = k, epsilon, turb.nut

        # Pseudo-time weights: how fast each unknown is flushed from its cell.
        with torch.no_grad():
            flush = (
                outgoing(z, r) + flow.dz[1:] + flow.dz[:-1] + flow.dr[:, 1:] + flow.dr[:, :-1]
            )
            e.flush = flush[..., None].repeat(1, 1, len(self.names))
            e.flush[..., 3] = 0
            if self.turbulent:
                # Also resolve the turnover of the turbulence itself.
                e.flush[..., 6:8] += (10 * mass * rate)[..., None]
                e.flush[..., 6:8] *= both
            if self.spray:
                e.flush[..., self.first :] = e.spray_flush
        e.residual, e.x = residual, x
        return e

    def _spray(
        self, x: torch.Tensor, e: SimpleNamespace, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Spray balances, written into residual. Returns the exchange with the gas.

        Parameters
        ----------
        x : torch.Tensor
            State.
        e : types.SimpleNamespace
            Gas side of the evaluation. Spray fields are added to it.
        residual : torch.Tensor
            Residual of all balances, changed in place.

        Returns
        -------
        evaporated : torch.Tensor
            Evaporation of each cell, kg/s.
        heat : torch.Tensor
            Heat to the drops of each cell, W.
        carried_heat : torch.Tensor
            Enthalpy carried by the vapour, W.
        reaction : torch.Tensor
            Force on the gas, N.
        """
        b, m, g, c, flow = e.b, self.m, self.g, self.c, self.flow
        volume = m.volume
        uz, ur, angular = x[..., :3].unbind(-1)
        rho, gas_temp, humidity = e.rho, e.gas_temp, e.humidity
        n = self.first
        solids, specific = x[..., n], x[..., n + 1 :]
        moisture = specific[..., 0].clamp_min(0)
        wet_mass = 1 + moisture
        # Velocity of the drops: axial, angular and radial.
        carrier = torch.stack((uz, angular, ur), -1)
        velocity = specific[..., 2:] / wet_mass[..., None]
        vz, spin, vr = velocity.unbind(-1)
        drop_temp = (specific[..., 1] / (CS + CL * moisture)).clamp(COLDEST, 500.0)
        grain = b.grain.expand_as(moisture)
        d = diameter(grain, moisture * grain, torch.ones_like(grain), b.shell)
        sz, sr, st = vz - uz, vr - ur, (spin - angular) / g.r
        slip = (sz * sz + sr * sr + st * st + 1e-12).sqrt()
        # Everything below is for one drop until it is scaled to the cell.
        rate, warming = drying(
            d, slip, rho, gas_temp, humidity, drop_temp, moisture, b.critical, b.sorption
        )
        # Drag, with the vapour leaving at the velocity of the drops.
        friction = 3 * pi * flow.mu * d * drag_factor(rho * slip * d / flow.mu)
        push = friction[..., None] * (carrier - velocity) - rate[..., None] * velocity
        # Rates of change of the unknowns per kg of solids.
        source = (
            torch.cat(
                (
                    -rate[..., None],
                    (warming - rate * (LATENT + CV * drop_temp))[..., None],
                    push,
                ),
                -1,
            )
            / b.grain
        )
        source[..., 2] += wet_mass * GRAVITY
        source[..., 4] += wet_mass * spin.square() / g.r**3

        # Drops move with the gas volume flux plus their interpolated slip.
        # The top and the walls are closed to them, and none return at the outlet.
        z, r = g.flux(sz, sr)
        gas_z, gas_r = flow.volume_flux()
        z = torch.cat((z[:1], z[1:-1] + gas_z[1:-1], (z[-1:] + gas_z[-1:]).clamp_min(0)))
        r = r + gas_r
        spread: tuple[torch.Tensor, ...] = ()
        if self.turbulent and c.drop_diffusion:
            assert flow.turb is not None  # set by evaluate()
            response = b.grain * wet_mass / (3 * pi * d * flow.mu)
            spread = g.diffusion(flow.turb.drop_diffusivity(response, c.particle_schmidt))
        balance = carried(solids, z, r, *spread)
        balance[m.nozzle_row] -= b.feed
        balance[0] -= b.seed
        # The drop properties mix in proportion to the solids each stream brings.
        # This is the conservative balance of solids times property, less the
        # property times the solids balance, so it holds where there are no solids.
        weight = solids.clamp_min(FAINT)
        if self.lagged:
            # Far from the solution a change in loading of many decades would
            # swing the properties wildly. Leave it out of the derivative.
            weight = weight.detach()
        mixing = carried(weight[..., None] * specific, z, r, *spread)
        mixing -= carried(weight, z, r, *spread)[..., None] * specific
        fresh = torch.cat((b.fresh.expand(len(b.feed), 2), b.launch), 1)
        mixing[m.nozzle_row] += b.feed[:, None] * (specific[m.nozzle_row] - fresh)
        fresh = torch.cat((b.fresh.expand(len(b.feed), 2), b.seeded), 1)
        mixing[0] += b.seed[:, None] * (specific[0] - fresh)
        held = weight * volume
        mixing -= held[..., None] * source
        residual[..., n] = balance
        residual[..., n + 1 :] = mixing

        drops = held / b.grain
        evaporated = drops * rate
        heat = drops * warming
        carried_heat = CV * evaporated * drop_temp
        e.spray_z, e.solids, e.specific, e.moisture = z, solids, specific, moisture
        e.drop_temp, e.diameter, e.velocity = drop_temp, d, velocity
        with torch.no_grad():
            # Drops may stall where settling opposes the gas. Keep the gas turnover.
            flush = outgoing(z, r) + outgoing(gas_z, gas_r)
            if spread:
                dz, dr = spread
                flush += dz[1:] + dz[:-1] + dr[:, 1:] + dr[:, :-1]
            e.spray_flush = torch.cat(
                (flush[..., None], (flush * weight)[..., None].expand(-1, -1, 5)), -1
            )
        # On the gas: the opposite force, in the order (u_z, u_r, r u_theta).
        return evaporated, heat, carried_heat, -drops[..., None] * push[..., [0, 2, 1]]

    def residual(
        self, x: torch.Tensor, v: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Residuals of all balances.

        Parameters
        ----------
        x : torch.Tensor
            State.
        v : dict of str to torch.Tensor, optional
            Input values. Defaults to inputs.

        Returns
        -------
        torch.Tensor
            Residual in the shape of x.
        """
        return self.evaluate(x, v).residual

    # Newton's method

    def _probes(self, shape: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Balances far enough apart to share one backward pass, and where each one reads.

        Parameters
        ----------
        shape : sequence of int
            Shape of the state.

        Returns
        -------
        cells : torch.Tensor
            Flat index of the probed cell within reach of each cell, or -1.
        masks : torch.Tensor
            One mask of probed cells per pass.
        """
        nz, nr, _ = shape
        width = 2 * REACH + 1
        i, j = torch.arange(nz)[:, None], torch.arange(nr)[None, :]
        cells, masks = [], []
        for a in range(width):
            for b in range(width):
                # The probed cell within reach of each cell, if there is one.
                row = i + (a - i + REACH) % width - REACH
                column = j + (b - j + REACH) % width - REACH
                valid = (row >= 0) & (row < nz) & (column >= 0) & (column < nr)
                cells.append(torch.where(valid, row * nr + column, -1))
                masks.append((i % width == a) & (j % width == b))
        return torch.stack(cells), torch.stack(masks).to(FP)

    def jacobian(self, x: torch.Tensor, v: dict[str, torch.Tensor] | None = None) -> csc_matrix:
        """Sparse derivative of all balances with respect to all unknowns.

        Parameters
        ----------
        x : torch.Tensor
            State.
        v : dict of str to torch.Tensor, optional
            Input values. Defaults to inputs.

        Returns
        -------
        scipy.sparse.csc_matrix
            Jacobian over the flattened state.

        Raises
        ------
        ArithmeticError
            If a derivative is not finite.
        """
        x = x.detach().requires_grad_()
        residual = self.residual(x, v)
        n = x.shape[-1]
        cells, masks = self._probes(x.shape)
        unknown = torch.arange(x.numel()).view(x.shape)
        rows, columns, values = [], [], []
        for equation in range(n):
            probes = torch.zeros((len(masks), *x.shape), dtype=FP)
            probes[..., equation] = masks
            (grads,) = torch.autograd.grad(
                residual, x, probes, retain_graph=True, is_grads_batched=True
            )
            keep = (grads != 0) & (cells[..., None] >= 0)
            which = keep.nonzero(as_tuple=True)
            rows.append(cells[which[:3]] * n + equation)
            columns.append(unknown[which[1:]])
            values.append(grads[which])
        size = x.numel()
        if not all(torch.isfinite(a).all() for a in values):
            raise ArithmeticError("Non-finite derivative of the steady balances.")
        return coo_matrix(
            (torch.cat(values).numpy(), (torch.cat(rows).numpy(), torch.cat(columns).numpy())),
            shape=(size, size),
        ).tocsc()

    def _norm(self, e: SimpleNamespace) -> float:
        """Largest scaled residual.

        Parameters
        ----------
        e : types.SimpleNamespace
            Evaluation of a state.

        Returns
        -------
        float
            Largest absolute residual over its balance scale.
        """
        return (e.residual.detach() / e.b.scales[1]).abs().max().item()

    def _relax(
        self, x: torch.Tensor, step: torch.Tensor, unknown: torch.Tensor
    ) -> torch.Tensor:
        """Under-relax: cap the change of each unknown in each cell for one iteration.

        Drop properties and turbulence respond stiffly and with kinks, so a
        full Newton step can overshoot far outside their physical range.
        Amounts that cannot be negative stop at zero.

        Parameters
        ----------
        x : torch.Tensor
            State.
        step : torch.Tensor
            Proposed change of the state.
        unknown : torch.Tensor
            Size of each unknown.

        Returns
        -------
        torch.Tensor
            Limited change.
        """
        cap = torch.full_like(unknown, float("inf"))
        cap[4:6] = 0.25 * unknown[4:6]
        if self.turbulent:
            cap[6:8] = 2.0
        if self.spray:
            n = self.first
            cap[n + 1 : n + 3] = 0.25 * unknown[n + 1 : n + 3]
            cap[n + 3 :] = unknown[n + 3 :]
        step = torch.maximum(torch.minimum(step, cap), -cap)
        positive = [4]
        if self.spray:
            positive += [self.first, self.first + 1]
        step[..., positive] = torch.maximum(step[..., positive], -x[..., positive])
        return step

    def iterate(
        self,
        start: torch.Tensor | Dryer | None = None,
        tolerance: float = 1e-9,
        limit: int = 400,
        cfl: float = 1.0,
        exact: float = 1e-3,
        log: Callable[[str], None] | None = None,
        patience: int | None = None,
    ) -> Iterator[Self]:
        """Pseudo-transient Newton iteration from start to the steady state.

        Each iteration is one implicit step of all balances together, with a
        local time step of cfl cell flushing times. A step is kept if it
        solves that implicit step better than standing still, and cfl then
        grows. Large cfl gives plain Newton steps. start is a state, a
        transient Dryer to continue from, or None for the impulsive start.
        log receives one line per iteration. Yields after each iteration,
        with the state so far in x, iterations, residual_norm and cfl.

        Parameters
        ----------
        start : torch.Tensor or Dryer, optional
            Starting state, or a transient run to take it from.
        tolerance : float, optional
            Scaled residual at which the iteration stops.
        limit : int, optional
            Largest number of iterations.
        cfl : float, optional
            Initial pseudo-time step in cell flushing times.
        exact : float, optional
            Residual below which the Jacobian uses the full derivative.
        log : callable, optional
            Receives one line of text per iteration.
        patience : int, optional
            Iterations allowed without halving the best residual.

        Yields
        ------
        Steady
            This solver.

        Raises
        ------
        ArithmeticError
            If no steady state is found.
        """
        x = start if torch.is_tensor(start) else self.start(start)
        x = x.clone()
        state = self.evaluate(x)
        norm = self._norm(state)
        if not norm < float("inf"):
            raise ArithmeticError("The starting state has non-finite balances.")
        unknown, balance = state.b.scales
        repeat = x.numel() // len(balance)
        rows = diags(np.tile(1 / balance.numpy(), repeat))
        columns = diags(np.tile(unknown.numpy(), repeat))
        self._factor = None
        history = []
        for iteration in range(limit + 1):
            self.x, self.iterations, self.residual_norm, self.cfl = x, iteration, norm, cfl
            yield self
            if log is not None:
                log(f"{iteration:4d}  residual {norm:.3e}  cfl {cfl:.3g}")
            if norm < tolerance:
                break
            history.append(norm)
            # Give up early if the last iterations did not halve the best residual.
            stuck = (
                patience
                and len(history) > patience
                and min(history[-patience:]) > 0.5 * min(history[:-patience])
            )
            if stuck:
                raise ArithmeticError(f"The steady iteration stopped improving at {norm:.1e}.")
            if iteration == limit:
                raise ArithmeticError(
                    f"No steady state after {limit} iterations (residual {norm:.2e}). "
                    "The flow may be unsteady. Try k-epsilon or a transient start."
                )
            # Start with the loading held in the mixing of drop properties,
            # and finish with the full derivative for quadratic convergence.
            self.lagged = self.spray and norm > exact
            jacobian = self.jacobian(x)
            self.lagged = False
            old = state.residual.detach() / balance
            size = old.square().mean().sqrt().item()
            while True:
                if cfl < 1e-8:
                    raise ArithmeticError(
                        f"The steady iteration stalled at residual {norm:.1e}. The flow may be "
                        "unsteady. Try a coarser mesh or the transient solver."
                    )
                plain = cfl > 1e9
                inertia: Any = 0.0 if plain else state.flush / cfl
                quality = float("nan")
                try:
                    matrix = jacobian
                    if not plain:
                        matrix = matrix + diags(inertia.flatten().numpy())
                    step = splu((rows @ matrix @ columns).tocsc()).solve(-old.flatten().numpy())
                    step = torch.from_numpy(step).view(x.shape) * unknown
                    step = self._relax(x, step, unknown)
                    trial = self.evaluate(x + step)
                    new = self._norm(trial)
                    # Residual of the implicit pseudo-time step that was attempted.
                    left = (trial.residual.detach() + inertia * step) / balance
                    quality = left.square().mean().sqrt().item() / size
                except (ArithmeticError, RuntimeError) as exc:
                    if log is not None:
                        log(f"      cfl {cfl:.3g} failed: {exc}")
                if quality < 0.9 or (plain and new < tolerance):
                    break
                if log is not None and isfinite(quality):
                    worst = left.abs().flatten(0, 1).max(0).values.argmax().item()
                    where = divmod(left[..., worst].abs().argmax().item(), x.shape[1])
                    log(
                        f"      cfl {cfl:.3g} rejected: {quality:.3g}, "
                        f"{self.names[worst]} at {where}"
                    )
                cfl = min(cfl, 1e9) / 3
            x, state, norm = x + step, trial, new
            cfl *= 3.0 if quality < 0.1 else 1.5 if quality < 0.5 else 1.0

    def solve(self, **options: Any) -> Self:
        """Run iterate() to the end. Raises ArithmeticError if no steady state is found.

        Parameters
        ----------
        **options : Any
            Arguments of iterate().

        Returns
        -------
        Steady
            This solver.
        """
        for _ in self.iterate(**options):
            pass
        return self

    # Results

    def outputs(
        self, x: torch.Tensor | None = None, v: dict[str, torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor]:
        """Scalar results as tensors that depend on the state and the inputs.

        Parameters
        ----------
        x : torch.Tensor, optional
            State. Defaults to the solved one.
        v : dict of str to torch.Tensor, optional
            Input values. Defaults to inputs.

        Returns
        -------
        dict of str to torch.Tensor
            Results by name.
        """
        x = self.x if x is None else x
        e = self.evaluate(x, v)
        b, m, g = e.b, self.m, self.g
        gas_out = e.z[-1].clamp_min(0)
        vapour = (gas_out * x[-1, :, 4]).sum()
        air = gas_out.sum() - vapour
        heat = (gas_out * x[-1, :, 5]).sum()
        inlet_p = x[0, :, 3] - 0.5 * g.dz[0] * e.grad[0, :, 0]
        out = {
            "pressure": (inlet_p * m.caps[0]).sum() / m.caps[0].sum(),
            "gas_in": b.inlet.sum(),
            "gas_out": e.z[-1].sum(),
            "gas_backflow": -e.z[-1].clamp_max(0).sum(),
            "temperature": heat / (CA * air + CV * vapour),
            "humidity": vapour / air,
            "wall_heat": e.wall.sum(),
            "evaporation": e.evaporated.sum(),
            "reverse_volume": m.volume[x[..., 0] < 0].sum() / m.volume.sum(),
        }
        # Net discharge of dry air, water, solids, drops and energy.
        net = e.z[-1].sum() - (e.z[-1].clamp_max(0).sum() * b.reservoir[0] + vapour)
        water = vapour + e.z[-1].clamp_max(0).sum() * b.reservoir[0]
        energy = heat + e.z[-1].clamp_max(0).sum() * b.reservoir[1] + LATENT * water
        inflow_water = (b.inlet * b.gas[:, 0]).sum()
        inflow = [
            b.rate.sum(),
            inflow_water,
            0.0,
            0.0,
            (b.inlet * b.gas[:, 1]).sum() + LATENT * inflow_water + e.wall.sum(),
        ]
        outflow = [net, water, 0.0, 0.0, energy]
        if self.spray:
            solids = (e.spray_z[-1] * e.solids[-1]).sum()
            water, drop_heat = (
                (e.spray_z[-1] * e.solids[-1])[:, None] * e.specific[-1, :, :2]
            ).sum(0)
            feed = b.feed.sum() + b.seed.sum()
            out["feed"] = feed * (1 + b.fresh[0])
            out["powder_out"] = solids + water
            out["recovery"] = solids / feed
            out["moisture"] = water / solids
            out["powder_temperature"] = drop_heat / (CS * solids + CL * water)
            fed = feed, feed * b.fresh[0], feed * b.fresh[1]
            for k, a, b_ in ((2, fed[0], solids), (1, fed[1], water), (4, fed[2], drop_heat)):
                inflow[k] = inflow[k] + a
                outflow[k] = outflow[k] + b_
            # Every drop holds the same solids, so the count follows the solids.
            inflow[3], outflow[3] = fed[0] / b.grain, solids / b.grain
        out.update(self._economics(e))
        out["balance"] = torch.stack(
            [
                (a - b) / (abs(a) + 1e-300) if torch.is_tensor(a) else torch.zeros((), dtype=FP)
                for a, b in zip(inflow, outflow, strict=True)
            ]
        )
        return out

    def _economics(self, e: SimpleNamespace) -> dict[str, torch.Tensor]:
        """Energy, losses and cost of the streams of the steady state.

        Parameters
        ----------
        e : types.SimpleNamespace
            Evaluation of a state.

        Returns
        -------
        dict of str to torch.Tensor
            Figures of economics.economics.
        """
        b, x = e.b, e.x
        out, back = e.z[-1].clamp_min(0), e.z[-1].clamp_max(0).sum()
        vapour = (out * x[-1, :, 4]).sum() + back * b.reservoir[0]
        heat = (out * x[-1, :, 5]).sum() + back * b.reservoir[1]
        inlet = (b.rate, b.inlet * b.gas[:, 0], b.inlet * b.gas[:, 1])
        zero = torch.zeros_like(b.rate)
        feed, powder = (zero, zero, zero), (zero.sum(),) * 3
        if self.spray:
            fed = b.feed + b.seed
            feed = (fed, fed * b.fresh[0], fed * b.fresh[1])
            leaving = e.spray_z[-1] * e.solids[-1]
            powder = (
                leaving.sum(),
                (leaving * e.specific[-1, :, 0]).sum(),
                (leaving * e.specific[-1, :, 1]).sum(),
            )
        air = e.z[-1].sum() - vapour
        return economics(
            self.c.economics, inlet, feed, (air, vapour, heat), powder, e.wall.sum()
        )

    def report(self) -> dict[str, Any]:
        """Give the same headline numbers as Dryer.report(), for the steady state.

        Returns
        -------
        dict
            Scalars, iteration count, residual and balance errors.
        """
        out = self.outputs()
        errors = out.pop("balance").abs().tolist()
        report: dict[str, Any] = {k: v.item() for k, v in out.items()}
        report.update(
            iterations=self.iterations,
            residual=self.residual_norm,
            errors=dict(zip(BALANCES, errors, strict=True)),
        )
        return report

    def fields(self) -> dict[str, torch.Tensor]:
        """Cell fields under the names used by Dryer.fields().

        Returns
        -------
        dict of str to torch.Tensor
            Fields by name.
        """
        with torch.no_grad():
            return self._fields(self.x, self.evaluate(self.x))

    def _fields(self, x: torch.Tensor, e: SimpleNamespace) -> dict[str, torch.Tensor]:
        """Cell fields of an evaluated state.

        Parameters
        ----------
        x : torch.Tensor
            State.
        e : types.SimpleNamespace
            Evaluation of that state.

        Returns
        -------
        dict of str to torch.Tensor
            Fields by name.
        """
        fields = {
            "temperature": e.gas_temp,
            "density": e.rho,
            "viscosity": self.flow.mu,
            "humidity": e.humidity,
            "pressure": x[..., 3],
            "gas_z": x[..., 0],
            "gas_r": x[..., 1],
            "gas_theta": x[..., 2] / self.g.r,
        }
        if self.spray:
            vz, spin, vr = e.velocity.unbind(-1)
            fields.update(
                concentration=e.solids * (1 + e.moisture),
                particle_temp=e.drop_temp,
                diameter=e.diameter * 1e6,
                moisture=e.moisture,
                particle_z=vz,
                particle_r=vr,
                particle_theta=spin / self.g.r,
            )
        if self.turbulent:
            fields.update(k=e.k, epsilon=e.epsilon, eddy_viscosity=e.nut)
        return fields

    def _factorize(self) -> tuple[np.ndarray, np.ndarray]:
        """Factors of the scaled Jacobian at the solution. Returns its row and column scales.

        Returns
        -------
        rows : numpy.ndarray
            Row scales.
        columns : numpy.ndarray
            Column scales.
        """
        if self._factor is None:
            unknown, balance = (a.numpy() for a in self.boundary(self.inputs).scales)
            repeat = self.x.numel() // len(balance)
            self._scaling = np.tile(1 / balance, repeat), np.tile(unknown, repeat)
            rows, columns = (diags(a) for a in self._scaling)
            self._factor = splu((rows @ self.jacobian(self.x) @ columns).tocsc())
        return self._scaling

    def tangents(
        self, names: Iterable[str] | None = None
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Differentiate every cell field by each input, as {input: {field: cells}}.

        The adjoint gives one output for all inputs. This is the other direction:
        one forward solve per input gives the change of the whole chamber.

        Parameters
        ----------
        names : iterable of str, optional
            Inputs to differentiate. Defaults to all.

        Returns
        -------
        dict
            Field derivatives by input name.
        """
        rows, columns = self._factorize()
        found = {}
        for name in self.inputs if names is None else names:
            v = dict(self.inputs)
            with forward_ad.dual_level():
                v[name] = forward_ad.make_dual(v[name].detach(), torch.ones_like(v[name]))
                pushed = forward_ad.unpack_dual(self.residual(self.x, v)).tangent
                pushed = torch.zeros_like(self.x) if pushed is None else pushed
                step = self._factor.solve(-pushed.flatten().numpy() * rows) * columns
                x = forward_ad.make_dual(self.x, torch.from_numpy(step).view(self.x.shape))
                fields = self._fields(x, self.evaluate(x, v))
                found[name] = {
                    key: torch.zeros_like(primal) if tangent is None else tangent.clone()
                    for key, (primal, tangent) in (
                        (key, forward_ad.unpack_dual(value)) for key, value in fields.items()
                    )
                }
        return found

    def _adjoint(
        self,
        output: str | Callable[[dict[str, torch.Tensor]], torch.Tensor],
        names: list[str],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Weights of the balances in one output, and its derivatives with respect to names.

        Parameters
        ----------
        output : str or callable
            Name of an entry of outputs(), or a function of that dictionary.
        names : list of str
            Inputs to differentiate.

        Returns
        -------
        adjoint : torch.Tensor
            Weight of each balance.
        gradient : dict of str to float
            Derivative for each name.
        """
        v = dict(self.inputs)
        for name in names:
            v[name] = v[name].detach().clone().requires_grad_()
        leaves = [v[name] for name in names]
        x = self.x.detach().clone().requires_grad_()
        out = self.outputs(x, v)
        target = out[output] if isinstance(output, str) else output(out)
        if not target.requires_grad:  # for example the evaporation without a spray
            return torch.zeros_like(x), dict.fromkeys(names, 0.0)
        direct = torch.autograd.grad(target, [x, *leaves], allow_unused=True)
        rows, columns = self._factorize()
        # Solve the transposed system for the weight of each balance.
        adjoint = self._factor.solve(direct[0].flatten().numpy() * columns, trans="T") * rows
        adjoint = torch.from_numpy(adjoint).view(x.shape)
        implicit = (
            torch.autograd.grad(self.residual(self.x, v), leaves, adjoint, allow_unused=True)
            if leaves
            else ()
        )
        zero = torch.zeros((), dtype=FP)
        gradient = {
            name: ((zero if a is None else a) - (zero if b is None else b)).item()
            for name, a, b in zip(names, direct[1:], implicit, strict=True)
        }
        return adjoint, gradient

    def gradient(
        self,
        output: str | Callable[[dict[str, torch.Tensor]], torch.Tensor],
        wrt: Iterable[str] | None = None,
    ) -> dict[str, float]:
        """Differentiate one output with respect to the inputs, by the adjoint method.

        output names an entry of outputs(), or is a function of that
        dictionary returning a scalar tensor. Returns a dictionary over wrt,
        which defaults to all inputs. The cost is one Jacobian and one
        transposed solve, however many inputs there are.

        Parameters
        ----------
        output : str or callable
            Output to differentiate.
        wrt : iterable of str, optional
            Input names.

        Returns
        -------
        dict of str to float
            Derivative for each input.
        """
        return self._adjoint(output, list(self.inputs if wrt is None else wrt))[1]

    def influence(
        self, output: str | Callable[[dict[str, torch.Tensor]], torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Change of one output per unit source added to each balance of each cell.

        A dictionary over the names of the unknowns, each a cell field. For
        example influence("moisture")["enthalpy"] is the change in outlet
        water loading per watt of heat released into the gas of that cell.

        Parameters
        ----------
        output : str or callable
            Output to differentiate.

        Returns
        -------
        dict of str to torch.Tensor
            Cell field per unknown.
        """
        # A balance is outflow less sources, so a source enters with weight one.
        adjoint = self._adjoint(output, [])[0]
        return dict(zip(self.names, adjoint.unbind(-1), strict=True))

    # Records for the dashboard

    def outlet_moisture(self, e: SimpleNamespace) -> dict[str, Any]:
        """Share of the drops leaving through each outlet ring, binned by water loading.

        Parameters
        ----------
        e : types.SimpleNamespace
            Evaluation of a state.

        Returns
        -------
        dict
            Histogram in the layout of OutletMoisture.report().
        """
        record = OutletMoisture(self.c.atomizer.solids)
        if self.spray:
            solids = e.spray_z[-1] * e.solids[-1]
            powder = torch.stack((solids, solids * e.moisture[-1], solids / e.b.grain), -1)
            record.add(powder.detach())
        return record.report()

    def trajectories(self) -> list[list[dict[str, float]]]:
        """Flight histories of the transient model's three diagnostic drops in this gas.

        Returns
        -------
        list of list of dict
            Samples per ray. Empty without spray.
        """
        if not self.spray:
            return []
        with torch.no_grad():
            e = self.evaluate(self.x)
        dryer = Dryer(self.m, self.c)
        dryer.flow.u, dryer.flow.mu = self.x[..., :3].clone(), self.flow.mu
        mass = (e.rho * self.m.volume)[..., None]
        vapour = self.x[..., 4:5]
        dryer.gas = mass * torch.cat((1 - vapour, vapour, self.x[..., 5:6]), -1)
        dryer.steps = self.c.trajectory_step
        previous: list[dict[str, float] | None] = [None for _ in dryer.x]
        samples: list[list[dict[str, float]]] = [[] for _ in dryer.x]
        end = self.m.z[-1]
        for step in range(20000):
            if step:
                dryer._trace(self.c.dt, e.rho)
                dryer.steps += 1
            for k, point in dryer.drops.sample(
                dryer.trace_radius,
                dryer.azimuth,
                dryer.z,
                dryer.trace_velocity,
                previous,
                dryer.gas[dryer._trace_cells()],
            ):
                samples[k].append(point)
            if (dryer.z >= end).all():
                break
        # Keep the launch in full and thin the rest for display.
        return [
            ray[:24] + ray[24 : -1 : max(1, len(ray) // 400)] + ray[-1:]
            if len(ray) > 25
            else ray
            for ray in samples
        ]

    def frame(self, fields: bool = True) -> dict[str, Any]:
        """One record in the layout of Dryer.frames(), with the iteration as its time.

        Parameters
        ----------
        fields : bool, optional
            Include the cell fields.

        Returns
        -------
        dict
            The record.
        """
        with torch.no_grad():
            e = self.evaluate(self.x)
            out = self.outputs()
        errors = out.pop("balance").abs().tolist()
        record: dict[str, Any] = {k: v.item() for k, v in out.items()}
        record.setdefault("feed", 0.0)
        record.setdefault("powder_out", 0.0)
        for key in ("recovery", "moisture", "wall_energy", *PER_PRODUCT):
            record.setdefault(key, None)
        record.update(
            time=self.iterations,
            step=self.iterations,
            residual=self.residual_norm,
            continuity=(e.residual[..., 3].abs().max() / e.b.inlet.sum()).item(),
            peak_courant=0.0,
            peak_spray_courant=0.0,
            outlet_moisture=self.outlet_moisture(e),
            errors=dict(zip(BALANCES, errors, strict=True)),
        )
        if fields:
            record.update(
                fields={k: v.flatten().tolist() for k, v in self.fields().items()},
                tracks=[],
                path=[],
                trajectories=[],
            )
        return record

    def sensitivities(self, outputs: Iterable[str]) -> dict[str, Any]:
        """Gradients of several outputs, with the inputs they refer to.

        Parameters
        ----------
        outputs : iterable of str
            Names of outputs.

        Returns
        -------
        dict
            Input values, gradients by output and the method used.
        """
        return {
            "inputs": {name: value.item() for name, value in self.inputs.items()},
            "gradients": {name: self.gradient(name) for name in outputs},
            "method": "adjoint of the steady solver",
        }


# Outputs differentiated for the dashboard, and the sources whose influence it maps:
# unknown, name and size of the source in SI units (1 kW, 1 g/s, 1 N).
OUTPUTS = (
    "moisture",
    "powder_temperature",
    "temperature",
    "humidity",
    "evaporation",
    "pressure",
    *SENSITIVE,
)
SOURCES = (
    ("enthalpy", "heat", 1e3),
    ("vapour", "vapour", 1e-3),
    ("u_z", "push", 1.0),
)
# Largest mesh whose field sensitivities are sent to the dashboard: every input
# adds every field, about 20 numbers per cell.
TANGENT_CELLS = 12_000


# Meshes of this many cells or more are first solved on coarser ones.
DIRECT_CELLS = 1500
PATIENCE = 20  # iterations a warm start may go without halving its residual


def coarser(mesh: Mesh, case: Case) -> list[Mesh]:
    """Meshes of about a quarter and a half of the rings and rows, coarsest first.

    Parameters
    ----------
    mesh : Mesh
        The fine mesh.
    case : Case
        Its case.

    Returns
    -------
    list of Mesh
        Coarser meshes. Empty for small meshes.
    """
    if mesh.volume.numel() < DIRECT_CELLS:
        return []
    found: list[Mesh] = []
    size = mesh.volume.numel()
    for factor in (2, 4):
        grid = build_mesh(
            replace(case, nr=max(4, case.nr // factor), nz=max(12, case.nz // factor))
        )
        # A mesh that fits its boundaries may not shrink with the request.
        if grid.volume.numel() <= size / 2:
            found.insert(0, grid)
            size = grid.volume.numel()
    return found


def prolong(coarse: Steady, fine: Steady) -> torch.Tensor:
    """Carry the state of a solved case to another mesh of it, as a first guess.

    Parameters
    ----------
    coarse : Steady
        Solved state.
    fine : Steady
        Solver on the target mesh.

    Returns
    -------
    torch.Tensor
        State on the target mesh.
    """

    def middle(edges: torch.Tensor) -> torch.Tensor:
        return (edges[1:] + edges[:-1]) / 2

    def carry(a: torch.Tensor) -> torch.Tensor:
        for dim, (old, new) in enumerate(((coarse.m.z, fine.m.z), (coarse.m.x, fine.m.x))):
            old, new = middle(old), middle(new)
            i = torch.searchsorted(old, new).clamp(1, len(old) - 1)
            share = ((new - old[i - 1]) / (old[i] - old[i - 1])).clamp(0, 1)
            shape = [-1 if d == dim else 1 for d in range(a.ndim)]
            a = torch.lerp(
                a.index_select(dim, i - 1), a.index_select(dim, i), share.view(shape)
            )
        return a

    x = carry(coarse.x)
    if fine.spray:
        # The loading spans decades. Interpolate its logarithm.
        n = fine.first
        x[..., n] = carry(coarse.x[..., n].clamp_min(TRACE).log()).exp()
    if fine.turbulent:
        # The wall function sets the dissipation from the distance to the wall.
        with torch.no_grad():
            x[:, -1, 7] = fine.evaluate(x).epsilon[:, -1].log()
    return x


def records(mesh: Mesh, case: Case, limit: int = 150) -> Iterator[dict[str, Any]]:
    """Yield the iterations of a steady solve as dashboard frames, the last with gradients.

    Large meshes are solved on coarser ones first, each starting from the one
    before. A change of mesh sends a new header. If no mesh converges, the
    iteration restarts from a transient run of the case's duration. If only
    coarser ones do, the result is that of the finest of them, with a warning.
    The time of a frame is its iteration number.

    Parameters
    ----------
    mesh : Mesh
        Mesh to solve on.
    case : Case
        The case.
    limit : int, optional
        Largest number of iterations per mesh.

    Yields
    ------
    dict
        Headers, frames and notes of the solve.
    """
    shown, offset = mesh, 0
    # The finest solution so far and its last frame.
    solved: Steady | None = None
    held: dict[str, Any] | None = None

    def header(grid: Mesh) -> dict[str, Any]:
        nonlocal shown
        shown = grid
        return {
            "grid": grid.grid(),
            "case": case.json(),
            "steady": True,
            "tolerance": TOLERANCE,
        }

    def attempt(
        grid: Mesh, start: Steady | Dryer | None, patience: int | None
    ) -> Iterator[dict[str, Any]]:
        """Yield the frames of one solve on one mesh. The last one is kept back, in held.

        Parameters
        ----------
        grid : Mesh
            Mesh of this solve.
        start : Steady or Dryer or None
            Earlier solution or transient run to start from.
        patience : int or None
            Iterations allowed without halving the best residual.

        Yields
        ------
        dict
            A header when the mesh changes, then the frames.
        """
        nonlocal solved, held, offset
        steady = Steady(grid, case)
        first = prolong(start, steady) if isinstance(start, Steady) else start
        frame = None
        try:
            for _ in steady.iterate(
                start=first, tolerance=TOLERANCE, limit=limit, patience=patience
            ):
                if grid is not shown:
                    yield header(grid)
                if frame is not None:
                    yield frame
                frame = steady.frame()
                frame["time"] = frame["step"] = offset + steady.iterations
        finally:
            offset += steady.iterations
        solved, held = steady, frame

    for grid in (*coarser(mesh, case), mesh):
        if held is not None:
            yield held
            held = None
        previous = solved
        try:
            yield from attempt(grid, previous, PATIENCE if previous else None)
        except ArithmeticError:
            if previous is not None:
                held = previous.frame()
                held["time"] = held["step"] = offset
    if solved is None:
        dryer = Dryer(mesh, case)
        for i in range(case.steps):
            dryer.step(case.dt if i < case.steps - 1 else case.duration - dryer.time)
            if i % 20 == 0:
                yield {"note": f"Transient start · {dryer.time:.2f} / {case.duration:g} s"}
        yield from attempt(mesh, dryer, None)
    assert solved is not None  # attempt() sets both or raises
    assert held is not None
    steady = solved
    if steady.m is not mesh:
        rows, rings = steady.m.volume.shape
        held["warning"] = (
            f"No steady state on {mesh.volume.shape[1]} × {mesh.volume.shape[0]} cells. "
            f"Showing the one found on {rings} × {rows}."
        )
        if shown is not steady.m:
            yield header(steady.m)
    outputs = [name for name in OUTPUTS if held.get(name) is not None]
    held["trajectories"] = steady.trajectories()
    held["sensitivities"] = steady.sensitivities(outputs)
    for output in outputs:
        influence = steady.influence(output)
        for unknown, name, size in SOURCES:
            key = f"influence_{output}_{name}"
            held["fields"][key] = (size * influence[unknown]).flatten().tolist()
    if steady.m.volume.numel() <= TANGENT_CELLS:
        # Five digits are plenty to colour a cell and keep the record small.
        held["tangents"] = {
            name: {
                key: [float(f"{v:.5g}") for v in value.flatten().tolist()]
                for key, value in fields.items()
            }
            for name, fields in steady.tangents().items()
        }
    held["converged"] = True
    yield held


def main() -> None:
    """Solve a case file and print its report, and optionally one gradient."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", help="case JSON, as exported by the dashboard")
    parser.add_argument("--gradient", metavar="OUTPUT", help="also print d OUTPUT / d inputs")
    args = parser.parse_args()
    with Path(args.case).open() as file:
        case = Case.read(json.load(file))
    steady = Steady(build_mesh(case), case).solve(log=print)
    print(json.dumps(steady.report(), indent=2))
    if args.gradient:
        for name, value in steady.gradient(args.gradient).items():
            print(f"d {args.gradient} / d {name} = {value:.6g}")


if __name__ == "__main__":
    main()
