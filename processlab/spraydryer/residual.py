"""Gas and spray balances for the steady solver."""

from collections.abc import Sequence
from math import pi
from types import SimpleNamespace
from typing import Any

import torch

from .case import Case, GasInlet
from .flow import Flow, Geometry, Momentum, avg
from .mesh import FP, Mesh
from .model import Dryer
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
from .turbulence import C1, C2, C_MU, FLOOR, KAPPA, TurbulenceFields, strain_squared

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
# Solids per chamber volume, then water, heat and momentum per kg of solids.
SPRAY = ("solids", "moisture", "drop_heat", "drop_axial", "drop_angular", "drop_radial")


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


class Residual:
    """Evaluate the steady balances and construct the initial state.

    The last state dimension lists the unknowns in the order given by names.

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
        self.turbulent = case.turbulence == "k-epsilon"
        self.spray = case.atomizer.feed > 0
        self.names = ["u_z", "u_r", "angular", "pressure", "vapour", "enthalpy"]
        if self.turbulent:
            self.wall_distance = self.g.rdist[:, -1] / (1 + self.g.slope[:, -1].square()).sqrt()
            self.names += ["ln_k", "ln_epsilon"]
        self.first = len(self.names)  # of the spray densities
        if self.spray:
            self.names += SPRAY
        self.inputs = read_inputs(case)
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
        m, g = self.m, self.g
        volume = m.volume
        uz, ur, angular, p, vapour, enthalpy = x[..., :6].unbind(-1)
        capacity = CA * (1 - vapour) + CV * vapour
        gas_temp = enthalpy / capacity
        humidity = vapour / (1 - vapour)
        rho = density(gas_temp, humidity)
        mass = rho * volume
        mu = viscosity(gas_temp)
        if self.turbulent:
            k = x[..., 6].exp()
            y = self.wall_distance
            # Wall-function dissipation in the outer cells. The transient model
            # switches between the viscous and the logarithmic value at y+ = 11.5,
            # a fourfold jump that leaves no steady root near it. Blend instead.
            nu = mu[:, -1] / rho[:, -1]
            u_tau = C_MU**0.25 * k[:, -1].sqrt()
            y_plus = u_tau * y / nu
            log_share = 1 / (1 + (11.5 / y_plus) ** 4)
            near = log_share * u_tau**3 / (KAPPA * y)
            near = near + (1 - log_share) * 2 * nu * k[:, -1] / y.square()
            epsilon = torch.cat((x[:, :-1, 7].exp(), near.clamp_min(FLOOR)[:, None]), 1)
            turb = TurbulenceFields(
                k=k,
                epsilon=epsilon,
                nut=C_MU * k.square() / epsilon,
                inlet_nut=b.nut,
                y=y,
                u_tau=u_tau,
                y_plus=y_plus,
                log_layer=y_plus > 11.5,
            )

        # Face mass fluxes: interpolated momentum, plus the difference between
        # the face pressure gradient and the interpolated cell gradients. That
        # difference ties each pressure to its neighbours on a collocated grid.
        gz, gr = g.gradient_flux(p)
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
        flow = Momentum(
            g=g,
            u=x[..., :3],
            rho=rho,
            mass=mass,
            mu=mu,
            inlet=b.inlet,
            inlet_rho=b.inlet_rho,
            inlet_mu=b.inlet_mu,
            bc=b.bc,
            reference=b.reference,
            z=z,
            radial=r,
            turb=turb if self.turbulent else None,
        )

        e = SimpleNamespace(b=b, z=z, r=r, rho=rho, gas_temp=gas_temp, humidity=humidity)
        e.grad = grad
        e.flow = flow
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
            stress = turb.wall_viscosity(flow.mu[:, -1] / rho[:, -1]) * speed / y
            near = log_share * stress * u_tau / (KAPPA * y)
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
        b, m, g, c, flow = e.b, self.m, self.g, self.c, e.flow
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
