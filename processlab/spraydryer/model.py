"""Two-way momentum coupling with conservative transient phase inventories."""

from collections.abc import Callable, Iterator
from math import ceil, pi
from typing import Any

import torch

from .case import Atomizer, Case
from .economics import PER_PRODUCT, economics
from .flow import Flow
from .mesh import FP, Mesh
from .physics import (
    CA,
    CL,
    CS,
    CV,
    GRAVITY,
    LATENT,
    RHO_SOLID,
    RHO_WATER,
    WallExchange,
    density,
    diameter,
    drag,
    drag_factor,
    exchange,
    gas_temperature,
    ratio,
    tangent,
    temperatures,
    transfer,
    viscosity,
)
from .tracers import DropHistory
from .transport import divergence, outgoing, transport

BALANCES = ("air", "water", "solids", "number", "energy")


def totals(gas: torch.Tensor, particles: torch.Tensor) -> torch.Tensor:
    """Sum the cell inventories in the order of BALANCES.

    Parameters
    ----------
    gas : torch.Tensor
        Gas inventories or flows: dry air, vapour, sensible enthalpy.
    particles : torch.Tensor
        Spray inventories or flows: solids, water, count, sensible enthalpy first.

    Returns
    -------
    torch.Tensor
        Air, water, solids, drop number and energy.
    """
    dry, vapour, h = gas.reshape(-1, 3).sum(0)
    solid, liquid, n, hp = particles.reshape(-1, 7).sum(0)[:4]
    return torch.stack((dry, vapour + liquid, solid, n, h + hp + LATENT * vapour))


def launch_radial(nozzle: Atomizer, inner: float, x: torch.Tensor) -> torch.Tensor:
    """Launch in the meridional plane with a prescribed axial speed.

    Parameters
    ----------
    nozzle : Atomizer
        Nozzle with its speed and half-angles.
    inner : float
        Inner spray radius as a fraction of the chamber radius.
    x : torch.Tensor
        Radius fractions of the launch points.

    Returns
    -------
    torch.Tensor
        Radial launch velocity, m/s.
    """
    outer_slope = tangent(nozzle.angle)
    if nozzle.inner_angle is None:
        return nozzle.speed * outer_slope * x / nozzle.spray
    inner_slope = tangent(nozzle.inner_angle)
    fraction = (x - inner) / (nozzle.spray - inner)
    return nozzle.speed * (inner_slope + fraction * (outer_slope - inner_slope))


class OutletMoisture:
    """Count particles crossing each outlet ring at its dry-basis mean water loading.

    Parameters
    ----------
    solids : float
        Solids mass fraction of the feed.
    """

    def __init__(self, solids: float) -> None:
        # Bin zero holds completely dry particles. The others cover (0, feed].
        bins = 512
        self.width = (1 - solids) / solids / bins
        self.limits = torch.arange(bins, dtype=FP) * self.width
        self.current = torch.zeros(bins + 1, dtype=FP)
        self.cumulative = torch.zeros_like(self.current)
        self.total = torch.zeros(2, dtype=FP)

    def add(self, powder: torch.Tensor) -> None:
        """Add the powder leaving in one step.

        Parameters
        ----------
        powder : torch.Tensor
            Per outlet ring: solids, water and particle count first.
        """
        solid, water, count = powder[:, :3].unbind(-1)
        moisture = ratio(water, solid)
        bins = torch.searchsorted(self.limits, moisture)
        self.current = torch.bincount(bins, weights=count, minlength=len(self.cumulative))
        self.cumulative += self.current
        self.total += powder[:, :2].sum(0)

    def report(self) -> dict[str, Any]:
        """Histogram of the water loading of the particles that left.

        Returns
        -------
        dict
            Bin width, counts of the last step, cumulative counts and cumulative mean.
        """
        solid, water = self.total.tolist()
        return {
            "bin_width": self.width,
            "step_counts": self.current.tolist(),
            "cumulative_counts": self.cumulative.tolist(),
            "cumulative_mean": water / solid if solid > 1e-12 else None,
        }


class Dryer:
    """Transient dryer with two-way coupling of gas and spray.

    Parameters
    ----------
    mesh : Mesh
        Mesh of the case.
    case : Case
        The case to simulate.
    """

    def __init__(self, mesh: Mesh, case: Case) -> None:
        self.m, self.c = mesh, case
        m, c = mesh, case
        self.flow = Flow(m, c)
        self.walls = WallExchange(m, c)
        self.wall_heat = self.wall_energy = 0.0
        self.wall_flow = torch.zeros((), dtype=FP)  # wall_heat for differentiation
        # Gas: dry air, vapour, sensible enthalpy. Initially full of inlet gas.
        inlet = torch.empty((m.volume.shape[1], 3), dtype=FP)
        self.inlet_rates = {}
        for patch in c.inlets:
            band = m.inlet_rings[patch.name]
            h = (CA + CV * patch.humidity) * patch.air_temp
            inlet[band, 0] = 1
            inlet[band, 1] = patch.humidity
            inlet[band, 2] = h
            self.inlet_rates[patch.name] = patch.air * (1 + patch.humidity)
        # Each column starts full of its own inlet gas at ambient pressure.
        per_mass = inlet / inlet[:, :2].sum(-1, keepdim=True)
        self.gas = self.flow.mass[..., None] * per_mass
        self.gas_in = self.flow.rate[:, None] * inlet
        # If flow enters through the pressure boundary, draw from a reservoir
        # with the mass-weighted inlet composition and specific enthalpy.
        self.reservoir = self.gas_in.sum(0) / self.flow.inlet.sum()

        # Spray: solids, liquid, count, sensible enthalpy, axial momentum,
        # angular momentum and physical radial momentum.
        self.p = torch.zeros((*m.volume.shape, 7), dtype=FP)
        self.feed = self.p[0].clone()
        nozzle = c.atomizer
        area = m.patches[nozzle.name]
        band = m.nozzle_rings
        inner = c.spray_inner
        s = nozzle.solids
        specific_volume = s / RHO_SOLID + (1 - s) / RHO_WATER
        count = 6 * specific_volume / (pi * (nozzle.diameter * 1e-6) ** 3)
        props = [s, 1 - s, count, (CS * s + CL * (1 - s)) * nozzle.feed_temp, nozzle.speed]
        self.feed[band, :5] = torch.stack([torch.as_tensor(a, dtype=FP) for a in props])
        if c.fit_nozzle:
            x = m.centers[band].clamp(inner, nozzle.spray)
        else:
            # Radial speed varies linearly across the annulus. Its exact
            # area average is its value at the wetted portion's mean radius.
            edges = m.x.clamp(inner, nozzle.spray)
            a, b = edges[:-1][band], edges[1:][band]
            x = (2 / 3) * (a * a + a * b + b * b) / (a + b)
        self.feed[band, 6] = launch_radial(nozzle, inner, x)
        self.feed[band] *= (nozzle.feed * area / area.sum())[:, None]

        self.inflow = totals(self.gas_in, self.feed)
        self.inventory = totals(self.gas, self.p)
        self.error = torch.zeros_like(self.inventory)
        self.recovered = self.evaporated = self.time = 0.0
        self.backflow = -self.flow.z[-1].clamp_max(0).sum() * self.reservoir
        self.out = (self.flow.z[-1, :, None].clamp_min(0) * per_mass).sum(0) - self.backflow
        self.powder = torch.zeros(7, dtype=FP)
        self.outlet_moisture = OutletMoisture(s)
        self.evap_rate = 0.0
        self.steps = 0
        self.peak_courant = 0.0
        self.peak_spray_courant = 0.0
        # Representative tracks in fractional radius and physical depth.
        radii = [inner, (inner + nozzle.spray) / 2, nozzle.spray]
        self.x = torch.tensor(radii if nozzle.feed else [], dtype=FP)
        self.z = torch.full_like(self.x, nozzle.depth)
        self.trace_velocity = torch.stack(
            (
                torch.zeros_like(self.x) + nozzle.speed,
                launch_radial(nozzle, inner, self.x),
                torch.zeros_like(self.x),
            ),
            dim=-1,
        )
        self.trace_radius = self.x * m.radius[m.nozzle_row]
        self.azimuth = torch.zeros_like(self.x)
        self.feed_inertia = (nozzle.diameter * 1e-6) ** 2 / (18 * specific_volume)
        self.drops = DropHistory(self.x, nozzle, 1 / count)

    def response_time(self) -> torch.Tensor:
        """Stokes response time of the drops in each cell.

        Returns
        -------
        torch.Tensor
            Response time, s.
        """
        solid, liquid, n = self.p[..., :3].unbind(-1)
        d = diameter(solid, liquid, n, self.c.atomizer.shell)
        inertia = ratio(solid + liquid, 3 * pi * d * n)
        # Extrapolate fresh-drop properties into empty cells at the spray front.
        return torch.where(inertia > 0, inertia, self.feed_inertia) / self.flow.mu

    def drop_diffusivity(self) -> torch.Tensor:
        """Turbulent diffusivity of the drops. Zero if dispersion is off.

        Returns
        -------
        torch.Tensor
            Diffusivity of each cell, m²/s.
        """
        if not self.c.drop_diffusion or self.flow.turb is None:
            return torch.zeros_like(self.m.volume)
        return self.flow.turb.drop_diffusivity(self.response_time(), self.c.particle_schmidt)

    def velocities(self) -> tuple[torch.Tensor, ...]:
        """Drop velocities from the momentum inventories.

        Returns
        -------
        tuple of torch.Tensor
            Axial velocity, angular momentum per mass (r u_theta) and radial velocity.
        """
        mass = self.p[..., 0] + self.p[..., 1]
        return ratio(self.p[..., 4:], mass[..., None]).unbind(-1)

    def _transport(self, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Transport the gas and the spray by one step.

        Parameters
        ----------
        dt : float
            Time step, s.

        Returns
        -------
        exhaust : torch.Tensor
            Gas leaving in this step, per ring.
        powder : torch.Tensor
            Spray leaving in this step, per ring. Without feed this is the zero feed.
        """
        f = self.flow
        # The gas moves with the face mass fluxes. Each cell ends the step
        # with the mass that fits it at ambient pressure.
        mass = self.gas[..., 0] + self.gas[..., 1]
        capacity = mass - dt * divergence(f.z, f.radial)
        courant = dt * (outgoing(f.z, f.radial) / capacity).max().item()
        self.peak_courant = max(self.peak_courant, courant)
        self.gas, exhaust = transport(
            self.gas,
            capacity,
            dt,
            f.z,
            f.radial,
            self.gas_in,
            backflow=self.reservoir,
            diffusion=f.g.diffusion(f.rho * f.turb.nut / 0.85) if f.turb is not None else (),
        )
        self.backflow = -f.z[-1].clamp_max(0).sum() * self.reservoir
        if not self.c.atomizer.feed:
            return exhaust, self.feed

        # Include the incoming momentum when predicting the face flux.
        # Otherwise a fresh spray follows the gas on its first transport step.
        self.p[self.m.nozzle_row] += dt * self.feed
        # Interpolate slip onto the same projected faces. Empty cells use
        # zero slip. The top and walls are impermeable to dispersed material.
        vz, _, vr = self.velocities()
        occupied = self.p[..., 0] > 0
        z, r = f.g.flux(
            torch.where(occupied, vz - f.uz, 0.0), torch.where(occupied, vr - f.ur, 0.0)
        )
        gas_z, gas_r = f.volume_flux()
        z[1:] += gas_z[1:]
        z[-1].clamp_min_(0)
        r += gas_r
        turnover = outgoing(z, r) / self.m.volume
        # Ignore the tiny implicit-transport tail for the diagnostic only.
        # Match the viewer's particle loading threshold (kg/m³).
        loaded = self.p[..., 0] + self.p[..., 1] > 1e-10 * self.m.volume
        spray_co = dt * torch.where(loaded, turnover, 0.0).max().item()
        self.peak_spray_courant = max(self.peak_spray_courant, spray_co)
        diffusion: tuple[torch.Tensor, ...] = ()
        if f.turb is not None and self.c.drop_diffusion:
            diffusion = f.g.diffusion(self.drop_diffusivity())
        self.p, powder = transport(self.p, self.m.volume, dt, z, r, diffusion=diffusion)
        return exhaust, powder

    def _exchange(self, dt: float) -> tuple[float, torch.Tensor | None]:
        """Apply evaporation, wall heat and drag over one step.

        Parameters
        ----------
        dt : float
            Time step, s.

        Returns
        -------
        heat : float
            Heat from the walls, J.
        reaction : torch.Tensor or None
            Velocity change of the gas. None without feed.
        """
        f = self.flow
        rho = (self.gas[..., 0] + self.gas[..., 1]) / self.m.volume
        if self.c.atomizer.feed:
            nozzle = self.c.atomizer
            solid, liquid, n = self.p[..., :3].unbind(-1)
            d = diameter(solid, liquid, n, nozzle.shell)
            vz, angular, vr = self.velocities()
            # Slip at the start of the step, before drag relaxes it. The
            # transfer and drag coefficients stay frozen over the step.
            sz, sr, st = vz - f.uz, vr - f.ur, (angular - f.u[..., 2]) / f.r
            slip = (sz * sz + sr * sr + st * st).sqrt()
            faster = drag_factor(rho * slip * d / f.mu)
            conductance, vapour = transfer(d, n, slip, rho, *temperatures(self.gas, self.p))
            # Update copies. Automatic differentiation keeps the values read above.
            self.gas, self.p = self.gas.clone(), self.p.clone()
            evaporated = exchange(
                self.gas,
                self.p,
                dt * conductance,
                dt * vapour,
                nozzle.critical_moisture,
                nozzle.sorption,
            )
        heat = self.walls.apply(self.gas, dt)
        self.wall_heat = heat / dt
        self.wall_flow = self.walls.total / dt
        self.wall_energy += heat
        f.mu = viscosity(gas_temperature(self.gas))
        if not self.c.atomizer.feed:
            return heat, None
        mass = self.p[..., 0] + self.p[..., 1]
        tau = (self.response_time() / faster).clamp_min(1e-10)
        velocity = torch.stack((vz, vr, angular), dim=-1)
        acceleration = torch.zeros_like(velocity)
        acceleration[..., 0] = GRAVITY
        acceleration[..., 1] = angular.square() / f.r**3
        updated, reaction = drag(
            f.u,
            velocity,
            self.gas[..., 0] + self.gas[..., 1],
            mass,
            evaporated,
            tau,
            acceleration,
            dt,
        )
        vz, vr, angular = updated.unbind(-1)
        momentum = mass[..., None] * torch.stack((vz, angular, vr), dim=-1)
        self.p = torch.cat((self.p[..., :4], momentum), -1)

        self.evap_rate = evaporated.sum().item() / dt
        self.evaporated += self.evap_rate * dt
        if self.steps >= self.c.trajectory_step:
            self._trace(dt, rho)
        return heat, reaction

    def _trace_cells(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Row and ring of the cell around each launch ray.

        Returns
        -------
        i : torch.Tensor
            Row of each ray.
        j : torch.Tensor
            Ring of each ray.
        """
        m = self.m
        i = torch.searchsorted(m.z[1:], self.z, right=True).clamp_max(len(m.z) - 2)
        j = torch.searchsorted(m.x[1:], self.x).clamp_max(len(m.x) - 2)
        if self.steps == self.c.trajectory_step:
            j.clamp_(m.nozzle_rings.start, m.nozzle_rings.stop - 1)
        return i, j

    def _trace(self, dt: float, rho: torch.Tensor) -> None:
        """Passive launch rays retain their own slip, even in a shared spray cell.

        Parameters
        ----------
        dt : float
            Time step, s.
        rho : torch.Tensor
            Gas density of each cell, kg/m³.
        """
        m, f = self.m, self.flow
        active = self.z < m.z[-1]
        if not active.any():
            return
        i, j = self._trace_cells()

        # Integrate drag and gravity in the local Cartesian frame. The drag
        # coefficient is frozen at the slip at the start of the step.
        drops = self.drops
        response = ((drops.solid + drops.water) / (3 * pi * f.mu[i, j] * drops.diameter))[
            :, None
        ]
        terminal = f.u[i, j].clone()
        terminal[:, 2] /= f.r[i, j]
        terminal[self.trace_radius == 0, 1:] = 0  # symmetry on the axis
        sz, sr, st = (self.trace_velocity - terminal).unbind(-1)
        speed = (sz * sz + sr * sr + st * st).sqrt()
        response /= drag_factor(rho[i, j] * speed * drops.diameter / f.mu[i, j])[:, None]
        terminal[:, 0] += GRAVITY * response[:, 0]
        slip = self.trace_velocity - terminal
        # Clip the last residence interval to the outlet crossing, using
        # the same analytic trajectory as the velocity update.
        elapsed = active[:, None].to(self.x) * dt
        left = (m.z[-1] - self.z)[:, None]

        def travel(t: torch.Tensor) -> torch.Tensor:
            return t * terminal[:, :1] - response * torch.expm1(-t / response) * slip[:, :1]

        exiting = active[:, None] & (travel(elapsed) >= left)
        if exiting.any():
            lo, hi = torch.zeros_like(elapsed), elapsed
            for _ in range(24):
                mid = (lo + hi) / 2
                before = travel(mid) < left
                lo, hi = torch.where(before, mid, lo), torch.where(before, hi, mid)
            elapsed = torch.where(exiting, hi, elapsed)
        drops.advance(self.gas[i, j], elapsed[:, 0], speed, rho[i, j])
        decay = -torch.expm1(-elapsed / response)
        dz, dr, ds = (elapsed * terminal + response * decay * slip).unbind(-1)
        vz, vr, vt = (self.trace_velocity - decay * slip).unbind(-1)

        # Rotate back to the cylindrical basis after tangential travel.
        a = self.trace_radius + dr
        radius = torch.hypot(a, ds)
        # Accumulate the signed change of basis at every step, before
        # subsampling for display. A ray on the axis has no angular motion.
        self.azimuth += torch.where(active & (radius > 0), torch.atan2(ds, a), 0.0)
        divisor = radius.clamp_min(1e-15)
        self.trace_velocity = torch.stack(
            (vz, (a * vr + ds * vt) / divisor, (a * vt - ds * vr) / divisor), -1
        )
        self.z = torch.where(exiting[:, 0], m.z[-1], self.z + dz).clamp(0, m.z[-1].item())
        i = torch.searchsorted(m.z[1:], self.z).clamp_max(len(m.z) - 2)
        t = (self.z - m.z[i]) / (m.z[i + 1] - m.z[i])
        wall = torch.lerp(m.radius[i], m.radius[i + 1], t)
        self.trace_radius = torch.where(active, torch.minimum(radius, wall), self.trace_radius)
        self.x = self.trace_radius / wall

    def step(self, dt: float) -> None:
        """Advance the dryer by one time step and check the balances.

        Parameters
        ----------
        dt : float
            Time step, s.

        Raises
        ------
        ArithmeticError
            If an inventory check fails.
        """
        exhaust, powder = self._transport(dt)
        heat, reaction = self._exchange(dt)
        # Gas that no longer fits its cell at ambient pressure leaves during
        # the next step. This is the thermal expansion of the flow.
        dry, vapour, _ = self.gas.unbind(-1)
        fitting = density(gas_temperature(self.gas), vapour / dry) * self.m.volume
        self.flow.set_gas(dry + vapour, (dry + vapour - fitting) / dt)
        self.flow.step(dt, reaction)

        new = totals(self.gas, self.p)
        outflow = totals(exhaust, powder)
        residual = new - self.inventory - dt * self.inflow + outflow
        residual[-1] -= heat
        scale = (self.inventory.abs() + dt * self.inflow).clamp_min(1e-20)
        scale[-1] += abs(heat)
        self.error = torch.maximum(self.error, residual.abs() / scale)
        if not (
            torch.isfinite(self.p).all()
            and torch.isfinite(self.gas).all()
            and self.p[..., :3].min() >= 0
            and self.gas[..., :2].min() >= 0
            and self.error.max() < 1e-10
        ):
            raise ArithmeticError(
                f"Inventory check failed at step {self.steps + 1}. Reduce dt or check inputs."
            )
        self.inventory = new
        self.time += dt
        self.steps += 1
        self.out = exhaust.sum(0) / dt
        self.powder = powder.sum(0) / dt
        self.outlet_moisture.add(powder)
        self.recovered += powder[:, 0].sum().item()

    def economics(self) -> dict[str, torch.Tensor]:
        """Energy, losses and cost of the streams of the last step.

        Returns
        -------
        dict of str to torch.Tensor
            Figures of economics.economics.
        """
        gas, feed = self.gas_in, self.feed
        return economics(
            self.c.economics,
            gas.unbind(-1),
            (feed[:, 0], feed[:, 1], feed[:, 3]),
            self.out.unbind(-1),
            (self.powder[0], self.powder[1], self.powder[3]),
            self.wall_flow,
        )

    def report(self) -> dict[str, Any]:
        """Headline numbers of the current state.

        Returns
        -------
        dict
            JSON-ready scalars, balance errors, inventories and costs.
        """
        with torch.no_grad():
            costs = dict.fromkeys(PER_PRODUCT)
            costs.update((k, v.item()) for k, v in self.economics().items())
        # Report net discharge for budgets, but sample only the exiting gas.
        dry, vapour, h = (self.out + self.backflow).tolist()
        solid, liquid = self.powder[:2].tolist()
        injected = self.inflow[2].item() * self.time
        return {
            "time": self.time,
            "step": self.steps,
            "pressure": self.flow.drop,
            "continuity": self.flow.continuity,
            "peak_courant": self.peak_courant,
            "peak_spray_courant": self.peak_spray_courant,
            "reverse_volume": (
                self.m.volume[self.flow.uz < 0].sum() / self.m.volume.sum()
            ).item(),
            "gas_backflow": self.backflow[:2].sum().item(),
            "wall_heat": self.wall_heat,
            "wall_energy": self.wall_energy,
            "gas_in": sum(self.inlet_rates.values()),
            "gas_inlets": self.inlet_rates,
            "gas_out": self.out[:2].sum().item(),
            "feed": self.c.atomizer.feed,
            "powder_out": solid + liquid,
            "temperature": h / (CA * dry + CV * vapour),
            "humidity": vapour / dry,
            "evaporation": self.evap_rate,
            "evaporated": self.evaporated,
            "recovery": self.recovered / injected if injected else None,
            "moisture": liquid / solid if solid > 1e-12 else None,
            "outlet_moisture": self.outlet_moisture.report(),
            "errors": dict(zip(BALANCES, self.error.tolist(), strict=True)),
            "inventory": dict(zip(BALANCES, self.inventory.tolist(), strict=True)),
            **costs,
        }

    def fields(self) -> dict[str, torch.Tensor]:
        """Cell fields of the current state.

        Returns
        -------
        dict of str to torch.Tensor
            Fields by name. Turbulence fields are present for k-epsilon.
        """
        tg, tp = temperatures(self.gas, self.p)
        solid, liquid, n = self.p[..., :3].unbind(-1)
        vz, angular, vr = self.velocities()
        f = self.flow
        fields = {
            "temperature": tg,
            "density": (self.gas[..., 0] + self.gas[..., 1]) / self.m.volume,
            "viscosity": f.mu,
            "humidity": self.gas[..., 1] / self.gas[..., 0],
            "pressure": f.pressure,
            "gas_z": f.uz,
            "gas_r": f.ur,
            "gas_theta": f.ut,
            "concentration": (solid + liquid) / self.m.volume,
            "particle_temp": tp,
            "diameter": diameter(solid, liquid, n, self.c.atomizer.shell) * 1e6,
            "moisture": ratio(liquid, solid),
            "particle_z": vz,
            "particle_r": vr,
            "particle_theta": angular / f.r,
        }

        if f.turb is not None:
            fields.update(
                k=f.turb.k,
                epsilon=f.turb.epsilon,
                eddy_viscosity=f.turb.nut,
                drop_diffusivity=self.drop_diffusivity(),
            )
        return fields

    def frames(
        self, progress: Callable[["Dryer", int], None] | None = None
    ) -> Iterator[dict[str, Any]]:
        """Bound response size even for fine grids. Include initial and final states.

        Parameters
        ----------
        progress : callable, optional
            Called with the dryer and the step count after steps that yield no frame.

        Yields
        ------
        dict
            Report, fields, drop tracks and trajectory samples of one snapshot.
        """
        steps = self.c.steps
        launch = self.c.trajectory_step
        flight_steps = steps - launch
        stride = max(1, ceil(steps / min(80, 320000 / self.m.volume.numel())))
        # Tiny coordinate samples preserve the launch path between expensive fields.
        path: list[list[tuple[float, float]]] = []
        previous: list[dict[str, float] | None] = [None for _ in self.x]
        samples: list[list[dict[str, float]]] = [[] for _ in self.x]
        for i in range(steps + 1):
            if i:
                self.step(self.c.dt if i < steps else self.c.duration - self.time)
            age = i - launch
            tracking = bool(samples) and age >= 0
            snapshot = i % stride == 0 or i == steps or (tracking and age == 0)
            if tracking and (snapshot or age <= 24 or age % ceil(flight_steps / 600) == 0):
                for k, point in self.drops.sample(
                    self.trace_radius,
                    self.azimuth,
                    self.z,
                    self.trace_velocity,
                    previous,
                    self.gas[self._trace_cells()],
                ):
                    point["time"] = min(self.time, launch * self.c.dt + point["age"])
                    samples[k].append(point)
            if snapshot:
                fields = {k: v.flatten().tolist() for k, v in self.fields().items()}
                yield dict(
                    **self.report(),
                    fields=fields,
                    tracks=list(zip(self.x.tolist(), self.z.tolist(), strict=True))
                    if tracking
                    else [],
                    path=path,
                    trajectories=samples if tracking else [],
                )
                path = []
                samples = [[] for _ in self.x]
            else:
                if tracking and (age <= 24 or age % ceil(flight_steps / 300) == 0):
                    path.append(list(zip(self.x.tolist(), self.z.tolist(), strict=True)))
                if progress is not None:
                    progress(self, steps)
