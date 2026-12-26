"""Population balance of layering growth coupled to a well-mixed bed heat and water balance.

Particle sizes follow Heinrich et al. (2002): every particle grows at the same
rate, which spreads the sprayed solids in proportion to particle surface. The
drying side reduces Heinrich and Mörl (1999) to a well-mixed bed with gas in
plug flow: a liquid film covers a fraction of the surface, the degree of wetting.
"""

from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass
from math import ceil, log, pi
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr

from ..common.transient import Rates, Step
from ..gas import (
    CA,
    CL,
    CV,
    GRAVITY,
    LATENT,
    PRANDTL,
    SCHMIDT,
    density,
    relative_humidity,
    saturation_humidity,
    viscosity,
)
from .case import Case
from .physics import (
    PACKED_VOIDAGE,
    RHO_WATER,
    archimedes,
    bed_transfer,
    expansion,
    impingement,
    minimum_fluidization,
    terminal,
)

CFL = 0.4
HOUR = 3600.0
STRIPS = 24  # over the height of the outlet opening
DRYING_STEP = 30.0  # longest implicit step of the bed water and heat balance, s

Array = NDArray[np.float64]


def implicit(
    rates: Rates,
    time: float,
    start: Array,
    dt: float,
    scale: Array,
    depth: int = 0,
    trace: list[Step] | None = None,
) -> Array:
    """One backward Euler step of y' = rates(time, y), solved by Newton's method.

    rates takes states as columns. The Jacobian comes from one call with every
    state perturbed in turn. A step that does not converge is split in two.

    Parameters
    ----------
    rates : callable
        Function of time (s) and states, one column each, that returns dy/dt.
    time : float
        Time at the end of the step (s).
    start : ndarray
        State at the beginning of the step.
    dt : float
        Step length (s).
    scale : ndarray
        Smallest magnitude of each state, for the perturbation and the tolerance.
    depth : int
        Number of times the step has been halved.
    trace : list, optional
        Append accepted times (s), step lengths (s) and states for reverse replay.

    Returns
    -------
    ndarray
        State at the end of the step.

    Raises
    ------
    ArithmeticError
        If the step still does not converge after many halvings.
    """
    size = len(start)
    y = start.copy()
    for _ in range(12):
        nudge = 1e-7 * np.maximum(np.abs(y), scale)
        columns = np.column_stack([y, y[:, None] + np.diag(nudge)])
        slopes = rates(time, columns)
        residual = y - start - dt * slopes[:, 0]
        jacobian = np.eye(size) - dt * (slopes[:, 1:] - slopes[:, :1]) / nudge
        change = np.linalg.solve(jacobian, -residual)
        y += change
        if np.all(np.abs(change) <= 1e-10 * np.maximum(np.abs(y), scale)):
            if trace is not None:
                trace.append((time, dt, y))
            return y
    if depth > 20:
        raise ArithmeticError("The bed heat and water balance did not converge")
    half = implicit(rates, time - dt / 2, start, dt / 2, scale, depth + 1, trace)
    return implicit(rates, time, half, dt / 2, scale, depth + 1, trace)


def limited(count: Array) -> Array:
    """Koren-limited upwind value at each interior face for growth towards larger sizes.

    Parameters
    ----------
    count : ndarray
        Particle number per size class, smallest first.

    Returns
    -------
    ndarray
        One value per interior face, one fewer than the classes.
    """
    padded = np.concatenate(([0.0], count))
    a, b = np.diff(padded)[:-1], np.diff(count)  # N_i - N_{i-1}, N_{i+1} - N_i
    sign = np.sign(a)
    a, b = sign * a, sign * b
    slope = np.maximum(0, np.minimum(np.minimum(2 * b, (a + 2 * b) / 3), 2 * a))
    return count[:-1] + 0.5 * sign * slope


@dataclass
class Moments:
    """Independent bed properties for evaluating the gas at fixed particle counts."""

    mass: float  # kg
    area: float  # m²
    temp: float  # °C


@dataclass
class BedStep:
    """One split step with the drying trace and the state before discharge."""

    index: int
    before: "Granulator"
    dt: float
    steps: list[Step]
    grown: "Granulator | None" = None


class Granulator:
    """A batch or continuous bed in one round vessel.

    Parameters
    ----------
    case : Case
        A checked case. Its chambers are not used here.
    """

    def __init__(self, case: Case) -> None:
        self.moments: Moments | None = None
        c = self.case = case
        top = c.max_diameter * 1e-6
        if c.grid == "geometric":
            self.edges = np.geomspace(c.min_diameter * 1e-6, top, c.classes + 1)
            self.d = np.sqrt(self.edges[:-1] * self.edges[1:])
            # Classes are uniform in ln d, where a face at size d moves past
            # (dd/dt) / (d ln ratio) classes per second.
            self.pace = 1 / (self.edges[1:-1] * log(self.edges[1] / self.edges[0]))
        else:
            self.edges = np.linspace(0, top, c.classes + 1)
            self.d = (self.edges[:-1] + self.edges[1:]) / 2
            self.pace = np.full(c.classes - 1, 1 / self.edges[1])
        self.width = np.diff(self.edges)
        self.m = c.particle_density * pi / 6 * self.d**3
        self.section = pi / 4 * c.diameter**2
        continuous = c.mode == "continuous"

        self.air = c.air / HOUR
        self.spray_solids = c.spray * c.solids / HOUR
        self.spray_water = c.spray * (1 - c.solids) / HOUR
        self.seed_feed = c.seed_feed / HOUR if continuous else 0.0
        self.nuclei = self.shares(c.nuclei_diameter, c.nuclei_spread) / self.m
        self.milled = self.shares(c.mill_diameter, c.mill_spread) / self.m

        micron = self.d * 1e6
        self.cut = self.separation(micron, c.cut_diameter, c.cut_sharpness)
        self.over = self.separation(micron, c.screen_upper, c.cut_sharpness)
        under = 1 - self.separation(micron, c.screen_lower, c.cut_sharpness)
        self.between = (1 - self.over) * (1 - under)
        self.discharging = continuous

        self.count = c.bed_mass * self.shares(c.seed_diameter, c.seed_spread) / self.m
        # Water (kg) and enthalpy (J) of the solids in each compartment, lowest first.
        # The size distribution is common to all of them: solids mix within seconds,
        # growth takes hours.
        n = c.compartments
        self.water = np.zeros(n)
        self.energy = np.full(n, c.bed_mass * c.heat_capacity * c.bed_temp / n)
        self.dust = c.overspray  # share of the sprayed solids that misses the particles
        # Of the dust, the filter returns a share to the bed. Part of that sticks to
        # particles as layer, the rest stays as nuclei.
        self.kept = c.dust_return
        self.stuck = c.dust_return * c.dust_integration
        self.time = 0.0  # s
        self.steps = 0
        self.growth_rate = 0.0  # m/s
        self.layer = 0.0  # m, thickness added to every particle so far
        self.start = {"solids": c.bed_mass, "energy": float(self.energy.sum())}
        # Cumulative kg and J.
        self.totals = dict.fromkeys(
            (
                "sprayed",
                "seeds",
                "product",
                "water_in",
                "evaporated",
                "product_water",
                "lost_water",
                "feed_heat",
                "gas_heat",
                "wall_heat",
                "product_heat",
                "recycled",
                "milled",
                "dust_lost",
                "moved",
                "moved_water",
                "moved_heat",
            ),
            0.0,
        )
        self.product_count = np.zeros_like(self.count)
        self.throttled = False
        self.last = dict(self.totals), 0.0, self.product_count.copy()

    def snapshot(self) -> "Granulator":
        """Copy the evolving bed state, sharing the fixed case and size grid.

        Returns
        -------
        Granulator
            Independent checkpoint for advancing or replaying the bed.
        """
        bed = copy(self)
        bed.count = self.count.copy()
        bed.water = self.water.copy()
        bed.energy = self.energy.copy()
        bed.product_count = self.product_count.copy()
        bed.totals = self.totals.copy()
        return bed

    def shares(self, mean: float, spread: float) -> Array:
        """Mass fraction per size class of a normal distribution in µm, cut to the grid.

        Parameters
        ----------
        mean : float
            Mean diameter (µm).
        spread : float
            Standard deviation (µm).

        Returns
        -------
        ndarray
            Fractions that sum to 1.
        """
        mass = np.diff(ndtr((self.edges * 1e6 - mean) / spread))
        return mass / mass.sum()

    @staticmethod
    def separation(d: Array, cut: float, sharpness: float) -> Array:
        """Share of particles of size d reporting to the coarse side of a cut.

        Parameters
        ----------
        d : ndarray
            Particle diameter (µm).
        cut : float
            Cut diameter (µm).
        sharpness : float
            Standard deviation of the separation over the cut size.

        Returns
        -------
        ndarray
            Share between 0 and 1 for each diameter.
        """
        return ndtr((d - cut) / (sharpness * cut))

    @property
    def solids(self) -> float:
        """Dry mass of the particles in the bed (kg).

        Returns
        -------
        float
            Mass (kg).
        """
        if self.moments is not None:
            return self.moments.mass
        return float(self.count @ self.m)

    @property
    def surface(self) -> float:
        """Surface of the particles in the bed (m²).

        Returns
        -------
        float
            Surface (m²).
        """
        if self.moments is not None:
            return self.moments.area
        return float(pi * self.count @ self.d**2)

    @property
    def sauter(self) -> float:
        """Sauter mean diameter (m).

        Returns
        -------
        float
            Diameter (m).
        """
        if self.moments is not None:
            return 6 * self.solids / (self.case.particle_density * self.surface)
        return float((self.count @ self.d**3) / (self.count @ self.d**2))

    @property
    def temperature(self) -> float:
        """Mean over the bed (°C).

        Returns
        -------
        float
            Solids temperature (°C).
        """
        if self.moments is not None:
            return self.moments.temp
        heat = self.solids * self.case.heat_capacity + self.water.sum() * CL
        return float(self.energy.sum() / heat)

    @property
    def temperatures(self) -> Array:
        """By compartment (°C).

        Returns
        -------
        ndarray
            Solids temperature of each compartment (°C), lowest first.
        """
        each = self.solids / self.case.compartments
        return self.energy / (each * self.case.heat_capacity + self.water * CL)

    def grow(self, count: Array, rate: float) -> tuple[Array, float, float]:
        """Return dN/dt, growth rate dd/dt (m/s) and classes crossed per second.

        rate is the solids deposition (kg/s). The growth rate is set so the
        mass gained by particles crossing class boundaries equals the deposited
        mass exactly. It tends to 2 rate / (density × surface) on a fine grid.

        Parameters
        ----------
        count : ndarray
            Particle number per size class.
        rate : float
            Solids deposition (kg/s).

        Returns
        -------
        change : ndarray
            Rate of change dN/dt per class (1/s).
        speed : float
            Growth rate dd/dt (m/s).
        pace : float
            Largest number of classes crossed per second (1/s).
        """
        face = self.pace * limited(count)  # particles crossing each face per metre of growth
        lift = float(face @ np.diff(self.m))
        if lift <= 0 or rate <= 0:
            return np.zeros_like(count), 0.0, 0.0
        speed = rate / lift
        flux = np.concatenate(([0.0], speed * face, [0.0]))
        return -np.diff(flux), speed, speed * float(self.pace[face > 0].max())

    def flow(self, temp: float) -> dict[str, float]:
        """Gas-side state of the bed at a bed temperature.

        Parameters
        ----------
        temp : float
            Bed temperature (°C).

        Returns
        -------
        dict
            Gas density "rho" (kg/m³) and viscosity "mu" (Pa s), superficial velocity
            "speed" and velocity at minimum fluidization "minimum" (m/s), "voidage",
            bed "height" (m), mass transfer coefficient "beta" (m/s) and heat transfer
            coefficient "alpha" (W/(m² K)).
        """
        c = self.case
        d = self.sauter
        rho, mu = density(temp, c.humidity), viscosity(temp)
        speed = self.air * (1 + c.humidity) / (rho * self.section)
        ar = archimedes(d, c.particle_density, rho, mu)
        reynolds = rho * speed * d / mu
        voidage = expansion(reynolds, ar)
        return {
            "rho": rho,
            "mu": mu,
            "speed": speed,
            "voidage": voidage,
            "height": self.solids / (c.particle_density * (1 - voidage) * self.section),
            "minimum": minimum_fluidization(ar) * mu / (rho * d),
            "beta": bed_transfer(reynolds, voidage, SCHMIDT) * mu / (rho * SCHMIDT * d),
            "alpha": bed_transfer(reynolds, voidage, PRANDTL) * CA * mu / (PRANDTL * d),
        }

    def deposition(self, gas: dict[str, float]) -> tuple[Array, float, dict[str, float]]:
        """Share of the spray landing in each compartment, and the share that passes the bed.

        Drops are caught by particles along the spray axis like dust in a
        scrubber: their flow decays with exp(-λ s), λ = 3/2 (1 - ε)/ε η/d, with
        the impingement efficiency η of one particle and the voidage ε of the
        spray jet. A top nozzle sprays down from the bed surface or from its own
        height if submerged, and what reaches the distributor stays in the
        lowest compartment. A bottom nozzle sprays up, and what passes the bed
        surface leaves with the air.

        Parameters
        ----------
        gas : dict
            Gas-side state from flow().

        Returns
        -------
        spread : ndarray
            Share of the spray caught in each compartment, lowest first.
        passing : float
            Share of the spray that passes the bed.
        spray : dict
            Decay coefficient "decay" (1/m) and "start" height of the jet (m).
        """
        c = self.case
        d = self.sauter
        up = c.nozzle == "bottom"
        slip = abs(c.drop_velocity + (-1 if up else 1) * gas["speed"] / gas["voidage"])
        stokes = RHO_WATER * slip * (c.drop_diameter * 1e-6) ** 2 / (18 * gas["mu"] * d)
        efficiency = impingement(stokes, gas["rho"] * slip * d / gas["mu"])
        decay = 1.5 * (1 - c.jet_voidage) / c.jet_voidage * efficiency / d
        edges = np.linspace(0, gas["height"], c.compartments + 1)
        start = min(c.nozzle_height, gas["height"])
        left = np.exp(-decay * np.maximum((edges - start) if up else (start - edges), 0))
        if up:
            return left[:-1] - left[1:], float(left[-1]), {"decay": decay, "start": start}
        spread = left[1:] - left[:-1]
        spread[0] += left[0]
        return spread, 0.0, {"decay": decay, "start": start}

    def sweep(
        self, water: Array, temp: Array, surface: float, gas: dict[str, float]
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Pass the air up through the compartments.

        water (kg) and temp (°C) hold one row per compartment, lowest first.
        Within a compartment the solids have one temperature and the air is in
        plug flow. Only the wetted share of the surface evaporates. All of it
        takes heat, and all of it takes condensate. Returns evaporation (kg/s),
        heat from the gas (W), the degree of wetting, and the temperature and
        humidity of the air leaving each compartment.

        Parameters
        ----------
        water : ndarray
            Water on the solids of each compartment (kg). Further axes hold
            separate states that are evaluated together.
        temp : ndarray
            Solids temperature of each compartment (°C), shaped like water.
        surface : float
            Particle surface of the whole bed (m²).
        gas : dict
            Gas-side state from flow().

        Returns
        -------
        rate : ndarray
            Evaporation (kg/s).
        heat : ndarray
            Heat from the gas (W).
        wetting : ndarray
            Degree of wetting.
        gas_temp : ndarray
            Temperature of the air leaving each compartment (°C).
        humidity : ndarray
            Its humidity (kg vapour/kg dry air).
        """
        c = self.case
        area = surface / c.compartments
        wetting = np.clip(water / (RHO_WATER * c.film_thickness * 1e-6 * area), 0, 1)
        units = gas["beta"] * gas["rho"] / (1 + c.humidity) * area / self.air
        rate, heat = np.empty_like(temp), np.empty_like(temp)
        gas_temp, humidity = np.empty_like(temp), np.empty_like(temp)
        air_temp, vapour = c.air_temp, c.humidity
        for k in range(c.compartments):
            drive = saturation_humidity(temp[k]) - vapour
            rate[k] = (
                self.air * drive * -np.expm1(-units * np.where(drive > 0, wetting[k], 1.0))
            )
            capacity = self.air * (CA + CV * vapour)
            heat[k] = (
                capacity * (air_temp - temp[k]) * -np.expm1(-gas["alpha"] * area / capacity)
            )
            vapour = vapour + rate[k] / self.air
            air_temp = (capacity * air_temp - heat[k] + rate[k] * CV * temp[k]) / (
                self.air * (CA + CV * vapour)
            )
            gas_temp[k], humidity[k] = air_temp, vapour
        return rate, heat, wetting, gas_temp, humidity

    def _balances(self) -> tuple[Rates, Array]:
        """Freeze the gas and feed for one growth step.

        Returns
        -------
        callable
            Balance rates in kg/s and W.
        ndarray
            Feed heat per compartment (W).
        """
        c = self.case
        n = c.compartments
        solids, surface = self.solids, self.surface
        gas = self.flow(self.temperature)
        spread, _, _ = self.deposition(gas)
        landing = (1 - c.overspray) * spread  # share of the spray reaching particles
        self.dust = 1 - float(landing.sum())
        water_in = self.spray_water * landing
        # Returned dust and external nuclei join the bed evenly over its height.
        solids_in = self.spray_solids * (landing + self.kept * self.dust / n)
        feed_heat = (solids_in * c.heat_capacity + water_in * CL) * c.spray_temp
        feed_heat = feed_heat + self.seed_feed / n * c.heat_capacity * c.ambient
        gain = (self.spray_solids * (1 - (1 - self.kept) * self.dust) + self.seed_feed) / n
        mixing = n * n / c.mixing_time  # exchange between neighbours, 1/s

        def spreading(values: Array) -> Array:
            """Return the net exchange between neighbouring compartments by mixing.

            Parameters
            ----------
            values : ndarray
                A quantity per compartment, along the first axis.

            Returns
            -------
            ndarray
                Net gain per second in each compartment.
            """
            step = np.diff(values, axis=0)
            flow = np.zeros_like(values)
            flow[:-1] += step
            flow[1:] -= step
            return mixing * flow

        def rates(t: float, y: Array) -> Array:
            """Return the time derivative of the bed balances.

            Parameters
            ----------
            t : float
                Time since the start of this drying step (s).
            y : ndarray
                One state per column: water (kg) and enthalpy (J) of each compartment, then
                total evaporation (kg), heat from the gas net of evaporation (J) and wall
                loss (J).

            Returns
            -------
            ndarray
                Derivatives dy/dt, shaped like y.
            """
            water, energy = y[:n], y[n : 2 * n]
            heat_capacity = (solids / n + gain * t) * c.heat_capacity + np.maximum(
                water, 0
            ) * CL
            temp = energy / heat_capacity
            rate, heat, *_ = self.sweep(water, temp, surface, gas)
            net = heat - rate * (LATENT + CV * temp)
            wall = c.wall_loss / n * (temp - c.ambient)
            out = np.empty_like(y)
            out[:n] = water_in[:, None] - rate + spreading(water)
            out[n : 2 * n] = feed_heat[:, None] + net - wall + spreading(energy)
            out[2 * n], out[2 * n + 1], out[2 * n + 2] = rate.sum(0), net.sum(0), wall.sum(0)
            return out

        return rates, feed_heat

    def dry(self, dt: float, trace: list[Step] | None = None) -> None:
        """Advance the water and enthalpy of each compartment while the solids grow.

        Parameters
        ----------
        dt : float
            Step length (s).
        trace : list, optional
            Accepted implicit steps for the reverse sweep.
        """
        n = self.case.compartments
        rates, feed_heat = self._balances()
        y = np.concatenate([self.water, self.energy, np.zeros(3)])
        scale = np.concatenate([np.full(n, 1e-6), np.full(n, 1.0), [1e-6, 1.0, 1.0]])
        steps = ceil(dt / DRYING_STEP)
        for i in range(steps):
            y = implicit(rates, (i + 1) * dt / steps, y, dt / steps, scale, trace=trace)
        water = y[:n]
        self.water, self.energy = np.maximum(water, 0), y[n : 2 * n].copy()
        for key, amount in (
            ("water_in", self.spray_water * dt),
            ("lost_water", self.spray_water * self.dust * dt),
            ("evaporated", y[2 * n] + np.minimum(water, 0).sum()),
            ("feed_heat", feed_heat.sum() * dt),
            ("gas_heat", y[2 * n + 1]),
            ("wall_heat", y[2 * n + 2]),
        ):
            self.totals[key] += float(amount)

    def outlet(self, gas: dict[str, float]) -> tuple[Array, float]:
        """Bed material the side opening can pass (kg/s), by compartment, and its covered share.

        The opening is a circle in the side wall. Fluidized solids leave it like
        a liquid leaves an orifice, after Jones and Davidson (1965):
        C ρ0 √(2 g H0) per area, with the bulk density ρ0 and the bed depth H0
        above the point, both at incipient fluidization. The opening is cut into
        horizontal strips. Only strips below the bed surface pass solids.

        Parameters
        ----------
        gas : dict
            Gas-side state from flow().

        Returns
        -------
        rate : ndarray
            Largest solids flow from each compartment (kg/s).
        covered : float
            Share of the opening area below the bed surface.
        """
        c = self.case
        radius = c.outlet_diameter / 2
        step = c.outlet_diameter / STRIPS
        z = c.outlet_height - radius + (np.arange(STRIPS) + 0.5) * step
        area = 2 * np.sqrt(radius**2 - (z - c.outlet_height) ** 2) * step
        area *= pi * radius**2 / area.sum()
        depth = np.maximum(gas["height"] - z, 0) * (1 - gas["voidage"]) / (1 - PACKED_VOIDAGE)
        bulk = c.particle_density * (1 - PACKED_VOIDAGE)
        rate = c.outlet_coefficient * bulk * np.sqrt(2 * GRAVITY * depth) * area
        index = np.minimum((z / gas["height"] * c.compartments).astype(int), c.compartments - 1)
        covered = float(area[depth > 0].sum() / area.sum())
        return np.bincount(index, rate, c.compartments), covered

    def discharge(self, dt: float) -> None:
        """Remove product to hold the bed mass at its setpoint.

        Bed material leaves through an opening in the side wall, which passes
        only so much and nothing once the bed surface is below it. The
        classifying outlet blows fines back and takes only coarse particles.
        The screen-mill cycle withdraws unclassified bed material, keeps the
        fraction between the screens as product, returns the fines and returns
        the oversize milled.

        Parameters
        ----------
        dt : float
            Step length (s).
        """
        c = self.case
        solids = self.solids
        excess = solids - c.bed_mass
        if excess <= 0:
            return
        capacity = c.max_discharge / HOUR * dt
        cycle = c.discharge == "screen-mill"
        selected = self.between if cycle else self.cut
        removable = float((selected * self.count) @ self.m)
        if removable <= 0:
            return
        passing, _ = self.outlet(self.flow(self.temperature))
        opening = float(passing.sum()) * dt / solids
        wanted = min(excess / removable, capacity / (solids if cycle else removable), 1.0)
        share = min(wanted, opening)
        self.throttled = opening < wanted
        if share <= 0:
            return
        product = share * selected * self.count
        oversize = share * self.over * self.count
        self.count -= product
        if cycle:
            mass = float(oversize @ self.m)
            self.count += mass * self.milled - oversize
            self.totals["milled"] += mass
            self.totals["recycled"] += share * solids - float(product @ self.m)
        self.product_count += product
        mass = float(product @ self.m)
        # Product carries the water and heat of the compartments in front of the
        # opening. Solids from all heights refill them, so every compartment gives
        # up the same share of its water and heat.
        taken = np.minimum(passing / passing.sum() * mass * c.compartments / solids, 1)
        water = self.water * float(taken @ self.water) / max(float(self.water.sum()), 1e-300)
        heat = self.energy * float(taken @ self.energy) / float(self.energy.sum())
        self.water -= water
        self.energy -= heat
        self.totals["product"] += mass
        self.totals["product_water"] += float(water.sum())
        self.totals["product_heat"] += float(heat.sum())

    def withdraw(self, mass: float, top: bool) -> tuple[Array, float, float]:
        """Take unclassified bed material (kg) from the top or the bottom of the bed.

        Returns particle numbers by class, water and heat. The material carries
        the water and heat of the compartment it leaves. Solids from all heights
        refill it, so every compartment gives up the same share.

        Parameters
        ----------
        mass : float
            Dry solids to take (kg).
        top : bool
            Take from the highest compartment, else from the lowest.

        Returns
        -------
        count : ndarray
            Particle number per size class.
        water : float
            Water taken with them (kg).
        heat : float
            Enthalpy taken with them (J).
        """
        solids = self.solids
        count = self.count * mass / solids
        k = -1 if top else 0
        part = min(mass * self.case.compartments / solids, 1)
        water, heat = part * float(self.water[k]), part * float(self.energy[k])
        self.water *= 1 - water / max(float(self.water.sum()), 1e-300)
        self.energy *= 1 - heat / float(self.energy.sum())
        self.count = self.count - count
        self.totals["moved"] -= mass
        self.totals["moved_water"] -= water
        self.totals["moved_heat"] -= heat
        return count, water, heat

    def receive(self, count: Array, water: float, heat: float) -> None:
        """Add particles with their water and heat, spread over the bed height.

        Parameters
        ----------
        count : ndarray
            Particle number per size class.
        water : float
            Water on the particles (kg).
        heat : float
            Enthalpy of the particles and their water (J).
        """
        n = self.case.compartments
        self.count = self.count + count
        self.water += water / n
        self.energy += heat / n
        self.totals["moved"] += float(count @ self.m)
        self.totals["moved_water"] += water
        self.totals["moved_heat"] += heat

    def substep(self, dt: float, event: BedStep | None = None) -> None:
        """Advance drying, growth, nuclei supply and discharge by one step.

        Parameters
        ----------
        dt : float
            Step length (s).
        event : BedStep, optional
            Accepted implicit steps for the reverse sweep.
        """
        self.dry(dt, event.steps if event else None)
        deposit = (1 - self.dust + self.stuck * self.dust) * self.spray_solids
        first, g1, _ = self.grow(self.count, deposit)
        second, g2, _ = self.grow(self.count + dt * first, deposit)
        self.count = self.count + dt / 2 * (first + second)
        self.growth_rate = (g1 + g2) / 2
        self.layer += self.growth_rate * dt / 2
        born = ((self.kept - self.stuck) * self.dust * self.spray_solids + self.seed_feed) * dt
        self.totals["dust_lost"] += (1 - self.kept) * self.dust * self.spray_solids * dt
        self.count += born * self.nuclei
        self.totals["sprayed"] += self.spray_solids * dt
        self.totals["seeds"] += self.seed_feed * dt
        if self.discharging:
            if event:
                event.grown = self.snapshot()
            self.discharge(dt)
        self.time += dt
        self.steps += 1

    def advance(
        self, until: float, record: Callable[[BedStep], None] | None = None, index: int = 0
    ) -> None:
        """Integrate to a time in s with growth steps below the CFL limit.

        Parameters
        ----------
        until : float
            End time (s).
        record : callable, optional
            Receive each accepted split step during replay.
        index : int, optional
            Chamber index in the train.
        """
        while until - self.time > 1e-9:
            deposit = (1 - self.dust + self.stuck * self.dust) * self.spray_solids
            pace = self.grow(self.count, deposit)[2]
            dt = until - self.time
            if pace > 0:
                dt /= ceil(dt * pace / CFL)
            if record is None:
                self.substep(dt)
            else:
                event = BedStep(index, self.snapshot(), dt, [])
                self.substep(dt, event)
                record(event)

    def quantile(self, count: Array, q: float) -> float | None:
        """Diameter (µm) below which a mass share q lies.

        Parameters
        ----------
        count : ndarray
            Particle number per size class.
        q : float
            Mass share between 0 and 1.

        Returns
        -------
        float or None
            Diameter (µm), or None if there are no particles.
        """
        cumulative = np.concatenate(([0.0], np.cumsum(count * self.m)))
        if cumulative[-1] <= 0:
            return None
        return float(np.interp(q, cumulative / cumulative[-1], self.edges) * 1e6)

    def density(self, count: Array) -> list[float] | None:
        """Mass density distribution q3 (1/µm).

        Parameters
        ----------
        count : ndarray
            Particle number per size class.

        Returns
        -------
        list of float or None
            Value of q3 in each class, or None if there are no particles.
        """
        mass = count * self.m
        total = mass.sum()
        return (mass / (total * self.width * 1e6)).tolist() if total > 0 else None

    def report(self) -> dict[str, Any]:
        """Return the current state of the bed, its flows, balance errors and warnings.

        Product, recycle and milled rates are means since the previous report, which
        this call replaces.

        Returns
        -------
        dict
            One snapshot of JSON data.
        """
        c, totals = self.case, self.totals
        solids, surface, temp = self.solids, self.surface, self.temperature
        gas = self.flow(temp)
        n = c.compartments
        spread, passing, spray = self.deposition(gas)
        levels = self.temperatures
        rates, _, wet, gas_temp, vapour = self.sweep(self.water, levels, surface, gas)
        wetting = float(wet.mean())
        # Drops that miss the particles dry in the air above the bed.
        dust = 1 - (1 - c.overspray) * float(spread.sum())
        lost = self.spray_water * dust
        rate = float(rates.sum()) + lost
        humidity = float(vapour[-1]) + lost / self.air
        gas_out = (
            self.air * (CA + CV * vapour[-1]) * gas_temp[-1]
            + lost * (CL * c.spray_temp - LATENT)
        ) / (self.air * (CA + CV * humidity))
        ar = archimedes(self.d, c.particle_density, gas["rho"], gas["mu"])
        settling = terminal(ar) * gas["mu"] / (gas["rho"] * self.d)
        carried = float((self.count * self.m)[settling < gas["speed"]].sum()) / solids

        before, since, _ = self.last
        span = (self.time - since) / HOUR
        per_hour = {
            k: (totals[k] - before[k]) / span if span > 0 else 0.0
            for k in ("product", "recycled", "milled")
        }
        product = self.product_count - self.last[2]
        self.last = dict(totals), self.time, self.product_count.copy()

        warnings = []
        if gas["speed"] < gas["minimum"]:
            warnings.append("Gas velocity is below minimum fluidization")
        if carried > 0.01:
            warnings.append(f"Gas velocity can carry out {carried:.0%} of the bed mass")
        if gas["height"] > c.height:
            warnings.append("The expanded bed is taller than the vessel")
        elif c.nozzle == "top" and c.spray > 0 and gas["height"] > c.nozzle_height:
            warnings.append("The bed surface is above the top-spray nozzle")
        if wetting >= 1:
            warnings.append("Bed surface is fully wetted. Spray exceeds the drying capacity")
        elif wet.max() >= 1:
            warnings.append(
                "The spray zone is fully wetted. Particles there may stick together"
            )
        if passing > 0.02:
            warnings.append(
                f"{passing:.0%} of the spray passes through the bed and leaves as dust"
            )
        if self.count[-1] * self.m[-1] > 1e-4 * solids:
            warnings.append("Particles reached the largest size class. Raise max_diameter")
        passed, covered = self.outlet(gas)
        if self.discharging and covered == 0:
            warnings.append("The bed surface is below the outlet. Nothing leaves")
        elif self.discharging and self.throttled:
            warnings.append("The outlet opening limits the discharge. The bed grows")
        elif self.discharging and solids > 1.05 * c.bed_mass:
            warnings.append(
                "Bed mass is above its setpoint. Too little material in product range"
            )

        scale = self.start["solids"] + totals["sprayed"] + totals["seeds"]
        energy_in = self.start["energy"] + totals["feed_heat"] + totals["gas_heat"]
        errors = {
            "solids": (
                solids + totals["product"] + totals["dust_lost"] - totals["moved"] - scale
            )
            / scale,
            "water": (
                self.water.sum()
                + totals["evaporated"]
                + totals["product_water"]
                + totals["lost_water"]
                - totals["moved_water"]
                - totals["water_in"]
            )
            / max(totals["water_in"], abs(totals["moved_water"]), 1e-12),
            "energy": (
                self.energy.sum()
                + totals["wall_heat"]
                + totals["product_heat"]
                - totals["moved_heat"]
                - energy_in
            )
            / max(abs(energy_in), abs(totals["gas_heat"]), 1.0),
        }
        record = {
            "time": self.time / HOUR,
            "step": self.steps,
            "bed_mass": solids,
            "particles": float(self.count.sum()),
            "surface": surface,
            "d32": self.sauter * 1e6,
            "d10": self.quantile(self.count, 0.1),
            "d50": self.quantile(self.count, 0.5),
            "d90": self.quantile(self.count, 0.9),
            "growth": self.growth_rate * 1e6 * HOUR,
            "layer": self.layer * 1e6,
            "sprayed": totals["sprayed"],
            "product": totals["product"],
            "product_rate": per_hour["product"],
            "product_d50": self.quantile(product, 0.5),
            "recycle_rate": per_hour["recycled"],
            "milled_rate": per_hour["milled"],
            "bed_temp": temp,
            "outlet_temp": gas_out,
            "outlet_humidity": humidity,
            "outlet_rh": float(relative_humidity(gas_out, humidity)),
            "wetting": wetting,
            "wetting_max": float(wet.max()),
            "moisture": float(self.water.sum()) / solids,
            "spray_dust": dust,
            "dust_lost": totals["dust_lost"],
            "dust_rate": dust * self.spray_solids * HOUR,
            "spray_passing": passing,
            "spray_reach": 3 / spray["decay"],
            "spray_start": spray["start"],
            "profile": {
                "height": ((np.arange(n) + 0.5) * gas["height"] / n).tolist(),
                "spray": ((1 - c.overspray) * spread).tolist(),
                "wetting": wet.tolist(),
                "solid_temp": levels.tolist(),
                "gas_temp": gas_temp.tolist(),
                "gas_humidity": vapour.tolist(),
            },
            "evaporation": rate * HOUR,
            "velocity": gas["speed"],
            "minimum_fluidization": gas["minimum"],
            "voidage": gas["voidage"],
            "bed_height": gas["height"],
            "pressure_drop": solids * GRAVITY / self.section,
            "freeboard": c.height - gas["height"],
            "outlet_capacity": float(passed.sum()) * HOUR,
            "outlet_covered": covered,
            "carried": carried,
            "errors": errors,
            "warnings": warnings,
            "q3": self.density(self.count),
            "product_q3": self.density(product),
        }
        return {k: float(v) if isinstance(v, np.floating) else v for k, v in record.items()}

    def frames(self) -> Iterator[dict[str, Any]]:
        """Yield the initial state and one snapshot per reporting interval.

        Yields
        ------
        dict
            The record of report().
        """
        c = self.case
        yield self.report()
        count = ceil(c.duration / c.interval - 1e-9)
        for i in range(1, count + 1):
            self.advance(min(i * c.interval, c.duration) * HOUR)
            yield self.report()

    def grid(self) -> dict[str, list[float]]:
        """Return the size grid.

        Returns
        -------
        dict
            Class diameters, edges and widths (µm).
        """
        return {
            "diameters": (self.d * 1e6).tolist(),
            "edges": (self.edges * 1e6).tolist(),
            "widths": (self.width * 1e6).tolist(),
        }
