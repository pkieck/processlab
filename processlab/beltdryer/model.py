"""Steady through-circulation belt dryer: a bed slice rides the belt while air crosses it.

The bed is split into layers over its height and size classes within each
layer. Every class in every layer has its own moisture and temperature. The
air passes the layers in turn and sees all classes of a layer at once.
"""

from collections.abc import Iterator
from math import log
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from ..gas import (
    CA,
    CL,
    CV,
    GRAVITY,
    LATENT,
    PRANDTL,
    SCHMIDT,
    density,
    gas_enthalpy,
    relative_humidity,
    saturation_humidity,
    viscosity,
)
from .case import Case, Zone
from .economics import economics
from .physics import FloatArray, packed_transfer

TAIL = 0.005  # mass share cut from each end of an analytic size distribution
CEILING = 0.9  # equilibrium moisture never exceeds this share of the critical moisture
SOFT = 0.02
FINE = 4  # gas history samples per reporting interval
RTOL, ATOL = 1e-4, 1e-6
FOG = 1.05  # relative humidity of the exhaust above which a warning is raised
LOOP = 1e-5  # tolerance of the zone inlet humidities, kg/kg, absolute
HUMID = 1e-4  # and relative to the humidity itself
FLOW = 5e-3  # tolerance of the local air flux relative to the zone mean
SWEEPS = 30
SWELL = 1.5  # moisture, relative to the feed, above which particles stop swelling


def size_classes(case: Case) -> tuple[FloatArray, FloatArray]:
    """Class diameters (m) and mass shares.

    Parameters
    ----------
    case : Case
        Dryer case with its size distribution.

    Returns
    -------
    diameters : numpy.ndarray
        Class diameters in ascending order, m.
    shares : numpy.ndarray
        Mass share of each class, summing to one.
    """
    if case.distribution == "table":
        rows = sorted((d, share) for d, share in case.sizes if share > 0)
        d, share = map(np.array, zip(*rows, strict=True))
        return d * 1e-6, share / share.sum()
    if case.distribution == "lognormal":
        sigma = log(case.spread)

        def passing(d: FloatArray) -> FloatArray:
            return ndtr(np.log(d / case.median) / sigma)

        ends = case.median * np.exp(sigma * ndtri([TAIL, 1 - TAIL]))
    else:
        n = case.uniformity

        def passing(d: FloatArray) -> FloatArray:
            return -np.expm1(-((d / case.median) ** n))

        ends = case.median * (-np.log1p(-np.array([TAIL, 1 - TAIL]))) ** (1 / n)
    if case.classes == 1:
        return np.array([case.median * 1e-6]), np.ones(1)
    edges = np.geomspace(ends[0], ends[1], case.classes + 1)
    share = np.diff(passing(edges))
    return np.sqrt(edges[:-1] * edges[1:]) * 1e-6, share / share.sum()


def distribute(
    linear: FloatArray, quadratic: FloatArray, target: float
) -> tuple[float, FloatArray]:
    """Plenum pressure and local air flux for a mean flux, with Δp = linear G + quadratic G².

    Every position along a zone sees the same pressure difference between the
    plenum below and the hood above, so the air favours the places where the
    bed resists least. Positions are evenly spaced.

    Parameters
    ----------
    linear : numpy.ndarray
        Linear resistance coefficient at each position, Pa per kg/(m² s).
    quadratic : numpy.ndarray
        Quadratic resistance coefficient at each position, Pa per (kg/(m² s))².
    target : float
        Mean dry air flux, kg/(m² s).

    Returns
    -------
    pressure : float
        Pressure difference shared by all positions, Pa.
    flux : numpy.ndarray
        Dry air flux at each position, kg/(m² s).
    """

    def flux(pressure: float) -> FloatArray:
        return 2 * pressure / (linear + np.sqrt(linear**2 + 4 * quadratic * pressure))

    def miss(pressure: float) -> float:
        local = flux(pressure)
        return (local[:-1] + local[1:]).sum() / (2 * (len(local) - 1)) - target

    low = high = linear.mean() * target + quadratic.mean() * target**2
    while miss(low) > 0:
        low /= 2
    while miss(high) < 0:
        high *= 2
    pressure = low if low == high else brentq(miss, low, high, rtol=1e-12)
    return pressure, flux(pressure)


def mean_factor(units: FloatArray) -> FloatArray:
    """Mean over outlet driving force for exponential approach: (1 - exp(-N)) / N.

    Parameters
    ----------
    units : numpy.ndarray
        Number of transfer units N.

    Returns
    -------
    numpy.ndarray
        The factor, one where N is close to zero.
    """
    small = units < 1e-8
    safe = np.where(small, 1.0, units)
    return np.where(small, 1.0, -np.expm1(-safe) / safe)


class Belt:
    """Forward model of one case.

    Parameters
    ----------
    case : Case
        Validated dryer case.
    """

    def __init__(self, case: Case) -> None:
        c = self.case = case
        d, self.share = size_classes(c)
        self.d = d[:, None]  # classes along the first axis, batch along the second
        self.sauter = 1 / (self.share / d).sum()
        self.belt_speed = c.speed / 60
        self.height = c.bed_height
        # Dry solids (kg) and surface (m²) per m² of belt, by class within one layer.
        self.mass = (c.bulk_density * self.height / c.layers * self.share)[:, None]
        self.area = self.mass * 6 / (c.particle_density * self.d)
        self.stations = self.allocate()
        self.marches = 0

    def volume(self, x: FloatArray) -> FloatArray:
        """Particle volume relative to the feed. It falls linearly with moisture.

        Parameters
        ----------
        x : numpy.ndarray
            Water loading of the particles, kg/kg dry.

        Returns
        -------
        numpy.ndarray
            Volume ratio, shaped like `x`.
        """
        c = self.case
        return 1 - c.shrinkage * (1 - np.clip(x / c.moisture, 0, SWELL))

    def resistance(
        self, x: FloatArray, gas_temp: float | FloatArray, humidity: float | FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Ergun coefficients of one layer, so that Δp = linear G + quadratic G².

        G is the dry air flux. The Sauter diameter and the layer height follow the
        shrinking particles. The voidage stays.

        Parameters
        ----------
        x : numpy.ndarray
            Water loading by class and batch entry, kg/kg dry.
        gas_temp : float or numpy.ndarray
            Gas temperature, °C.
        humidity : float or numpy.ndarray
            Gas humidity, kg/kg dry air.

        Returns
        -------
        linear : numpy.ndarray
            Linear coefficient, Pa per kg/(m² s).
        quadratic : numpy.ndarray
            Quadratic coefficient, Pa per (kg/(m² s))².
        """
        c = self.case
        volume = self.share[:, None] * self.volume(x)
        sauter = volume.sum(0) / (volume / (self.d * self.volume(x) ** (1 / 3))).sum(0)
        height = self.height / c.layers * volume.sum(0)
        solid, rho = 1 - c.voidage, density(gas_temp, humidity)  # type: ignore[type-var]  # float or array
        linear = 150 * viscosity(gas_temp) * solid**2 / (c.voidage**3 * sauter**2)  # type: ignore[type-var]  # float or array
        quadratic = 1.75 * solid / (c.voidage**3 * sauter) * (1 + humidity)
        return linear * (1 + humidity) / rho * height, quadratic * (1 + humidity) / rho * height

    def allocate(self) -> list[int]:
        """Allocate the reporting intervals per zone, in proportion to length.

        Returns
        -------
        list of int
            At least one interval for each zone.
        """
        c = self.case
        return [max(1, round(c.stations * z.length / c.length)) for z in c.zones]

    def exchange(
        self,
        x: FloatArray,
        t: FloatArray,
        gas_temp: float | FloatArray,
        humidity: float | FloatArray,
        flux: float | FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """One layer: rates of change of class moisture and temperature, and the gas leaving.

        Within the layer the gas approaches the humidity and temperature at
        which it would be in balance with the solids exponentially. The
        transfer to each class uses the mean gas state, so the sum over classes
        equals the change in the gas exactly.

        Parameters
        ----------
        x : numpy.ndarray
            Water loading by class (first axis) and batch entry, kg/kg dry.
        t : numpy.ndarray
            Solids temperature, shaped like `x`, °C.
        gas_temp : float or numpy.ndarray
            Temperature of the gas entering the layer, °C.
        humidity : float or numpy.ndarray
            Humidity of the gas entering the layer, kg/kg dry air.
        flux : float or numpy.ndarray
            Dry air flux, kg/(m² s).

        Returns
        -------
        dx : numpy.ndarray
            Rate of change of the water loading, kg/(kg s).
        dt : numpy.ndarray
            Rate of change of the solids temperature, K/s.
        gas_temp : numpy.ndarray
            Temperature of the gas leaving, °C.
        humidity : numpy.ndarray
            Humidity of the gas leaving, kg/kg dry air.
        """
        c = self.case
        d, area = self.d, self.area
        if c.shrinkage:
            # The number of particles stays, so the surface follows the diameter squared.
            scale = self.volume(x) ** (1 / 3)
            d, area = d * scale, area * scale**2
        mu, rho = viscosity(gas_temp), density(gas_temp, humidity)  # type: ignore[type-var]  # float or array
        speed = flux * (1 + humidity) / rho
        reynolds = rho * speed * d / mu
        sherwood = packed_transfer(reynolds, c.voidage, SCHMIDT)
        nusselt = packed_transfer(reynolds, c.voidage, PRANDTL)
        vapour = sherwood * mu / (SCHMIDT * d) * area
        heat = nusselt * CA * mu / (PRANDTL * d) * area

        surface = saturation_humidity(t)
        # Stefan flow, ln(1 + B) with B = (Ys - Y) / (1 + Y), as a factor on the
        # linear driving force Ys - Y. It uses the humidity entering the layer.
        blowing = (surface - humidity) / (1 + humidity)
        small = np.abs(blowing) < 1e-6
        blowing = np.where(small, 1.0, blowing)
        vapour = vapour * np.where(small, 1.0, np.log1p(blowing) / blowing) / (1 + humidity)

        # Normalized drying curve. Solids below equilibrium moisture do not take
        # water back up. Within SOFT of equilibrium the curve is rounded off so
        # that its slope is continuous there.
        balance = min(c.equilibrium_moisture, CEILING * c.critical_moisture)
        free = np.maximum(x - balance, 0)
        eta = np.minimum(free / (c.critical_moisture - balance), 1)
        curve = (eta * eta / (eta + SOFT) * (1 + SOFT)) ** c.exponent
        if c.diffusivity:
            # Linear driving force for diffusion in a sphere, 60 D / d² (Glueckauf),
            # as a cap on the film rate. The film rate assumes a driving force of
            # at least a tenth of the surface humidity to stay finite near saturation.
            inner = 60 * c.diffusivity / d**2 * free * self.mass
            film = vapour * np.maximum(surface - humidity, 0.1 * surface)
            curve = np.minimum(curve, inner / film)
        # The same factor applies to condensation: wet solids take condensate, dry ones hardly.
        vapour = vapour * curve

        total = vapour.sum(0)
        level = (vapour * surface).sum(0) / np.maximum(total, 1e-300)
        mean = level + (humidity - level) * mean_factor(total / flux)
        evaporation = vapour * (surface - mean)

        total = heat.sum(0)
        level = (heat * t).sum(0) / total
        mean = level + (gas_temp - level) * mean_factor(total / (flux * (CA + CV * humidity)))
        heating = heat * (mean - t)

        dx = -evaporation / self.mass
        dt = (heating - evaporation * (LATENT + (CV - CL) * t)) / (
            self.mass * (c.heat_capacity + CL * x)
        )
        out = humidity + evaporation.sum(0) / flux
        enthalpy = (
            gas_enthalpy(gas_temp, humidity)  # type: ignore[type-var]  # float or array
            + ((evaporation * (LATENT + CV * t)).sum(0) - heating.sum(0)) / flux
        )
        return dx, dt, (enthalpy - LATENT * out) / (CA + CV * out), out

    def inventory(self, x: FloatArray, t: FloatArray) -> tuple[float, float]:
        """Water (kg) and enthalpy (J) of the solids per m² of belt.

        Parameters
        ----------
        x : numpy.ndarray
            Water loading by layer and class, kg/kg dry.
        t : numpy.ndarray
            Solids temperature by layer and class, °C.

        Returns
        -------
        water : float
            Water, kg/m².
        enthalpy : float
            Enthalpy, J/m².
        """
        c = self.case
        mass = self.mass[:, 0]
        return (mass * x).sum(), (mass * (c.heat_capacity + CL * x) * t).sum()

    def turn(self, x: FloatArray, t: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Mix the bed over its height, class by class, conserving water and enthalpy.

        Parameters
        ----------
        x : numpy.ndarray
            Water loading by layer and class, kg/kg dry.
        t : numpy.ndarray
            Solids temperature by layer and class, °C.

        Returns
        -------
        x : numpy.ndarray
            Mixed water loading, the same in every layer.
        t : numpy.ndarray
            Mixed temperature, the same in every layer, °C.
        """
        heat = self.case.heat_capacity + CL * x
        mixed = np.broadcast_to(x.mean(0), x.shape).copy()
        return mixed, np.broadcast_to((heat * t).sum(0) / heat.sum(0), t.shape).copy()

    def march(
        self,
        zone: Zone,
        count: int,
        x: FloatArray,
        t: FloatArray,
        humidity: float,
        flux: FloatArray,
    ) -> dict[str, Any]:
        """Carry the bed through one zone with a given inlet humidity and air flux.

        flux is the dry air flux at each of the count * FINE + 1 sample times.
        Air only carries information downstream, so the layers are integrated
        one at a time in the order the air meets them. Each layer sees the
        history of the gas leaving the layer before it, sampled FINE times per
        reporting interval and interpolated monotonically in between.

        Parameters
        ----------
        zone : Zone
            Zone to march through.
        count : int
            Reporting intervals in the zone.
        x : numpy.ndarray
            Water loading entering, by layer and class, kg/kg dry.
        t : numpy.ndarray
            Solids temperature entering, by layer and class, °C.
        humidity : float
            Inlet air humidity, kg/kg dry air.
        flux : numpy.ndarray
            Dry air flux at the sample times, kg/(m² s).

        Returns
        -------
        dict
            Zone solution: solids states and gas at the stations, pressure drops,
            resistance coefficients, dry air (kg/s per m of belt width), exhaust
            humidity and exhaust enthalpy (J/kg dry air).

        Raises
        ------
        ArithmeticError
            If the integration of a layer fails.
        """
        c = self.case
        self.marches += 1
        classes = len(self.share)
        duration = zone.length / self.belt_speed
        times = np.linspace(0, duration, count * FINE + 1)
        gas_temp = np.full(times.shape, float(zone.air_temp))
        gas_humidity = np.full(times.shape, float(humidity))
        states = np.empty((count + 1, 2, c.layers, classes))
        gas = np.empty((count + 1, 2, c.layers))
        drops = np.empty((count + 1, c.layers))
        linear = np.zeros(times.shape)

        def belt() -> FloatArray:
            return c.belt_loss / 2 * (1 + gas_humidity) ** 2 / density(gas_temp, gas_humidity)

        up = zone.direction == "up"
        quadratic = belt() if up else np.zeros(times.shape)
        order = range(c.layers)
        for j in order if up else reversed(order):
            history = PchipInterpolator(times, np.stack([gas_temp, gas_humidity, flux], 1))

            def fun(
                time: float, y: FloatArray, history: PchipInterpolator = history
            ) -> FloatArray:
                state = y.reshape(2, classes, -1)
                dx, dt, _, _ = self.exchange(state[0], state[1], *history(time))
                return np.concatenate([dx, dt]).reshape(y.shape)

            solution = solve_ivp(
                fun, (0, duration), np.concatenate([x[j], t[j]]), method="BDF", vectorized=True,
                t_eval=times, rtol=RTOL, atol=ATOL,
            )  # fmt: skip
            if not solution.success:
                raise ArithmeticError(f"{zone.name}: {solution.message}")
            state = solution.y.reshape(2, classes, -1)
            _, _, leaving, humid = self.exchange(
                state[0], state[1], gas_temp, gas_humidity, flux
            )
            first, second = self.resistance(
                state[0], (gas_temp + leaving) / 2, (gas_humidity + humid) / 2
            )
            linear += first
            quadratic += second
            drops[:, j] = (first * flux + second * flux**2)[::FINE]
            gas_temp, gas_humidity = leaving, humid
            states[:, :, j] = state[..., ::FINE].transpose(2, 0, 1)
            gas[:, 0, j], gas[:, 1, j] = gas_temp[::FINE], gas_humidity[::FINE]
        if not up:
            quadratic += belt()
        water0, heat0 = self.inventory(*states[0])
        water1, heat1 = self.inventory(*states[-1])
        # kg dry air/s per m of belt width
        air = self.belt_speed * duration * (flux[:-1] + flux[1:]).sum() / (2 * (len(flux) - 1))
        return {
            "humidity": humidity,
            "flux": flux,
            "states": states,
            "gas": gas,
            "drops": drops,
            "linear": linear,
            "quadratic": quadratic,
            "air": air,
            "exhaust": humidity + self.belt_speed * (water0 - water1) / air,
            "enthalpy": gas_enthalpy(zone.air_temp, humidity)
            + self.belt_speed * (heat0 - heat1) / air,
        }

    def wiring(self) -> FloatArray:
        """Share of each zone's inlet air (rows) taken from each zone's exhaust (columns).

        Returns
        -------
        numpy.ndarray
            Square matrix of shares.

        Raises
        ------
        ValueError
            If a closed air loop has no fresh air.
        """
        zones = self.case.zones
        names = [z.name for z in zones]
        share = np.diag([float(z.recirculation) for z in zones])
        for i, zone in enumerate(zones):
            for source, part in zone.supply.items():
                share[i, names.index(source)] = part
        if np.linalg.cond(np.eye(len(zones)) - share) > 1e8:
            raise ValueError("The air wiring has a closed loop without fresh air")
        return share

    def blocks(self, share: FloatArray) -> list[tuple[int, int]]:
        """Find the runs of zones to solve together, as (first, last) in belt order.

        Solids carry information down the belt and exhaust led to a later zone
        does the same, so neither closes a loop. Exhaust led back to an earlier
        zone ties every zone in between into one block. All other zones are
        blocks of their own, solved once the zones before them are final.

        Parameters
        ----------
        share : numpy.ndarray
            Air wiring matrix from `wiring`.

        Returns
        -------
        list of tuple of int
            First and last zone index of each block.
        """
        n = len(share)
        reach = [max([k for k in range(i, n) if share[i, k]], default=i) for i in range(n)]
        blocks, first = [], 0
        while first < n:
            last = reach[first]
            i = first
            while i < last:
                i += 1
                last = max(last, reach[i])
            blocks.append((first, last))
            first = last + 1
        return blocks

    def solve(
        self,
        *,
        loop: float = LOOP,
        humid: float = HUMID,
        flow: float = FLOW,
        sweeps: int = SWEEPS,
    ) -> tuple[FloatArray, list[dict[str, Any]], FloatArray]:
        """March the zones until the air network and the air distribution are consistent.

        Within a block the exhausts feed inlets against the direction of the
        belt, so the inlet humidities depend on each other. The loop is torn at
        the evaporation of each zone, which hardly depends on its inlet
        humidity. With the evaporation known the humidities of the block follow
        from one linear system, exactly, for any wiring. Each sweep marches the
        zones of the block in belt order, updates the evaporation and its
        sensitivity to the inlet humidity (by secant), and solves the network
        again. Zones whose inputs did not change are not marched again. The
        local air flux of each zone is updated in the same sweeps from the flow
        resistance of the bed found in the last march.

        Parameters
        ----------
        loop : float
            Absolute tolerance of the zone inlet humidities, kg/kg.
        humid : float
            Tolerance of the inlet humidities relative to the humidity.
        flow : float
            Tolerance of the local air flux relative to the zone mean.
        sweeps : int
            Largest number of sweeps over a block.

        Returns
        -------
        share : numpy.ndarray
            Air wiring matrix.
        runs : list of dict
            Result of `march` for each zone.
        pressure : numpy.ndarray
            Plenum pressure difference of each zone, Pa.

        Raises
        ------
        ArithmeticError
            If the air network does not converge or an integration fails.
        ValueError
            If more air is drawn from a zone than it gives off.
        """
        c = self.case
        zones, n = c.zones, len(c.zones)
        share = self.wiring()
        fresh = 1 - share.sum(1)
        humidity = np.full(n, float(c.ambient_humidity))
        gain, exhaust = np.zeros(n), np.zeros(n)
        runs: list[Any] = [None] * n
        flux: list[Any] = [None] * n
        pressure = np.zeros(n)
        shape = (c.layers, len(self.share))
        entry = np.full(shape, float(c.moisture)), np.full(shape, float(c.feed_temp))

        def target(i: int) -> float:
            return (
                zones[i].velocity * density(zones[i].air_temp, humidity[i]) / (1 + humidity[i])
            )

        for first, last in self.blocks(share):
            block = slice(first, last + 1)
            inside = share[block, block]
            # Fresh air and the exhaust of zones that are already final.
            base = fresh[block] * c.ambient_humidity + share[block, :first] @ exhaust[:first]
            before = None
            for _ in range(sweeps):
                x, t = entry
                changed = False
                for i in range(first, last + 1):
                    zone, count = zones[i], self.stations[i]
                    if zone.turn:
                        x, t = self.turn(x, t)
                    if flux[i] is None:
                        flux[i] = np.full(count * FINE + 1, target(i))
                    run = runs[i]
                    changed = (
                        changed
                        or run is None
                        or abs(run["humidity"] - humidity[i]) > loop / 100
                        or np.abs(run["flux"] - flux[i]).max() > flow / 20 * target(i)
                    )
                    if changed:
                        run = runs[i] = self.march(zone, count, x, t, humidity[i], flux[i])
                    x, t = run["states"][-1]

                now = humidity[block]
                air = np.array([run["air"] for run in runs[block]])
                exhaust[block] = [run["exhaust"] for run in runs[block]]
                evaporation = air * (exhaust[block] - now)
                if before is not None:
                    # More humid inlet air takes up less water, at most all of the
                    # change. A secant that says otherwise carries the change of the
                    # air distribution or of the solids arriving, and is ignored.
                    step = now - before[0]
                    slope = (evaporation - before[1]) / np.where(step == 0, 1, step)
                    valid = (np.abs(step) > loop / 10) & (slope < 0) & (slope > -air)
                    gain[block][valid] = slope[valid]
                before = now.copy(), evaporation
                # Exhaust of zone k: Yk + (Ek + gk (Yk_new - Yk)) / airk.
                slopes = gain[block]
                mixed = np.linalg.solve(
                    np.eye(len(now)) - inside * (1 + slopes / air),
                    base + inside @ ((evaporation - slopes * now) / air),
                )
                moved = np.abs(mixed - now) / (loop + humid * now)
                shift = 0
                for i in range(first, last + 1):
                    goal = target(i)
                    pressure[i], local = distribute(
                        runs[i]["linear"], runs[i]["quadratic"], goal
                    )
                    shift = max(shift, np.abs(local - runs[i]["flux"]).max() / goal)
                    flux[i] = local
                if moved.max() < 1 and shift < flow:
                    break
                humidity[block] = mixed
            else:
                raise ArithmeticError(
                    f"The air network did not converge from {zones[first].name} "
                    f"to {zones[last].name}"
                )
            entry = x, t

        air = np.array([run["air"] for run in runs])
        drawn = share.T @ air
        for zone, taken, given in zip(zones, drawn, air, strict=True):
            if taken > given * (1 + 1e-6):
                raise ValueError(
                    f"{zone.name} gives off {given * c.width * 3600:.0f} kg/h of exhaust but "
                    f"{taken * c.width * 3600:.0f} kg/h is drawn from it. Lower the shares"
                )
        return share, runs, pressure

    def frame(
        self,
        x_position: float,
        index: int,
        zone: Zone,
        run: dict[str, Any],
        pressure: float,
        i: int,
    ) -> dict[str, Any]:
        """Report the bed and air at one station.

        Parameters
        ----------
        x_position : float
            Position along the belt, m.
        index : int
            Zone index.
        zone : Zone
            Zone at that index.
        run : dict
            Result of `march` for the zone.
        pressure : float
            Plenum pressure difference of the zone, Pa.
        i : int
            Station index within the zone.

        Returns
        -------
        dict
            JSON-ready record with mean values and profiles over layers and classes.
        """
        c = self.case
        share = self.share
        (x, t), (gas_temp, gas_humidity) = run["states"][i], run["gas"][i]
        humidity, flux, drops = run["humidity"], run["flux"][i * FINE], run["drops"][i]
        up = zone.direction == "up"
        last = -1 if up else 0
        heat = share * (c.heat_capacity + CL * x)
        local = flux * (gas_humidity[last] - humidity)
        # Pressure above the outlet side of the bed, at the middle of each layer.
        after = np.cumsum(drops[::-1])[::-1] - drops if up else np.cumsum(drops) - drops
        bed = float(drops.sum())
        return {
            "x": x_position,
            "time": x_position / self.belt_speed / 60,
            "zone": index,
            "moisture": float((x @ share).mean()),
            "temperature": float((heat * t).sum() / heat.sum()),
            "exhaust_temp": float(gas_temp[last]),
            "exhaust_humidity": float(gas_humidity[last]),
            "exhaust_rh": float(relative_humidity(gas_temp[last], gas_humidity[last])),
            "drying_rate": float(local) * 3600,
            "above_target": float(((x > c.target_moisture) @ share).mean()),
            "velocity": float(flux * (1 + humidity) / density(zone.air_temp, humidity)),
            "bed_drop": bed,
            "belt_drop": float(pressure) - bed,
            "bed_height": float(self.height * (self.volume(x) @ share).mean()),
            "by_class": x.mean(0).tolist(),
            "fields": {
                "moisture": (x @ share).tolist(),
                "solid_temp": ((heat * t).sum(1) / heat.sum(1)).tolist(),
                "gas_temp": gas_temp.tolist(),
                "gas_humidity": gas_humidity.tolist(),
                "gas_rh": relative_humidity(gas_temp, gas_humidity).tolist(),
                "pressure": (after + drops / 2 + (0 if up else float(pressure) - bed)).tolist(),
            },
            "class_moisture": x.tolist(),
            "class_temp": t.tolist(),
        }

    def records(self) -> Iterator[dict[str, Any]]:
        """Yield one frame per station along the belt, then a summary.

        Yields
        ------
        dict
            A frame from `frame`, and last ``{"summary": ...}``.
        """
        c = self.case
        share, runs, pressures = self.solve()
        start = 0.0
        zones, warnings = [], []
        ambient = gas_enthalpy(c.ambient_temp, c.ambient_humidity)
        exhausts = np.array([run["enthalpy"] for run in runs])
        air = np.array([run["air"] for run in runs]) * c.width  # kg dry air/s
        drawn = share.T @ air
        for index, (zone, count, run) in enumerate(
            zip(c.zones, self.stations, runs, strict=True)
        ):
            humidity, exhaust, enthalpy = run["humidity"], run["exhaust"], run["enthalpy"]
            pressure = pressures[index]
            frames = [
                self.frame(start + zone.length * i / count, index, zone, run, pressure, i)
                for i in range(count + 1)
            ]
            yield from frames[0 if index == 0 else 1 :]

            evaporation = air[index] * (exhaust - humidity)
            # The same water from the gas leaving each station, by the trapezoid rule.
            local = np.array([f["drying_rate"] for f in frames]) / 3600
            sampled = (local[:-1] + local[1:]).sum() / 2 * zone.length / count * c.width
            mixed = (1 - share[index].sum()) * ambient + share[index] @ exhausts
            heater = air[index] * (gas_enthalpy(zone.air_temp, humidity) - mixed)
            exhaust_temp = (enthalpy - LATENT * exhaust) / (CA + CV * exhaust)
            saturation = float(relative_humidity(exhaust_temp, exhaust))
            speeds = [f["velocity"] for f in frames]
            weight = c.bulk_density * self.height * GRAVITY
            if zone.direction == "up" and any(
                f["bed_drop"] > weight * (1 + f["moisture"]) for f in frames
            ):
                warnings.append(
                    f"{zone.name}: upward air lifts the bed (pressure drop above weight)"
                )
            if max(f["exhaust_rh"] for f in frames) > FOG:
                warnings.append(
                    f"{zone.name}: air saturates inside the bed. Fog is not modelled"
                )
            if heater < -1e-6 * air[index] * abs(mixed):
                warnings.append(
                    f"{zone.name}: the mixed supply air is hotter than the set temperature. "
                    "The heater duty is negative"
                )
            zones.append(
                {
                    "name": zone.name,
                    "start": start,
                    "end": start + zone.length,
                    "inlet_humidity": float(humidity),
                    "air": float(air[index]) * 3600,
                    "fresh": float(air[index] * (1 - share[index].sum())) * 3600,
                    "vent": float(air[index] - drawn[index]) * 3600,
                    "exhaust_temp": float(exhaust_temp),
                    "exhaust_humidity": float(exhaust),
                    "exhaust_rh": saturation,
                    "evaporation": float(evaporation) * 3600,
                    "heater": float(heater) / 1000,
                    "pressure_drop": float(pressure),
                    "bed_drop": [
                        min(f["bed_drop"] for f in frames),
                        max(f["bed_drop"] for f in frames),
                    ],
                    "velocity": [min(speeds), max(speeds)],
                    "fan": float(pressure * zone.velocity * zone.length * c.width) / 1000,
                    "moisture_out": frames[-1]["moisture"],
                    "balance": float(sampled - evaporation) * 3600,
                }
            )
            start += zone.length

        x = runs[-1]["states"][-1][0]
        evaporated = sum(z["evaporation"] for z in zones)
        for z in zones:
            # Water found in the exhaust at the stations, against the water the solids lost.
            z["balance"] /= max(evaporated, 1e-12)
        heater = sum(z["heater"] for z in zones)
        mean = float((x @ self.share).mean())
        water = c.dry_feed * 3600 * (c.moisture - mean)
        if mean > c.target_moisture:
            warnings.append("Mean product water loading is above the target")
        vented = sum(z["vent"] for z in zones)

        def column(key: str) -> FloatArray:
            return np.array([z[key] for z in zones])

        costs = economics(
            c,
            heaters=column("heater") * 1000,
            bed_fans=column("fan").sum() * 1000,
            fresh=column("fresh").sum() / 3600,
            vents=(column("vent") / 3600, column("exhaust_humidity"), column("exhaust_temp")),
            product=(mean, frames[-1]["temperature"]),
        )
        spent = costs["recoverable_heat"] + costs["unrecoverable_heat"]
        yield {
            "summary": {
                "moisture": mean,
                "moisture_min": float(x.min()),
                "moisture_max": float(x.max()),
                "above_target": float(((x > c.target_moisture) @ self.share).mean()),
                "by_class": x.mean(0).tolist(),
                "by_layer": (x @ self.share).tolist(),
                "temperature": frames[-1]["temperature"],
                "bed_height": frames[-1]["bed_height"],
                "evaporation": evaporated,
                "heater": heater,
                "fan": sum(z["fan"] for z in zones),
                "specific_energy": heater * 3600 / evaporated if evaporated > 0 else None,
                "product": c.dry_feed * 3600 * (1 + mean),
                "fresh_air": sum(z["fresh"] for z in zones),
                "vent_humidity": sum(z["vent"] * z["exhaust_humidity"] for z in zones) / vented,
                "economics": costs,
                "marches": self.marches,
                "zones": zones,
                "warnings": warnings,
                "errors": {
                    "water": (evaporated - water) / max(water, 1e-12),
                    "air": (vented - sum(z["fresh"] for z in zones)) / vented,
                    "energy": (costs["heat_input"] - spent)
                    / max(abs(costs["heat_input"]), 1e-12),
                },
            }
        }

    def grid(self) -> dict[str, Any]:
        """Describe the belt, size classes and zones of the case.

        Returns
        -------
        dict
            JSON-ready header. Diameters are in µm, residence in min, dry feed in kg/h.
        """
        c = self.case
        return {
            "length": c.length,
            "height": self.height,
            "layers": c.layers,
            "diameters": (self.d[:, 0] * 1e6).tolist(),
            "shares": self.share.tolist(),
            "sauter": self.sauter * 1e6,
            "residence": c.length / self.belt_speed / 60,
            "dry_feed": c.dry_feed * 3600,
            "zones": [
                {
                    "name": z.name,
                    "length": z.length,
                    "direction": z.direction,
                    "recirculation": z.recirculation,
                    "supply": z.supply,
                }
                for z in c.zones
            ],
        }
