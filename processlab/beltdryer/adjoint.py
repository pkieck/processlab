"""Discrete steady adjoint on a fixed grid of belt positions.

The cell state is water and enthalpy per kg of dry solids, so both a belt
transfer and the flux across a cell face are linear in this state.
"""

from collections.abc import Iterable, Iterator
from dataclasses import replace
from typing import Any, Literal, cast, overload

import numpy as np

from ..common.adjoint import Sensitivities, fixed_point_adjoint
from ..gas import CL, density, gas_enthalpy
from .case import Case, Zone
from .economics import purchases
from .model import FINE, Belt
from .physics import FloatArray

# Public name, zone index, field, exhaust source and value of one input.
type Parameter = tuple[str, int | None, str, str | None, float]

ENERGY = 1e5  # scale the enthalpy unknown to order one
EPS = 1e-6


def state(c: Case, x: FloatArray, t: FloatArray) -> FloatArray:
    """Pack water loading and temperature into the adjoint cell state.

    Parameters
    ----------
    c : Case
        Dryer case.
    x : numpy.ndarray
        Water loading, classes on the last axis, kg/kg dry.
    t : numpy.ndarray
        Solids temperature, shaped like `x`, °C.

    Returns
    -------
    numpy.ndarray
        Water loading and scaled enthalpy, joined along the last axis.
    """
    return np.concatenate([x, (c.heat_capacity + CL * x) * t / ENERGY], axis=-1)


def physical(c: Case, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Unpack a cell state into water loading and temperature.

    Parameters
    ----------
    c : Case
        Dryer case.
    y : numpy.ndarray
        Cell state from `state`.

    Returns
    -------
    x : numpy.ndarray
        Water loading, kg/kg dry.
    t : numpy.ndarray
        Solids temperature, °C.
    """
    x, e = np.split(y, 2, axis=-1)
    return x, e * ENERGY / (c.heat_capacity + CL * x)


@overload
def cell(
    bed: Belt,
    y: FloatArray,
    air: FloatArray,
    flux: FloatArray,
    dt: float,
    *,
    full: Literal[False] = False,
) -> FloatArray: ...


@overload
def cell(
    bed: Belt,
    y: FloatArray,
    air: FloatArray,
    flux: FloatArray,
    dt: float,
    *,
    full: Literal[True],
) -> tuple[FloatArray, FloatArray]: ...


def cell(
    bed: Belt,
    y: FloatArray,
    air: FloatArray,
    flux: FloatArray,
    dt: float,
    *,
    full: bool = False,
) -> FloatArray | tuple[FloatArray, FloatArray]:
    """Independent cells, batched over diagonals or the whole zone.

    Parameters
    ----------
    bed : Belt
        Model that provides the case and the layer exchange.
    y : numpy.ndarray
        Cell states, with the state entries on the last axis.
    air : numpy.ndarray
        Temperature (°C) and humidity (kg/kg) of the gas entering each cell, on the last axis.
    flux : numpy.ndarray
        Dry air flux of each cell, kg/(m² s).
    dt : float
        Time step of the cell, s.
    full : bool
        Also return the outgoing gas and the resistance coefficients.

    Returns
    -------
    rates : numpy.ndarray
        Change of the state over `dt`, shaped like `y`.
    extra : numpy.ndarray
        Only if `full`. Outlet temperature, outlet humidity, linear and quadratic
        resistance coefficient on the last axis.
    """
    shape = y.shape
    x, t = physical(bed.case, y.reshape(-1, shape[-1]))
    gas, humidity = air.reshape(-1, 2).T
    g = flux.ravel()
    dx, dtemp, out, h = bed.exchange(x.T, t.T, gas, humidity, g)
    de = ((bed.case.heat_capacity + CL * x.T) * dtemp + CL * t.T * dx) / ENERGY
    rates = np.concatenate((dx, de)).T.reshape(shape) * dt
    if not full:
        return rates
    a, b = bed.resistance(x.T, (gas + out) / 2, (humidity + h) / 2)
    extra = np.stack((out, h, a, b), axis=-1).reshape((*shape[:-1], 4))
    return rates, extra


def step(bed: Belt, start: FloatArray, air: FloatArray, g: FloatArray, dt: float) -> FloatArray:
    """Implicit Euler for one diagonal, one small dense Newton system per layer.

    Parameters
    ----------
    bed : Belt
        Model of the case.
    start : numpy.ndarray
        State of each cell at the previous position.
    air : numpy.ndarray
        Temperature (°C) and humidity (kg/kg) of the gas entering each cell.
    g : numpy.ndarray
        Dry air flux of each cell, kg/(m² s).
    dt : float
        Time step, s.

    Returns
    -------
    numpy.ndarray
        Converged cell states, shaped like `start`.

    Raises
    ------
    ArithmeticError
        If the Newton iteration does not converge.
    """
    y = start.copy()
    size = y.shape[-1]
    eye = np.eye(size)
    for iteration in range(45):
        scales = 1e-7 * np.maximum(0.1, abs(y))
        trial = (
            y[:, None, :] + np.vstack([np.zeros(size), eye])[None, :, :] * scales[:, None, :]
        )
        f = cell(bed, trial, np.repeat(air, size + 1, axis=0), np.repeat(g, size + 1), dt)
        residual = start - y + f[:, 0]
        jac = eye - ((f[:, 1:] - f[:, :1]) / scales[:, :, None]).transpose(0, 2, 1)
        change = np.linalg.solve(jac, residual[:, :, None])[:, :, 0]
        if np.max(abs(change)) < 2e-11:
            return y + change
        if iteration >= 3:
            # Crossing the saturation or equilibrium knee can bounce between
            # two Newton steps. Backtrack independently within each layer.
            for _ in range(12):
                trial = y + change
                r = start - trial + cell(bed, trial, air, g, dt)
                bad = (abs(r).max(axis=1) > abs(residual).max(axis=1)) & (
                    abs(change).max(axis=1) > 2e-11
                )
                if not bad.any():
                    break
                change[bad] *= 0.5
        y += change
    raise ArithmeticError("Cell iteration did not converge. Increase the number of stations.")


class BeltSensitivities(Sensitivities):
    """Belt dryer sensitivities and the diagnostics of the reverse solve.

    Attributes
    ----------
    sweeps : int
        Number of adjoint sweeps through the air network.
    residual : float
        Final dimensionless change in the air network weights.
    heat : dict of str to list of list of float
        Output change per kW of heat added, by output, station and layer.
    """

    sweeps: int
    residual: float
    heat: dict[str, list[list[float]]]


class Adjoint(Belt):
    """Fixed-grid forward solve with cached output gradients and influence maps.

    Parameters
    ----------
    case : Case
        Validated dryer case.

    Raises
    ------
    ValueError
        If the reverse blocks would exceed the storage limit.
    """

    solution: tuple[FloatArray, list[dict[str, Any]], FloatArray]
    _result: BeltSensitivities

    def __init__(self, case: Case) -> None:
        super().__init__(case)
        cells = (FINE * sum(self.stations) + len(case.zones)) * case.layers
        # The full set of reverse blocks must be resident during the air sweeps.
        if cells * (2 * len(self.share) + 3) ** 2 * 8 > 384 * 1024**2:
            raise ValueError(
                "Adjoint storage exceeds 384 MiB. Reduce stations, layers or classes."
            )

    def march(
        self,
        zone: Zone,
        count: int,
        x: FloatArray,
        t: FloatArray,
        humidity: float,
        flux: FloatArray,
    ) -> dict[str, Any]:
        """Solve one zone on the fixed grid, diagonal by diagonal.

        Parameters
        ----------
        zone : Zone
            Zone to march through.
        count : int
            Reporting intervals in the zone. The grid follows from the length of `flux`.
        x : numpy.ndarray
            Water loading entering, by layer and class, kg/kg dry.
        t : numpy.ndarray
            Solids temperature entering, by layer and class, °C.
        humidity : float
            Inlet air humidity, kg/kg dry air.
        flux : numpy.ndarray
            Dry air flux at the grid positions, kg/(m² s).

        Returns
        -------
        dict
            The entries of `Belt.march`, plus the cell states ``y`` and the cell
            inlet gas ``inlet``.
        """
        self.marches += 1
        c = self.case
        up = zone.direction == "up"
        samples = len(flux)
        dt = zone.length / self.belt_speed / (samples - 1)
        order = slice(None, None, 1 if up else -1)
        y = np.empty((samples, c.layers, 2 * len(self.share)))
        y[0] = state(c, x, t)[order]
        gas = np.empty((samples, c.layers + 1, 2))
        gas[:, 0] = [zone.air_temp, humidity]
        a, b = np.empty((2, samples, c.layers))
        # The previous position and the upstream layer are both on the
        # preceding diagonal. Solve all cells on this diagonal together.
        for diagonal in range(samples + c.layers - 1):
            j = np.arange(max(0, diagonal - samples + 1), min(c.layers, diagonal + 1))
            i = diagonal - j
            active = i > 0
            if active.any():
                k, row = i[active], j[active]
                y[k, row] = step(self, y[k - 1, row], gas[k, row], flux[k], dt)
            _, extra = cell(self, y[i, j], gas[i, j], flux[i], dt, full=True)
            gas[i, j + 1] = extra[:, :2]
            a[i, j], b[i, j] = extra[:, 2:].T
        drops = a * flux[:, None] + b * flux[:, None] ** 2
        belt_t, belt_h = gas[:, 0 if up else -1].T
        belt = c.belt_loss / 2 * (1 + belt_h) ** 2 / density(belt_t, belt_h)
        states = np.stack(physical(c, y[::FINE, order]), axis=1)
        air = zone.length * (flux[:-1] + flux[1:]).mean() / 2
        water0, heat0 = self.inventory(*states[0])
        water1, heat1 = self.inventory(*states[-1])
        return {
            "humidity": humidity,
            "flux": flux,
            "states": states,
            "gas": gas[::FINE, 1:][:, order].transpose(0, 2, 1),
            "drops": drops[::FINE, order],
            "linear": a.sum(axis=1),
            "quadratic": b.sum(axis=1) + belt,
            "air": air,
            "exhaust": humidity + self.belt_speed * (water0 - water1) / air,
            "enthalpy": gas_enthalpy(zone.air_temp, humidity)
            + self.belt_speed * (heat0 - heat1) / air,
            "y": y,
            "inlet": gas[:, :-1],
        }

    def solve(  # type: ignore[override]  # the adjoint fixes its own tolerances
        self,
    ) -> tuple[FloatArray, list[dict[str, Any]], FloatArray]:
        """Solve once with tight tolerances and keep the result.

        Returns
        -------
        share : numpy.ndarray
            Air wiring matrix.
        runs : list of dict
            Result of `march` for each zone.
        pressure : numpy.ndarray
            Plenum pressure difference of each zone, Pa.
        """
        if not hasattr(self, "solution"):
            self.solution = super().solve(loop=1e-11, humid=1e-10, flow=1e-10, sweeps=80)
        return self.solution

    def records(self) -> Iterator[dict[str, Any]]:
        """Yield the frames and a summary that includes the sensitivities.

        Yields
        ------
        dict
            Records of `Belt.records`.
        """
        for record in super().records():
            if "summary" in record:
                record["summary"]["sensitivities"] = self.sensitivities()
            yield record

    def influence(self, output: str = "moisture") -> list[list[float]]:
        """Change per kW delivered to a layer over the preceding station interval.

        Parameters
        ----------
        output : str
            One of `OUTPUTS`.

        Returns
        -------
        list of list of float
            Change of the output by station and layer, per kW.
        """
        return self.sensitivities()["heat"][output]

    def sensitivities(self) -> BeltSensitivities:
        """Compute the adjoint once and keep the result.

        Returns
        -------
        BeltSensitivities
            Result of `differentiate`.
        """
        if not hasattr(self, "_result"):
            self._result = differentiate(self)
        return self._result

    def gradient(self, output: str = "moisture") -> dict[str, float]:
        """Return the derivatives in the units of the public case and summary.

        Parameters
        ----------
        output : str
            One of `OUTPUTS`.

        Returns
        -------
        dict of str to float
            Derivative of the output by input name.
        """
        return self.sensitivities()["gradients"][output]


OUTPUTS = (
    "moisture",
    "temperature",
    "evaporation",
    "heater",
    "fan",
    "product",
    "specific_cost",
    "specific_energy",
)
FIELDS = (
    "feed",
    "moisture",
    "feed_temp",
    "width",
    "speed",
    "ambient_temp",
    "ambient_humidity",
    "particle_density",
    "voidage",
    "heat_capacity",
    "shrinkage",
    "belt_loss",
    "critical_moisture",
    "exponent",
    "equilibrium_moisture",
)
# Prices and efficiencies behind specific_cost. They do not act on the drying.
PRICES = (
    "energy_price",
    "electricity_price",
    "heater_efficiency",
    "fan_pressure",
    "fan_efficiency",
    "other_cost",
)


def parameters(c: Case) -> Iterator[Parameter]:
    """Public name, zone index, field, optional exhaust source and value.

    Parameters
    ----------
    c : Case
        Dryer case.

    Yields
    ------
    tuple
        One differentiable input. The zone index and source are None where they
        do not apply.
    """
    fields = list(FIELDS)
    if c.distribution != "table":
        fields.append("median")
        if c.classes > 1:
            fields.append("spread" if c.distribution == "lognormal" else "uniformity")
    if c.diffusivity:
        fields.append("diffusivity")
    for key in fields:
        yield key, None, key, None, getattr(c, key)
    for i, z in enumerate(c.zones):
        for key in ("length", "air_temp", "velocity", "recirculation"):
            yield f"{z.name}.{key}", i, key, None, getattr(z, key)
        for source, value in z.supply.items():
            yield f"{z.name}.supply.{source}", i, "supply", source, value
    for key in PRICES:
        yield key, None, key, None, getattr(c.economics, key)


def perturb(c: Case, param: Parameter, delta: float) -> Case:
    """Copy a case with one input changed.

    Parameters
    ----------
    c : Case
        Dryer case.
    param : tuple
        Input as yielded by `parameters`.
    delta : float
        Change added to the value of the input.

    Returns
    -------
    Case
        New case. It is not validated.
    """
    _, i, key, source, v = param
    changed: dict[str, Any] = {key: v + delta}
    if key in PRICES:
        return replace(c, economics=replace(c.economics, **changed))
    if i is None:
        return replace(c, **changed)
    zones = c.zones.copy()
    if source is not None:
        changed = {key: zones[i].supply | {source: v + delta}}
    zones[i] = replace(zones[i], **changed)
    return replace(c, zones=zones)


def terminal(
    c: Case, stats: FloatArray, specific: bool, external: float | FloatArray = 0
) -> FloatArray:
    """Small algebraic network.

    Columns are outlet moisture, scaled enthalpy,
    inlet humidity, mean dry air flux and plenum pressure, one row per zone.
    external is heat (W) given to the solids of each zone by another source.

    Parameters
    ----------
    c : Case
        Dryer case.
    stats : numpy.ndarray
        The five columns, one row per zone.
    specific : bool
        Whether to include the specific energy, which needs evaporation.
    external : float or numpy.ndarray
        Heat given to the solids of each zone by another source, W.

    Returns
    -------
    numpy.ndarray
        The outputs, then the updated inlet humidity and target air flux of each zone.
    """
    x, e, h, g, p = stats.T
    z = c.zones
    t = np.array([v.air_temp for v in z])
    length = np.array([v.length for v in z])
    speed = np.array([v.velocity for v in z])
    share = Belt(c).wiring()
    fresh = 1 - share.sum(1)
    air = g * length * c.width
    feed = (c.heat_capacity + CL * c.moisture) * c.feed_temp / ENERGY
    water = -np.diff(x, prepend=c.moisture) * c.dry_feed
    heat = -np.diff(e, prepend=feed) * ENERGY * c.dry_feed + external
    inlet = gas_enthalpy(t, h)
    ambient = gas_enthalpy(c.ambient_temp, c.ambient_humidity)
    mixed = fresh * ambient + share @ (inlet + heat / air)
    heaters = air * (inlet - mixed)
    heater = heaters.sum() / 1000
    fan = p @ (speed * length) * c.width / 1000
    product = c.dry_feed * 3600 * (1 + x[-1])
    cost = purchases(c, heaters, fan * 1000, air @ fresh)[-1]
    evaporation = water.sum() * 3600
    outputs = [
        x[-1],
        e[-1] * ENERGY / (c.heat_capacity + CL * x[-1]),
        evaporation,
        heater,
        fan,
        product,
        cost / product,
    ]
    if specific:
        outputs.append(heater * 3600 / evaporation)
    # Eliminate direct exhaust recirculation before iterating the adjoint.
    updated = np.linalg.solve(
        np.eye(len(z)) - share, fresh * c.ambient_humidity + share @ (water / air)
    )
    target = speed * density(t, h) / (1 + h)
    return np.concatenate([outputs, updated, target])


def local(
    bed: Belt,
    k: int,
    run: dict[str, Any],
    y: FloatArray,
    air: FloatArray,
    g: FloatArray,
) -> FloatArray:
    """Cell right hand sides, outgoing gas and pressure at frozen trial flux.

    Parameters
    ----------
    bed : Belt
        Model of the case.
    k : int
        Zone index.
    run : dict
        Result of `Adjoint.march` for the zone.
    y : numpy.ndarray
        Cell states by position and layer.
    air : numpy.ndarray
        Gas entering each cell, temperature and humidity.
    g : numpy.ndarray
        Dry air flux used in the cell balances, kg/(m² s).

    Returns
    -------
    numpy.ndarray
        State rates, outlet temperature, outlet humidity and pressure drop on the last axis.
    """
    zone = bed.case.zones[k]
    dt = zone.length / bed.belt_speed / (len(y) - 1)
    rates, extra = cell(bed, y, air, np.broadcast_to(g, y.shape[:-1]), dt, full=True)
    rates[0] = 0
    frozen = run["flux"][:, None]
    drop = extra[:, :, 2] * frozen + extra[:, :, 3] * frozen**2
    up = zone.direction == "up"
    gas = air[:, 0] if up else extra[:, -1, :2]
    t, h = gas.T
    drop[:, 0 if up else -1] += (
        bed.case.belt_loss / 2 * (1 + h) ** 2 / density(t, h) * frozen[:, 0] ** 2
    )
    return np.concatenate([rates, extra[:, :, :2], drop[:, :, None]], axis=-1)


def linearize(bed: Belt, k: int, run: dict[str, Any]) -> FloatArray:
    """Local Jacobians.

    Each cell only reads its own state, air inlet and flux.
    Factor the transposed implicit blocks once for all outputs and air sweeps.

    Parameters
    ----------
    bed : Belt
        Model of the case.
    k : int
        Zone index.
    run : dict
        Result of `Adjoint.march` for the zone.

    Returns
    -------
    numpy.ndarray
        One block per position and layer that maps adjoint seeds for the reverse recurrence.
    """
    y, air = run["y"], run["inlet"]
    n = y.shape[-1]
    g = run["flux"][:, None]
    point = np.concatenate([y, air, np.broadcast_to(g[:, :, None], (*y.shape[:2], 1))], axis=2)
    jac = np.empty((*point.shape, n + 3))

    def evaluate() -> FloatArray:
        return local(bed, k, run, point[:, :, :n], point[:, :, n : n + 2], point[:, :, -1])

    for i in range(n + 3):
        v = point[:, :, i].copy()
        step = EPS * np.maximum(0.01, abs(v))
        point[:, :, i] = v + step
        plus = evaluate()
        point[:, :, i] = v - step
        jac[:, :, i, :] = (plus - evaluate()) / (2 * step[:, :, None])
        point[:, :, i] = v
    # jac is indexed by input, then output. Store the map from adjoint
    # seeds to [previous solids, incoming gas, flux] and retain the seeds.
    a = jac[:, :, :n, :n]
    upper = jac[:, :, :n, n:]
    inv = np.linalg.inv(np.eye(n) - a)
    a[:] = inv
    upper[:] = inv @ upper
    lower = jac[:, :, n:, :n]
    jac[:, :, n:, n:] += lower @ upper
    lower[:] = lower @ inv
    return jac


def reverse(
    matrix: FloatArray, seed: FloatArray, loss: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Run the transposed recurrence, from the exhaust and product upstream.

    Parameters
    ----------
    matrix : numpy.ndarray
        Blocks from `linearize`.
    seed : numpy.ndarray
        Adjoint of the states at the last position, by layer, state entry and output.
    loss : numpy.ndarray
        Pressure drop seed by position and output.

    Returns
    -------
    work : numpy.ndarray
        Adjoint values of every cell.
    inlet : numpy.ndarray
        Adjoint of the zone inlet temperature and humidity, by output.
    flux : numpy.ndarray
        Adjoint of the air flux by position and output.
    """
    samples, layers, d, _ = matrix.shape
    n = d - 3
    work = np.zeros((samples, layers, d, seed.shape[-1]))
    work[-1, :, :n] = seed
    work[:, :, n + 2] = loss[:, None]
    flux = np.zeros_like(loss)
    inlet = np.zeros((2, seed.shape[-1]))
    for diag in range(samples + layers - 2, -1, -1):
        j = np.arange(max(0, diag - samples + 1), min(layers, diag + 1))
        i = diag - j
        pull = matrix[i, j] @ work[i, j]
        work[i, j, :n] = pull[:, :n]
        along = i > 0
        work[i[along] - 1, j[along], :n] += pull[along, :n]
        across = j > 0
        work[i[across], j[across] - 1, n : n + 2] += pull[across, n : n + 2]
        if not across[0]:
            inlet += pull[0, n : n + 2]
        flux[i] += pull[:, n + 2]
    return work, inlet, flux


def differentiate(bed: Adjoint) -> BeltSensitivities:
    """Solve the adjoint of the converged dryer for all outputs.

    Parameters
    ----------
    bed : Adjoint
        Model of the case.

    Returns
    -------
    BeltSensitivities
        ``inputs`` and ``gradients`` by name, the number of ``sweeps``, the final
        ``residual`` and the ``heat`` influence maps by output.

    Raises
    ------
    ArithmeticError
        If the adjoint does not converge or is not finite.
    """
    c = bed.case
    _, runs, pressure = bed.solve()
    zones = len(runs)
    layers = c.layers
    count = len(bed.share)
    size = 2 * count
    specific = runs[-1]["states"][-1, 0].mean(axis=0) @ bed.share < c.moisture
    outputs = OUTPUTS if specific else OUTPUTS[:-1]
    m = len(outputs)
    rows: list[list[Any]] = []
    weights = []
    slopes = []
    for run, p in zip(runs, pressure, strict=True):
        y = run["y"][-1].mean(axis=0).reshape(2, count)
        g = run["flux"]
        w = np.full(len(g), 1 / (len(g) - 1))
        w[[0, -1]] /= 2
        weights.append(w)
        slopes.append(run["linear"] + 2 * run["quadratic"] * g)
        rows.append([*(y @ bed.share), run["humidity"], w @ g, p])
    stats: FloatArray = np.array(rows)

    def values(dev: FloatArray) -> FloatArray:
        return terminal(c, stats + dev, specific)

    jac = np.empty((zones, 5, m + 2 * zones))
    for k, j in np.ndindex(zones, 5):
        h = EPS * max(float(abs(stats[k, j])), 0.01)
        dev = np.zeros_like(stats)
        dev[k, j] = h
        jac[k, j] = (values(dev) - values(-dev)) / (2 * h)
    blocks = [linearize(bed, k, run) for k, run in enumerate(runs)]
    # The air adjoint couples zone humidity and local flux. Each sweep also
    # returns the weights needed to differentiate the product and heat maps.
    type AirWeights = tuple[FloatArray, list[FloatArray]]
    type BeltWeights = tuple[
        FloatArray, FloatArray, dict[int, FloatArray], dict[int, FloatArray]
    ]

    def sweep(current: AirWeights) -> tuple[AirWeights, BeltWeights, float]:
        mu, flux = current
        terminal_seed = np.vstack([np.eye(m), mu, np.zeros_like(mu)])
        targets = terminal_seed[m + zones :]
        losses = []
        for k, (w, d) in enumerate(zip(weights, slopes, strict=True)):
            # Local pressure balance: d_i dG_i = dp - dR_i. The mean flux
            # constraint eliminates dp, including the fan's direct seed.
            targets[k] = (jac[k, 4, :m] + (1 / d) @ flux[k]) / (w @ (1 / d))
            losses.append((w[:, None] * targets[k] - flux[k]) / d[:, None])
        seeds = jac @ terminal_seed
        carry = np.zeros((layers, size, m))
        new_mu = np.empty_like(mu)
        work: dict[int, FloatArray] = {}
        inlet: dict[int, FloatArray] = {}
        new_flux = flux.copy()
        for k in reversed(range(zones)):
            z = c.zones[k]
            for j in range(2):
                carry[:, j * count : (j + 1) * count] += (
                    bed.share[:, None] * seeds[k, j] / layers
                )
            order = slice(None, None, 1 if z.direction == "up" else -1)
            work[k], inlet[k], flow = reverse(blocks[k], carry[order], losses[k])
            new_mu[k] = seeds[k, 2] + inlet[k][1]
            new_flux[k] = flow + weights[k][:, None] * seeds[k, 3]
            carry = work[k][0, order, :size].copy()
            if z.turn:
                carry[:] = carry.mean(axis=0)

        def error(a: FloatArray, b: FloatArray) -> np.float64:
            return np.max(abs(a - b) / (1 + abs(b)))

        residual = max(
            error(mu, new_mu), *(error(a, b) for a, b in zip(flux, new_flux, strict=True))
        )
        return (new_mu, new_flux), (terminal_seed, carry, work, inlet), float(residual)

    initial = np.zeros((zones, m)), [np.zeros((len(w), m)) for w in weights]
    (terminal_seed, carry, work, inlet), residual, sweeps = fixed_point_adjoint(
        initial,
        sweep,
        lambda changes: changes[-1] < 1e-8,
        limit=100,
        failure="Air network adjoint did not converge",
    )

    # Inject 1 kW into the solids of one layer, uniformly across each
    # reporting interval. The station at x=0 has no upstream interval.
    heat = [np.zeros((1, layers, m))]
    for k, z in enumerate(c.zones):
        order = slice(None, None, 1 if z.direction == "up" else -1)
        power = work[k][1:, order, count:size].sum(axis=2)
        power = (
            power.reshape(-1, FINE, layers, m).mean(axis=1)
            * 1000
            * layers
            / (c.dry_feed * ENERGY)
        )
        # Part of it leaves with the exhaust and displaces heat in recirculated air.
        kilowatt = np.zeros(zones)
        kilowatt[k] = 1000
        change = terminal(c, stats, specific, kilowatt) - terminal(
            c, stats, specific, -kilowatt
        )
        power += change[:m] / 2
        heat.append(power)
    maps = np.concatenate(heat, axis=0)

    def inputs(trial: Case) -> tuple[Belt, FloatArray, FloatArray]:
        other = Belt(trial)
        reduced = stats.copy()
        for k, run in enumerate(runs):
            reduced[k, :2] = run["y"][-1].mean(axis=0).reshape(2, count) @ other.share
        feed = state(trial, np.full(count, trial.moisture), np.full(count, trial.feed_temp))
        return other, terminal(trial, reduced, specific), feed

    def variation(param: Parameter, h: float, active: Iterable[int]) -> FloatArray:
        # Difference only the local functions at fixed primal and dual states.
        # Subtract before contraction to avoid cancellation across the belt.
        plus, pout, pfeed = inputs(perturb(c, param, h))
        minus, mout, mfeed = inputs(perturb(c, param, -h))
        result = (pout - mout) @ terminal_seed + (pfeed - mfeed) @ carry.sum(axis=0)
        if param[2] == "air_temp":
            result += 2 * h * inlet[cast(int, param[1])][0]
        for k in active:
            run = runs[k]
            args = (k, run, run["y"], run["inlet"], run["flux"][:, None])
            change = local(plus, *args) - local(minus, *args)
            result += np.einsum("ijk,ijkm->m", change, work[k])
        return result / (2 * h)

    gradients: dict[str, dict[str, float]] = {name: {} for name in outputs}
    inputs_at = {}
    for param in parameters(c):
        name, index, key, _, v = param
        step = 1 if key.endswith("_temp") else abs(v) * 0.01 or 0.01
        if key in ("recirculation", "supply", "shrinkage", "voidage"):
            step = 0.01
        h = 1e-4 * step
        active = range(zones) if index is None else [index]
        if key in (
            "feed_temp",
            "ambient_temp",
            "ambient_humidity",
            "air_temp",
            "velocity",
            "recirculation",
            "supply",
            *PRICES,
        ):
            active = []
        for output, derivative in zip(outputs, variation(param, h, active), strict=True):
            gradients[output][name] = float(derivative)
        inputs_at[name] = v
    if not np.isfinite(maps).all() or not all(
        np.isfinite(list(line.values())).all() for line in gradients.values()
    ):
        raise ArithmeticError("Non-finite adjoint. Check the case and increase resolution.")
    return {
        "inputs": inputs_at,
        "gradients": gradients,
        "sweeps": sweeps,
        "residual": float(residual),
        "heat": {key: maps[:, :, i].tolist() for i, key in enumerate(outputs)},
    }
