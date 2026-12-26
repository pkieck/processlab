"""Finite-horizon discrete adjoint of the granulator."""

from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass, replace
from math import ceil, pi
from typing import Any

import numpy as np

from ..common.adjoint import Sensitivities
from ..common.transient import Step, backward_euler_adjoint, reverse_segments, window_weights
from ..gas import CL
from .case import Case
from .model import HOUR, Array, Granulator, Moments, limited
from .train import Event, Train, Transfer, build

_EPS = 1e-6
_DRY = (
    "spray",
    "air",
    "air_temp",
    "humidity",
    "solids",
    "spray_temp",
    "film_thickness",
    "mixing_time",
    "overspray",
    "dust_return",
    "dust_integration",
    "seed_feed",
    "nozzle_height",
    "drop_diameter",
    "drop_velocity",
    "jet_voidage",
    "diameter",
    "wall_loss",
    "ambient",
    "heat_capacity",
    "nuclei_diameter",
    "nuclei_spread",
)
_OUT = (
    "bed_mass",
    "air",
    "humidity",
    "diameter",
    "heat_capacity",
    "outlet_diameter",
    "outlet_height",
    "outlet_coefficient",
    "max_discharge",
    "cut_sharpness",
)
_SCREEN = ("screen_lower", "screen_upper", "mill_diameter", "mill_spread")


@dataclass
class _Weights:
    count: Array
    water: Array
    energy: Array


def _probe(template: Granulator, state: Granulator) -> Granulator:
    bed = copy(template)
    bed.count, bed.water, bed.energy = state.count, state.water, state.energy
    mass = state.solids
    heat = mass * bed.case.heat_capacity + CL * bed.water.sum()
    bed.moments = Moments(mass, state.surface, float(bed.energy.sum() / heat))
    return bed


type Variations = dict[str, tuple[Granulator, Granulator, float]]


def _moments(
    b: Granulator,
    w: _Weights,
    evaluate: Callable[[Granulator], float],
    variants: Variations,
    gradient: dict[str, float],
    keys: tuple[str, ...],
) -> None:
    """Differentiate the contracted local residual at fixed state.

    Parameters
    ----------
    b : Granulator
        State before the operation.
    w : _Weights
        Accumulate derivatives with respect to counts, water (kg) and energy (J).
    evaluate : callable
        Local objective contracted with downstream weights.
    variants : dict
        Perturbed beds and half-widths in case units.
    gradient : dict
        Input derivatives to update in place.
    keys : tuple
        Global case inputs used by this operation.
    """
    p = _probe(b, b)
    assert p.moments is not None
    slopes = []
    for key in ("mass", "area", "temp"):
        value = getattr(p.moments, key)
        h = _EPS * max(abs(value), 1e-6)
        setattr(p.moments, key, value + h)
        plus = evaluate(p)
        setattr(p.moments, key, value - h)
        slopes.append((plus - evaluate(p)) / (2 * h))
        setattr(p.moments, key, value)
    mass, area, temp = slopes
    capacity = b.solids * b.case.heat_capacity + CL * b.water.sum()
    w.energy += temp / capacity
    w.water -= temp * b.temperature * CL / capacity
    mass -= temp * b.temperature * b.case.heat_capacity / capacity
    w.count += mass * b.m + area * pi * b.d**2
    for name, (plus_b, minus_b, h) in variants.items():
        if name in keys or "." in name or name == "width":
            gradient[name] += (evaluate(_probe(plus_b, b)) - evaluate(_probe(minus_b, b))) / (
                2 * h
            )


def _flux(b: Granulator, x: Array, rate: float, seed: Array) -> tuple[Array, float]:
    """Transpose the normalized Koren flux on its active limiter branch.

    Parameters
    ----------
    b : Granulator
        Size grid and particle masses (kg).
    x : ndarray
        Particle counts.
    rate : float
        Solids deposition (kg/s).
    seed : ndarray
        Weights on particle number rates (1/s).

    Returns
    -------
    ndarray
        Derivative with respect to counts.
    float
        Derivative with respect to deposition (kg/s).
    """
    face = b.pace * limited(x)
    dm = np.diff(b.m)
    lift = float(face @ dm)
    if lift <= 0 or rate <= 0:
        return np.zeros_like(x), 0.0
    weight = np.diff(seed)
    dr = float(weight @ face) / lift
    z = (rate / lift) * b.pace * (weight - dr * dm)
    a = np.diff(x, prepend=0)[:-1]
    u, v = abs(a), np.sign(a) * np.diff(x)
    mid = (u + 2 * v) / 3
    right = (v > 0) & (2 * v <= mid) & (v <= u)
    left = (v > 0) & ~right & (2 * u <= mid)
    center = (v > 0) & ~right & ~left
    da = z * (left + center / 6)
    db = z * (right + center / 3)
    dx = np.append(z + da - db, 0.0)
    dx[:-2] -= da[1:]
    dx[1:] += db
    return dx, dr


def _dry_growth(
    b: Granulator,
    dt: float,
    trace: list[Step],
    w: _Weights,
    variants: Variations,
    gradient: dict[str, float],
) -> None:
    n = b.case.compartments
    rates, _ = b._balances()
    deposit = (1 - b.dust + b.stuck * b.dust) * b.spray_solids
    first = b.grow(b.count, deposit)[0]
    seed = dt / 2 * w.count
    dx2, dr2 = _flux(b, b.count + dt * first, deposit, seed)
    dx1, dr1 = _flux(b, b.count, deposit, seed + dt * dx2)
    count_seed = w.count
    w.count = count_seed + dx1 + dx2
    scale = np.ones(2 * n + 3)
    scale[:n] = scale[2 * n] = 1e-6
    end = np.concatenate((w.water * (trace[-1][2][:n] > 0), w.energy, np.zeros(3)))
    # Top spray lands entirely in the bed. When no thermal state is seeded,
    # only deposition and nucleation connect these inputs to the particle counts.
    if not end.any() and b.case.nozzle == "top":
        w.water.fill(0)

        def source(p: Granulator) -> float:
            dust = p.case.overspray
            born = ((p.kept - p.stuck) * dust * p.spray_solids + p.seed_feed) * dt
            return float(
                (dr1 + dr2) * (1 - dust + p.stuck * dust) * p.spray_solids
                + born * (count_seed @ p.nuclei)
            )

        for name, (plus, minus, h) in variants.items():
            if name in _DRY or "." in name:
                gradient[name] += (source(plus) - source(minus)) / (2 * h)
        return
    start, terms = backward_euler_adjoint(trace, rates, scale, end)
    w.water, w.energy = start[:n], start[n : 2 * n]

    def evaluate(p: Granulator) -> float:
        local, _ = p._balances()
        value = sum(z @ local(t, y[:, None])[:, 0] for t, z, y in terms)
        born = ((p.kept - p.stuck) * p.dust * p.spray_solids + p.seed_feed) * dt
        return float(
            value
            + (dr1 + dr2) * (1 - p.dust + p.stuck * p.dust) * p.spray_solids
            + born * (count_seed @ p.nuclei)
        )

    _moments(b, w, evaluate, variants, gradient, _DRY)


def _discharge(
    b: Granulator,
    dt: float,
    w: _Weights,
    product: Array,
    recycle: float,
    variants: Variations,
    gradient: dict[str, float],
) -> None:
    cycle = b.case.discharge == "screen-mill"
    selected = b.between if cycle else b.cut
    removable = float((selected * b.count) @ b.m)
    if b.solids <= b.case.bed_mass or removable <= 0:
        return
    passing, _ = b.outlet(b.flow(b.temperature))
    flow = float(passing.sum())
    if flow <= 0:
        return

    # Hold the active capacity constraint fixed while taking local derivatives.
    def limits(p: Granulator, removed: float, opening: float) -> tuple[float, ...]:
        return (
            (p.solids - p.case.bed_mass) / removed,
            p.case.max_discharge / HOUR * dt / (p.solids if cycle else removed),
            1.0,
            opening * dt / p.solids,
        )

    choices = limits(b, removable, flow)
    active = int(np.argmin(choices))
    share = choices[active]
    n = b.case.compartments
    raw = passing / flow * share * removable * n / b.solids
    taken = np.minimum(raw, 1)
    product = product - recycle * b.m
    direct = selected * (product - w.count)
    if cycle:
        direct += b.over * (b.m * (w.count @ b.milled) - w.count)
    value = float(direct @ b.count) + recycle * b.solids
    dw = float(w.water @ b.water) / max(float(b.water.sum()), 1e-300)
    de = float(w.energy @ b.energy) / float(b.energy.sum())
    cost = dw * b.water + de * b.energy
    dmass = -float(cost @ (raw * (raw < 1))) / removable
    if active == 0 or (active == 1 and not cycle):
        dmass = -share * value / removable

    downstream = w.count
    need_flow = active == 3 or bool(cost.any())

    def evaluate(p: Granulator) -> float:
        s = p.between if cycle else p.cut
        removed = float((s * p.count) @ p.m)
        out = p.outlet(p.flow(p.temperature))[0] if need_flow else passing
        total = float(out.sum())
        fraction = limits(p, removed, total)[active]
        term = float((s * p.count) @ (product - downstream)) + recycle * p.solids
        if cycle:
            term += float((p.over * p.count) @ (p.m * (downstream @ p.milled) - downstream))
        loss = np.minimum(out / total * fraction * removed * n / p.solids, 1)
        return float(fraction * term - cost @ loss)

    w.count = w.count + share * direct + dmass * selected * b.m
    for x, z, d in ((b.water, w.water, dw), (b.energy, w.energy, de)):
        ratio = float(taken @ x) / max(float(x.sum()), 1e-300)
        z[:] = (1 - ratio) * z - d * (taken - ratio)
    _moments(b, w, evaluate, variants, gradient, (*_OUT, *_SCREEN, "cut_diameter"))


def _pass_adjoint(
    event: Transfer,
    weights: list[_Weights],
    product: Array,
    recycle: float,
    returned: float,
    variants: dict[str, tuple[Train, Train, float]],
    gradient: dict[str, float],
) -> float:
    """Reverse simultaneous withdrawals, then solve the transposed weir balance.

    Parameters
    ----------
    event : Transfer
        State, duration (s) and transferred masses (kg).
    weights : list
        Chamber adjoints to update in place.
    product : ndarray
        Weights on the product counts.
    recycle : float
        Weight on recycled mass (kg).
    returned : float
        Weight on the fraction returned from the screens.
    variants : dict
        Perturbed trains with half-widths in case units.
    gradient : dict
        Accumulated input derivatives.

    Returns
    -------
    float
        Weight on the return fraction before this pass.
    """
    t, dt, masses = event.train, event.dt, event.masses
    cells = [b.snapshot() for b in t.cells]
    streams = []
    dm = np.zeros_like(masses)
    for k, m in enumerate(masses):
        if not m and t.case.chambers[k].weir == "overflow":
            continue
        donor = k + int(m < 0)
        b = cells[donor]
        top = t.case.chambers[k].weir == "overflow"
        before = b.snapshot()
        x, water, heat = b.withdraw(abs(m), top)
        if k + 1 < len(cells):
            target = weights[k + int(m >= 0)]
            dx = target.count
            dw, de = float(target.water.mean()), float(target.energy.mean())
        elif t.case.discharge == "screen-mill":
            first = weights[0]
            zw, ze = float(first.water.mean()), float(first.energy.mean())
            dr = returned + water * zw + heat * ze + recycle * m
            back = first.count + dr * b.m / m

            def screen(p: Granulator, back: Array = back) -> Array:
                return (
                    p.between * product
                    + (1 - p.between - p.over) * back
                    + p.over * p.m * (p.milled @ back)
                )

            dx = screen(b)
            for name, (plus, minus, h) in variants.items():
                if name in (*_SCREEN, "cut_sharpness"):
                    gradient[name] += float(
                        x @ (screen(plus.cells[-1]) - screen(minus.cells[-1]))
                    ) / (2 * h)
            ratio = float(x @ ((1 - b.between) * b.m) / m)
            dm[k] += ratio * (recycle - dr / m)
            dw, de = ratio * zw, ratio * ze
            returned = 0.0
        else:
            dx, dw, de = product, 0.0, 0.0
        streams.append((k, donor, before, top, dx, dw, de))
    for k, donor, b, top, dx, dw, de in reversed(streams):
        w = weights[donor]
        f = abs(masses[k]) / b.solids
        df = float((dx - w.count) @ b.count)
        w.count = (1 - f) * w.count + f * dx
        n = b.case.compartments
        j = -1 if top else 0
        part = min(f * n, 1)
        for x, z, d in ((b.water, w.water, dw), (b.energy, w.energy, de)):
            total = max(float(x.sum()), 1e-300)
            removed = part * x[j] / total
            avg = float(z @ x) / total
            z[:] = (1 - removed) * z + avg * removed
            z[j] += part * (d - avg)
            if part < 1:
                df += n * x[j] * (d - avg)
        w.count -= df * f / b.solids * b.m
        dm[k] += (1 if masses[k] >= 0 else -1) * df / b.solids
    residual, solids = t._balance(dt)
    error, jac = residual(masses)
    if np.max(abs(error)) > 1e-12 * solids.sum():
        raise ArithmeticError("The weir balance did not converge")
    z = np.linalg.solve(jac.T, -dm)

    def contract(p: Train) -> float:
        return float(z @ p._balance(dt)[0](masses)[0])

    trial = copy(t)
    trial.cells = t.cells.copy()
    for k, (b, w) in enumerate(zip(t.cells, weights, strict=True)):

        def evaluate(p: Granulator, index: int = k) -> float:
            trial.cells[index] = p
            return contract(trial)

        _moments(b, w, evaluate, {}, gradient, ())
        trial.cells[k] = b
    for name, (plus, minus, h) in variants.items():
        if name in ("humidity", "width", "weir_coefficient", "heat_capacity") or "." in name:

            def varied(source: Train) -> float:
                p = copy(source)
                p.returned = t.returned
                p.cells = [_probe(v, b) for v, b in zip(source.cells, t.cells, strict=True)]
                return contract(p)

            gradient[name] += (varied(plus) - varied(minus)) / (2 * h)
    trial.returned += _EPS
    high = contract(trial)
    trial.returned -= 2 * _EPS
    return returned + (high - contract(trial)) / (2 * _EPS)


type System = Train | Granulator


def _cells(run: System) -> list[Granulator]:
    return run.cells if isinstance(run, Train) else [run]


def _replay(start: System, end: System) -> list[Event]:
    events: list[Event] = []
    start.snapshot().advance(end.time, events.append)
    return events


def _median(b: Granulator, x: Array) -> tuple[float, Array]:
    value = b.quantile(x, 0.5)
    if value is None:
        raise ValueError("No product in the selected window")
    mass = x * b.m
    k = int(np.searchsorted(mass.cumsum(), 0.5 * mass.sum(), side="right"))
    fraction = (value * 1e-6 - b.edges[k]) / b.width[k]
    weights = np.full(x.size, 0.5)
    weights[:k] -= 1
    weights[k] -= fraction
    return value, weights * b.m * (1e6 * b.width[k] / mass[k])


def _observe(b: Granulator, key: str) -> tuple[float, _Weights]:
    w = _Weights(np.zeros_like(b.count), np.zeros_like(b.water), np.zeros_like(b.energy))
    if key in ("d50", "d50_std"):
        value, w.count = _median(b, b.count)
    elif key == "bed_mass":
        value, w.count = b.solids, b.m.copy()
    elif key == "moisture":
        value = float(b.water.sum() / b.solids)
        w.water[:] = 1 / b.solids
        w.count = -value * b.m / b.solids
    else:
        value = b.temperature
        capacity = b.solids * b.case.heat_capacity + CL * b.water.sum()
        w.energy[:] = 1 / capacity
        w.water[:] = -CL * value / capacity
        w.count = -value * b.case.heat_capacity * b.m / capacity
    return value, w


def _variants(c: Case) -> dict[str, tuple[System, System, float]]:
    keys = [*_DRY, "bed_mass", "bed_temp", "seed_diameter", "seed_spread"]
    if c.chambers:
        keys = [k for k in keys if k not in ("spray", "air", "air_temp", "diameter")]
        keys.extend(("width", "weir_coefficient"))
        for i in range(len(c.chambers)):
            keys.extend(
                f"{i + 1}.{k}"
                for k in ("velocity", "air_temp", "spray", "weir_height", "length")
            )
    elif c.mode == "continuous":
        keys.extend(_OUT)
        if c.discharge == "classifier":
            keys.append("cut_diameter")
    else:
        keys.remove("seed_feed")
    if c.mode == "continuous" and c.discharge == "screen-mill":
        keys.extend((*_SCREEN, "cut_sharpness"))
    variants = {}
    for key in dict.fromkeys(keys):
        prefix, _, field = key.rpartition(".")
        x = getattr(c.chambers[int(prefix) - 1] if prefix else c, field)
        h = _EPS * max(abs(x), 0.01)
        pair = []
        for value in (x + h, x - h):
            if prefix:
                chambers = c.chambers.copy()
                index = int(prefix) - 1
                chambers[index] = replace(chambers[index], **{field: value})
                pair.append(build(replace(c, chambers=chambers)))
            else:
                pair.append(build(replace(c, **{field: value})))
        variants[key] = (pair[0], pair[1], h)
    return variants


def _bed_value(run: System, key: str) -> float:
    return sum(
        _observe(b, key)[0] for b in (_cells(run) if key == "bed_mass" else _cells(run)[-1:])
    )


def _objective(
    points: list[System], key: str, window: float
) -> tuple[float, list[float], Array]:
    b = _cells(points[-1])[-1]
    production = key in ("product", "product_rate", "product_d50", "recycle_rate")
    weights = window_weights([p.time for p in points], window, increments=production)
    product = np.zeros_like(b.count)
    if key == "recycle_rate":
        value = sum(
            weights[i] * (p.totals["recycled"] - points[i - 1].totals["recycled"])
            for i, p in enumerate(points)
            if i
        ) / (b.time * window / HOUR)
    elif production:
        for i in range(1, len(points)):
            prev, end = points[i - 1], points[i]
            product += weights[i] * (end.product_count - prev.product_count)
        if key == "product_d50":
            value, product = _median(b, product)
        else:
            factor = HOUR / (b.time * window) if key == "product_rate" else 1.0
            value = float(product @ b.m) * factor
            product = b.m * factor
    else:
        values = np.array([_bed_value(p, key) for p in points])
        value = float(weights @ values)
        if key == "d50_std":
            centered = values - value
            value = float(np.sqrt(weights @ centered**2))
            if value <= 1e-12:
                raise ValueError("No size variation in the selected window")
            weights = list(weights * centered / value)
    return value, weights, product


def sensitivities(
    case: Case, output: str = "d50", window: float | None = None
) -> Iterator[dict[str, Any]]:
    """Stream progress and the finite-time derivative of one objective.

    Parameters
    ----------
    case : Case
        Validated operating conditions in public units.
    output : str
        Bed statistic, product mass (kg), rate (kg/h) or median (µm).
    window : float, optional
        Fraction of the run to average. Zero selects the terminal bed state.

    Yields
    ------
    dict
        Progress or objective value and derivatives in public units per input unit.
    """
    if window is None:
        window = 0.25 if case.mode == "continuous" else 0
    production = output in ("product", "product_rate", "product_d50", "recycle_rate")
    if output not in ("bed_mass", "bed_temp", "d50", "moisture", "d50_std") and not production:
        raise ValueError("Unknown sensitivity output")
    if (
        type(window) not in (int, float)
        or not 0 <= window <= 1
        or (output == "recycle_rate" and case.discharge != "screen-mill")
        or (output == "d50_std" and not window)
        or (production and (not window or case.mode != "continuous"))
    ):
        raise ValueError("Choose a valid window for this output")
    run = build(case)
    count = ceil(case.duration / case.interval - 1e-9)
    points = [run.snapshot()]
    for i in range(1, count + 1):
        run.advance(min(i * case.interval, case.duration) * HOUR)
        points.append(run.snapshot())
        yield {"progress": i / (2 * count)}
    value, weights, product = _objective(points, output, window)
    variants = _variants(case)
    gradient = dict.fromkeys(variants, 0.0)
    seeds = [
        _Weights(np.zeros_like(b.count), np.zeros_like(b.water), np.zeros_like(b.energy))
        for b in _cells(run)
    ]
    local: list[Variations] = []
    trains = {}
    inputs = {}
    for k in range(len(seeds)):
        local.append({})
        for name, (plus, minus, h) in variants.items():
            prefix, _, field = name.rpartition(".")
            inputs[name] = getattr(case.chambers[int(prefix) - 1] if prefix else case, field)
            if isinstance(plus, Train) and isinstance(minus, Train):
                trains[name] = (plus, minus, h)
            a, b = _cells(plus)[k], _cells(minus)[k]
            if a.case != b.case:
                local[k][name] = (a, b, h)

    def observe(i: int) -> None:
        if production or not weights[i]:
            return
        for k, bed in enumerate(_cells(points[i])):
            if k != len(seeds) - 1 and output != "bed_mass":
                continue
            w = seeds[k]
            _, seed = _observe(bed, output)
            w.count += weights[i] * seed.count
            w.water += weights[i] * seed.water
            w.energy += weights[i] * seed.energy
            if output == "bed_temp":
                gradient["heat_capacity"] -= (
                    weights[i] * bed.solids * bed.temperature * seed.energy[0]
                )

    previous = -1
    returned = 0.0
    for i, event in reverse_segments(points, _replay):
        if previous != i:
            observe(i)
            yield {"progress": 1 - (i / (2 * count))}
            previous = i
        recycle = weights[i] * HOUR / (run.time * window) if output == "recycle_rate" else 0.0
        if isinstance(event, Transfer):
            returned = _pass_adjoint(
                event, seeds, weights[i] * product, recycle, returned, trains, gradient
            )
        else:
            k, dt, grown = event.index, event.dt, event.grown
            if grown is not None:
                _discharge(
                    grown, dt, seeds[k], weights[i] * product, recycle, local[k], gradient
                )
            _dry_growth(event.before, dt, event.steps, seeds[k], local[k], gradient)
    observe(0)
    for w, changes in zip(seeds, local, strict=True):
        for name, (a, b, h) in changes.items():
            gradient[name] += float(
                w.count @ (a.count - b.count) + w.energy @ (a.energy - b.energy)
            ) / (2 * h)
    if not np.isfinite(list(gradient.values())).all():
        raise ArithmeticError("Non-finite transient gradient")
    result: Sensitivities = {
        "inputs": inputs,
        "gradients": {output: gradient},
        "method": "transient adjoint",
    }
    yield {"sensitivities": result, "value": value, "window": window}
