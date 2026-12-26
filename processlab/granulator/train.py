"""Horizontal granulator: fluidized chambers in a row, joined by overflow or underflow weirs.

Every chamber is a bed of its own with its size distribution, air and spray.
Solids pass from chamber to chamber over or under the weirs. The stream over
the last weir is the product, or goes to the screens and the mill.
"""

from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass, replace
from math import ceil, pi, sqrt
from typing import Any

import numpy as np

from ..gas import GRAVITY, density
from .case import Case
from .model import HOUR, Array, BedStep, Granulator
from .physics import PACKED_VOIDAGE

STEP = 60.0  # longest time the chambers advance between exchanges over the weirs, s
SHARE = 0.1  # largest share of a chamber that one exchange passes over a weir


@dataclass
class Transfer:
    """State and transferred masses (kg) for one weir exchange of duration dt (s)."""

    train: "Train"
    dt: float
    masses: Array


type Event = BedStep | Transfer


class Train:
    """A horizontal granulator: one Granulator per chamber, coupled by the weirs.

    Parameters
    ----------
    case : Case
        A checked case with at least one chamber.
    """

    def __init__(self, case: Case) -> None:
        c = self.case = case
        length = sum(chamber.length for chamber in c.chambers)
        self.cells = []
        for k, chamber in enumerate(c.chambers):
            area = chamber.length * c.width
            flux = chamber.velocity * density(chamber.air_temp, c.humidity) / (1 + c.humidity)
            cell = Granulator(
                replace(
                    c,
                    chambers=[],
                    discharge="screen-mill",
                    diameter=sqrt(4 * area / pi),
                    air=flux * area * HOUR,
                    air_temp=chamber.air_temp,
                    spray=chamber.spray,
                    bed_mass=c.bed_mass * chamber.length / length,
                    wall_loss=c.wall_loss * chamber.length / length,
                    seed_feed=c.seed_feed if k == 0 else 0,
                )
            )
            cell.discharging = False  # the weirs move the solids
            self.cells.append(cell)
        first = self.cells[0]
        self.product_count = np.zeros_like(first.count)
        self.totals = dict.fromkeys(("product", "recycled", "milled"), 0.0)
        self.returned = 0.0  # share of the last stream that the screens returned
        self.passed = np.zeros(len(self.cells))  # kg over each weir since the last report
        self.last = dict(self.totals), 0.0, self.product_count.copy()
        self.time = 0.0

    def snapshot(self) -> "Train":
        """Copy the chambers and the evolving state of their connections.

        Returns
        -------
        Train
            Independent checkpoint for advancing or replaying the train.
        """
        train = copy(self)
        train.cells = [cell.snapshot() for cell in self.cells]
        train.product_count = self.product_count.copy()
        train.totals = self.totals.copy()
        train.passed = self.passed.copy()
        return train

    def transfers(self, dt: float) -> Array:
        """Solids passed over each weir in one exchange step (kg), all weirs solved together.

        Fluidized solids are treated as a liquid. An overflow weir passes
        2/3 C ρ b √(2g) h^1.5 with the bed level h above its crest. A gap under a
        weir passes C b s √(2 ρ0 Δp) with the difference in bed weight per area
        Δp between the two chambers, in either direction. The step is implicit:
        each weir passes its flow at the end of the step times dt, with the
        levels that all transfers and the return from the screens leave behind.
        A steady throughput then holds the heads that the weir laws give for
        it, whatever the step. Newton's method solves for the masses, with the
        law of a gap inverted to Δp = (m / (C b s dt))² / (2 ρ0), which has no
        root singularity at level beds.

        Parameters
        ----------
        dt : float
            Step length (s).

        Returns
        -------
        ndarray
            Mass passed by each weir (kg). Negative if solids go back through a gap.
        """
        residual, solids = self._balance(dt)
        n = len(self.cells)
        m = np.zeros(n)
        value, slope = residual(m)
        for _ in range(50):
            size = float(np.abs(value).max())
            if size <= 1e-12 * solids.sum():
                break
            change = np.linalg.solve(slope, -value)
            for _ in range(30):  # halve the step until the residual falls
                trial, gradient = residual(m + change)
                if np.abs(trial).max() < size:
                    break
                change /= 2
            m, value, slope = m + change, trial, gradient
        return m

    def _balance(self, dt: float) -> tuple[Callable[[Array], tuple[Array, Array]], Array]:
        """Freeze the weir data for the forward and transposed solves.

        Parameters
        ----------
        dt : float
            Exchange step (s).

        Returns
        -------
        callable
            Residual (kg) and its Jacobian at given transfer masses (kg).
        ndarray
            Initial chamber masses (kg).
        """
        c = self.case
        n = len(self.cells)
        solids = np.array([cell.solids for cell in self.cells])
        area = np.array([cell.section for cell in self.cells])
        # after[k] = solids[k] + (moves @ m)[k]
        moves = -np.eye(n) + np.eye(n, k=-1)
        moves[0, -1] += self.returned
        over = np.array([chamber.weir == "overflow" for chamber in c.chambers])
        rise, crest, factor = np.zeros(n), np.zeros(n), np.zeros(n)
        for k, (chamber, cell) in enumerate(zip(c.chambers, self.cells, strict=True)):
            if over[k]:
                gas = cell.flow(cell.temperature)
                bulk = c.particle_density * (1 - gas["voidage"])
                rise[k], crest[k] = gas["height"] / solids[k], chamber.weir_height
                factor[k] = 2 / 3 * c.weir_coefficient * bulk * c.width * sqrt(2 * GRAVITY) * dt
            else:
                bulk = c.particle_density * (1 - PACKED_VOIDAGE)
                passage = (
                    c.weir_coefficient * c.width * chamber.weir_height * sqrt(2 * bulk) * dt
                )
                # Scales the pressure difference to the mass that would level the beds.
                factor[k] = GRAVITY * (1 / area[k] + 1 / area[k + 1]) * passage**2
        # weight[k] @ after is the mass that would level the beds on both sides of gap k.
        weight = np.zeros((n, n))
        for k in range(n):
            if not over[k]:
                weight[k, k], weight[k, k + 1] = 1 / area[k], -1 / area[k + 1]
                weight[k] /= 1 / area[k] + 1 / area[k + 1]

        def residual(m: Array) -> tuple[Array, Array]:
            after = solids + moves @ m
            head = np.maximum(rise * after - crest, 0)
            value = np.where(over, m - factor * head**1.5, weight @ after - m * abs(m) / factor)
            slope = np.where(
                over[:, None],
                np.eye(n) - (1.5 * factor * np.sqrt(head) * rise)[:, None] * moves,
                weight @ moves - np.diag(2 * abs(m) / factor),
            )
            return value, slope

        return residual, solids

    def exchange(self, dt: float, record: Callable[[Transfer], None] | None = None) -> None:
        """Move solids over the weirs for one step.

        The step is split so that no weir passes more than SHARE of the
        smallest chamber at once, since each stream has the composition of its
        chamber at the start of the pass.

        Parameters
        ----------
        dt : float
            Step length (s).
        record : callable, optional
            Receive the accepted operations during replay.
        """
        least = min(cell.solids for cell in self.cells)
        passes = max(ceil(float(np.abs(self.transfers(dt)).max()) / (SHARE * least)), 1)
        for _ in range(passes):
            masses = self.transfers(dt / passes)
            if record is not None:
                record(Transfer(self.snapshot(), dt / passes, masses))
            self.transfer(masses)

    def transfer(self, masses: Array) -> None:
        """Pass the given masses over the weirs, screen the last stream and return its rest.

        Parameters
        ----------
        masses : ndarray
            Mass passed by each weir (kg), negative for solids going back through a gap.
        """
        c = self.case
        final = len(self.cells) - 1
        streams = [
            self.cells[k + (mass < 0)].withdraw(abs(mass), c.chambers[k].weir == "overflow")
            if mass
            else None
            for k, mass in enumerate(masses)
        ]
        for k, (mass, stream) in enumerate(zip(masses, streams, strict=True)):
            if stream is None:
                continue
            self.passed[k] += mass
            if mass < 0:  # back through the gap
                self.cells[k].receive(*stream)
                continue
            count, water, heat = stream
            if k < final:
                self.cells[k + 1].receive(count, water, heat)
                continue
            cell = self.cells[k]
            product = count
            if c.discharge == "screen-mill":
                # Screen the stream. Fines return as they are, oversize returns milled.
                product = cell.between * count
                oversize = cell.over * count
                milled = float(oversize @ cell.m)
                back = count - product - oversize + milled * cell.milled
                self.returned = float(back @ cell.m) / mass
                self.cells[0].receive(back, self.returned * water, self.returned * heat)
                self.totals["milled"] += milled
                self.totals["recycled"] += self.returned * mass
            self.product_count += product
            self.totals["product"] += float(product @ cell.m)

    def advance(self, until: float, record: Callable[[Event], None] | None = None) -> None:
        """Advance the chambers to a time, exchanging solids at least every STEP seconds.

        Parameters
        ----------
        until : float
            End time (s).
        record : callable, optional
            Receive the accepted operations during replay.
        """
        steps = ceil((until - self.time) / STEP - 1e-9)
        dt = (until - self.time) / max(steps, 1)
        for i in range(steps):
            for k, cell in enumerate(self.cells):
                cell.advance(self.time + (i + 1) * dt, record, k)
            self.exchange(dt, record)
        self.time = until

    def report(self) -> dict[str, Any]:
        """Return the current state of the train and of each chamber.

        Rates are means since the previous report, which this call replaces.

        Returns
        -------
        dict
            The record of the last chamber with hold-up, flows, errors and warnings of
            the whole train, and the chamber records under "chambers".
        """
        c = self.case
        before, since, counted = self.last
        span = (self.time - since) / HOUR
        product = self.product_count - counted
        rates = {
            key: (self.totals[key] - before[key]) / span if span > 0 else 0.0
            for key in self.totals
        }
        chambers = []
        for k, (chamber, cell) in enumerate(zip(c.chambers, self.cells, strict=True)):
            record = cell.report()
            record |= {
                "name": chamber.name,
                "air": cell.air * HOUR,
                "spray": chamber.spray,
                "weir": chamber.weir,
                "weir_height": chamber.weir_height,
                "length": chamber.length,
                "transfer": float(self.passed[k]) / span if span > 0 else 0.0,
            }
            chambers.append(record)
        self.passed[:] = 0
        self.last = dict(self.totals), self.time, self.product_count.copy()
        last = self.cells[-1]
        solids = sum(r["bed_mass"] for r in chambers)
        errors = {
            key: max((r["errors"][key] for r in chambers), key=abs)
            for key in ("solids", "water", "energy")
        }
        # Whole train: start, spray and seeds against holdup, product and lost dust.
        fed = sum(
            cell.start["solids"] + cell.totals["sprayed"] + cell.totals["seeds"]
            for cell in self.cells
        )
        lost = sum(cell.totals["dust_lost"] for cell in self.cells)
        errors["train"] = (solids + self.totals["product"] + lost - fed) / fed
        frame = dict(chambers[-1])
        frame |= {
            "bed_mass": solids,
            "sprayed": sum(r["sprayed"] for r in chambers),
            "evaporation": sum(r["evaporation"] for r in chambers),
            "dust_lost": lost,
            "product": self.totals["product"],
            "product_rate": rates["product"],
            "recycle_rate": rates["recycled"],
            "milled_rate": rates["milled"],
            "product_d50": last.quantile(product, 0.5),
            "product_q3": last.density(product),
            "errors": errors,
            "warnings": [f"{r['name']}: {w}" for r in chambers for w in r["warnings"]],
            "chambers": chambers,
        }
        return frame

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
        """Return the size grid, which all chambers share.

        Returns
        -------
        dict
            Class diameters, edges and widths (µm).
        """
        return self.cells[0].grid()


def build(case: Case) -> Train | Granulator:
    """Build the model for a case: a row of chambers or one vessel.

    Parameters
    ----------
    case : Case
        A checked case.

    Returns
    -------
    Train or Granulator
        A Train if the case has chambers, else a Granulator.
    """
    return Train(case) if case.chambers else Granulator(case)
