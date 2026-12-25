"""Granulator behind the shared server. One POST streams the grid and successive snapshots."""

from __future__ import annotations

from dataclasses import asdict
from time import monotonic
from typing import TYPE_CHECKING, Any

from .case import CHAMBER_LIMITS, LIMITS, Case, Chamber
from .designs import designs
from .train import Train, build

if TYPE_CHECKING:  # server imports this module
    from ..server import Log, Record, Send, Stream

TITLE = "Granulator"
ROUTES = ("run",)


def defaults() -> Record:
    """Return the starting case, input limits and designs, shared with the standalone build.

    Returns
    -------
    dict
        The default case and chamber, the limits of both and the designs by key, as
        JSON data.
    """
    presets = {
        key: {"name": name, "description": description, "case": case.json()}
        for key, (name, description, case) in designs().items()
    }
    return {
        "case": Case().json(),
        "chamber": asdict(Chamber()),
        "limits": LIMITS,
        "chamber_limits": CHAMBER_LIMITS,
        "designs": presets,
    }


def start(route: str, data: Any) -> Stream:
    """Check a case and return the function that streams its run.

    Parameters
    ----------
    route : str
        Path below <prefix>api/. Only "run" exists, so it is not read.
    data : Any
        The parsed JSON case.

    Returns
    -------
    callable
        Function of ``send`` and ``log`` that sends the grid and case, then one
        record per snapshot. A failed step is sent as an error record.

    Raises
    ------
    ValueError
        If the case is not valid.
    """
    case = Case.read(data)
    run = build(case)

    def stream(send: Send, log: Log) -> None:
        """Run the case and send its records.

        Parameters
        ----------
        send : callable
            Writes one record to the client.
        log : callable
            Writes a line to the server log, with printf-style arguments.
        """
        begin = monotonic()

        def steps() -> int:
            # A train counts steps in its chambers, as js/granulator/worker.mjs reads them.
            return run.cells[0].steps if isinstance(run, Train) else run.steps

        send({"grid": run.grid(), "case": case.json()})
        try:
            for frame in run.frames():
                send(frame)
            log("Completed %d steps in %.2fs", steps(), monotonic() - begin)
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            log("Step %d failed: %s", steps() + 1, exc)
            send({"error": f"Step {steps() + 1} failed. {exc}"})

    return stream
