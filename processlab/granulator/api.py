"""Granulator behind the shared server. One POST streams the grid and successive snapshots."""

from dataclasses import asdict
from time import monotonic
from typing import Any

from ..common.api import Log, Record, Send, Stream
from ..common.designs import design_records
from .adjoint import sensitivities
from .case import CHAMBER_LIMITS, LIMITS, Case, Chamber
from .designs import designs
from .train import Train, build

TITLE = "Granulator"
ROUTES = ("run", "adjoint")


def defaults() -> Record:
    """Return the starting case, input limits and designs, shared with the standalone build.

    Returns
    -------
    dict
        The default case and chamber, the limits of both and the designs by key, as
        JSON data.
    """
    return {
        "case": Case().json(),
        "chamber": asdict(Chamber()),
        "limits": LIMITS,
        "chamber_limits": CHAMBER_LIMITS,
        "designs": design_records(designs()),
    }


def start(route: str, data: Any) -> Stream:
    """Check a case and return the function that streams its run.

    Parameters
    ----------
    route : str
        Run a case or differentiate one finite-time objective.
    data : Any
        The parsed JSON case, or a case with its output and averaging window.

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
    if route == "adjoint":
        if not isinstance(data, dict) or "case" not in data:
            raise ValueError("Expected a sensitivity request with a case")
        case = Case.read(data["case"])

        def differentiate(send: Send, log: Log) -> None:
            try:
                for record in sensitivities(
                    case, data.get("output", "d50"), data.get("window")
                ):
                    send(record)
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                log("Adjoint failed: %s", exc)
                send({"error": str(exc)})

        return differentiate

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
