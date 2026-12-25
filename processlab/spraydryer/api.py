"""Spray dryer behind the shared server. One POST streams the mesh and successive snapshots."""

from collections.abc import Callable
from time import monotonic
from typing import Any

from .case import LIMITS, Case
from .designs import designs, starting_case
from .mesh import build_mesh
from .model import Dryer
from .steady import records

TITLE = "Spray dryer"
ROUTES = ("mesh", "run", "run?progress=1", "steady")
PROGRESS_INTERVAL = 0.3


def defaults() -> dict[str, Any]:
    """Collect the starting case, input limits and designs, shared with the standalone build.

    Returns
    -------
    dict
        The keys "case", "omitted", "limits" and "designs".
    """
    presets = {
        key: {"name": name, "description": description, "case": case.json()}
        for key, (name, description, case) in designs().items()
    }
    return {
        "case": starting_case().json(),
        "omitted": Case().json(),  # values for fields left out of a case file
        "limits": LIMITS,
        "designs": presets,
    }


def start(
    route: str, data: Any
) -> dict[str, Any] | Callable[[Callable[[dict[str, Any]], None], Callable[..., None]], None]:
    """Check a case. Return the mesh for a preview, or the function that streams a run.

    Parameters
    ----------
    route : str
        One of ROUTES.
    data : Any
        Parsed JSON of the case.

    Returns
    -------
    dict or callable
        For "mesh" the grid and the case. Otherwise a function of send and log that
        streams the run.

    Raises
    ------
    ValueError
        If the case is invalid.
    """
    case = Case.read(data)
    mesh = build_mesh(case)
    header = {"grid": mesh.grid(), "case": case.json()}
    if route == "mesh":
        return header
    steady = route == "steady"
    live = route == "run?progress=1"

    def stream(send: Callable[[dict[str, Any]], None], log: Callable[..., None]) -> None:
        begin = last = monotonic()
        send(header | ({"steady": True} if steady else {}))
        log(
            "Starting %d rings × %d rows, %s",
            *mesh.volume.shape[::-1],
            "steady" if steady else f"dt={case.dt:g}",
        )
        if steady:
            try:
                count = 0
                for count, record in enumerate(records(mesh, case), 1):  # noqa: B007 (logged below)
                    send(record)
                log("Steady after %d records in %.2fs", count, monotonic() - begin)
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                log("Steady solve failed: %s", exc)
                send({"error": f"Steady solve failed. {exc}"})
            return

        def progress(dryer: Dryer, steps: int) -> None:
            nonlocal last
            now = monotonic()
            if now - last >= PROGRESS_INTERVAL:
                send({"progress": dryer.report(), "steps": steps})
                last = now

        run = None
        try:
            run = Dryer(mesh, case)
            for frame in run.frames(progress if live else None):
                send(frame)
                last = monotonic()
            log("Completed %d steps in %.2fs", run.steps, monotonic() - begin)
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            where = f"Step {run.steps + 1}" if run else "Mesh initialization"
            log("%s failed: %s", where, exc)
            send({"error": f"{where} failed. {exc}"})

    return stream
