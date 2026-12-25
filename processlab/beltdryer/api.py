"""Belt dryer behind the shared server.

One POST streams the grid, one frame per station and a summary.
"""

from collections.abc import Callable
from dataclasses import asdict
from time import monotonic
from typing import Any

from .adjoint import Adjoint
from .case import ECONOMICS_LIMITS, LIMITS, ZONE_LIMITS, Case, Zone
from .designs import designs
from .model import Belt

TITLE = "Belt dryer"
ROUTES = ("run", "adjoint")


def defaults() -> dict[str, Any]:
    """Collect the starting case, input limits and designs, shared with the standalone build.

    Returns
    -------
    dict
        JSON-ready case, zone, limits and designs.
    """
    presets = {
        key: {"name": name, "description": description, "case": case.json()}
        for key, (name, description, case) in designs().items()
    }
    return {
        "case": Case().json(),
        "zone": asdict(Zone()),
        "limits": LIMITS,
        "zone_limits": ZONE_LIMITS,
        "economics_limits": ECONOMICS_LIMITS,
        "designs": presets,
    }


def start(
    route: str, data: Any
) -> Callable[[Callable[[dict[str, Any]], object], Callable[..., object]], None]:
    """Check a case and return the function that streams its solution.

    Parameters
    ----------
    route : str
        One of `ROUTES`. ``"adjoint"`` also computes sensitivities.
    data : object
        Decoded JSON of the case.

    Returns
    -------
    callable
        Function ``stream(send, log)``. It passes each record to `send` and
        messages with their arguments to `log`.

    Raises
    ------
    ValueError
        If the case is invalid.
    """
    case = Case.read(data)
    run = Adjoint(case) if route == "adjoint" else Belt(case)

    def stream(send: Callable[[dict[str, Any]], object], log: Callable[..., object]) -> None:
        begin = monotonic()
        send({"grid": run.grid(), "case": case.json()})
        try:
            count = 0
            for count, record in enumerate(run.records(), 1):  # noqa: B007, logged below
                send(record)
            log("Completed %d stations in %.2fs", count, monotonic() - begin)
        except (
            ArithmeticError,
            ValueError,
            RuntimeError,
        ) as exc:  # LinAlgError is a ValueError
            log("Solve failed: %s", exc)
            send({"error": f"Solve failed. {exc}"})

    return stream
