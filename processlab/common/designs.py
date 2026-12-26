"""Design records consumed by the server and standalone dashboards."""

from collections.abc import Mapping
from typing import Any, Protocol


class JsonCase(Protocol):
    """Case that can be serialized for a dashboard."""

    def json(self) -> dict[str, Any]:
        """Serialize the case in its public units.

        Returns
        -------
        dict
            Case fields as JSON-ready data.
        """
        ...


def design_records(
    designs: Mapping[str, tuple[str, str, JsonCase]],
) -> dict[str, dict[str, Any]]:
    """Serialize designs in the format expected by the dashboards.

    Parameters
    ----------
    designs : mapping
        Display name, description and case for each design key.

    Returns
    -------
    dict
        JSON-ready design records keyed by design ID.
    """
    return {
        key: {"name": name, "description": description, "case": case.json()}
        for key, (name, description, case) in designs.items()
    }
