"""Contracts between an app and the streaming HTTP server."""

from collections.abc import Callable
from typing import Any, Protocol

# One record of a stream, and the function that writes it to the client.
Record = dict[str, Any]
Send = Callable[[Record], None]
# Writes a line to the server log, with printf-style arguments.
Log = Callable[..., None]
# Runs a checked case and sends its records.
Stream = Callable[[Send, Log], None]


class App(Protocol):
    """What the api module of an app offers to the server.

    Attributes
    ----------
    TITLE : str
        Name on the tab.
    ROUTES : tuple of str
        Paths below <prefix>api/ that accept a POST.
    """

    TITLE: str
    ROUTES: tuple[str, ...]

    def defaults(self) -> Record:
        """Return the starting case, the input limits and the designs.

        Returns
        -------
        dict
            Data that the page loads once, as JSON.
        """
        ...

    def start(self, route: str, data: Any) -> Record | Stream:
        """Check a case and prepare its run.

        Parameters
        ----------
        route : str
            One of ROUTES.
        data : Any
            The parsed JSON body of the request.

        Returns
        -------
        dict or callable
            A complete answer, or the function that streams the run.

        Raises
        ------
        ValueError
            If the case is not valid. The message goes to the client.
        """
        ...
