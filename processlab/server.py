"""Loopback HTTP server for the three models and their tabbed dashboard.

Each app lives under its own prefix: /spraydryer/, /granulator/ and /beltdryer/
serve the pages and <prefix>api/ the solvers. A POST streams its records as
newline-delimited JSON.
"""

import argparse
import json
from collections.abc import Callable
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from pathlib import Path
from threading import BoundedSemaphore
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


WEB = Path(__file__).with_name("web")
TYPES = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".css": "text/css",
    ".json": "application/json",
    ".txt": "text/plain",
}
# Tab order. Each package has an api module that fits App.
APPS: dict[str, App] = {
    name: import_module(f"{__package__}.{name}.api")
    for name in ("spraydryer", "granulator", "beltdryer")
}
RUNS = {name: BoundedSemaphore(2) for name in APPS}


def encode(data: Any) -> bytes:
    """Write data as compact JSON.

    Parameters
    ----------
    data : Any
        Nested dicts, lists, strings and finite numbers.

    Returns
    -------
    bytes
        The JSON text in UTF-8.

    Raises
    ------
    ValueError
        If a number is infinite or not a number.
    """
    return json.dumps(data, allow_nan=False, separators=(",", ":")).encode()


def asset(path: str) -> Path | None:
    """Find the file of a URL path below web/.

    Pages lie one folder deep, so deeper paths, hidden files and steps
    upwards are not served.

    Parameters
    ----------
    path : str
        URL path without the leading slash and the query. A path that is empty
        or ends in a slash means index.html.

    Returns
    -------
    Path or None
        The file, or None if the path is not a served file.
    """
    parts = path.split("/")
    if parts[-1] == "":
        parts[-1] = "index.html"
    if len(parts) > 2 or any(part.startswith(".") for part in parts):
        return None
    file = WEB.joinpath(*parts)
    return file if file.suffix in TYPES and file.is_file() else None


class Handler(BaseHTTPRequestHandler):
    """Serve the pages, the defaults and the runs of all apps."""

    def respond(self, status: int, content_type: str, body: bytes) -> None:
        """Send a complete response.

        Parameters
        ----------
        status : int
            HTTP status code.
        content_type : str
            Media type of the body, without the charset.
        body : bytes
            Content in UTF-8.
        """
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, status: int, message: str) -> None:
        """Log a rejected request and answer with {"error": message}.

        Parameters
        ----------
        status : int
            HTTP status code.
        message : str
            Reason, shown to the user by the page.
        """
        self.log_message("Rejected %s: %s", self.path, message)
        self.respond(status, "application/json", encode({"error": message}))

    def do_GET(self) -> None:
        """Serve a page file or the defaults of an app."""
        path = self.path.partition("?")[0].removeprefix("/")
        if path in APPS:  # relative links need the trailing slash
            self.send_response(308)
            self.send_header("Location", f"/{path}/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        name, _, rest = path.partition("/")
        file = asset(path)
        if name in APPS and rest == "api/default":
            self.respond(200, "application/json", encode(APPS[name].defaults()))
        elif file:
            self.respond(200, TYPES[file.suffix], file.read_bytes())
        else:
            self.error(404, "Unknown resource")

    def do_POST(self) -> None:
        """Check a case and answer with a preview or the stream of its run."""
        name, _, rest = self.path.removeprefix("/").partition("/")
        route = rest.removeprefix("api/")
        app = APPS.get(name)
        if not app or not rest.startswith("api/") or route not in app.ROUTES:
            self.error(404, "Unknown resource")
            return
        if self.headers.get_content_type() != "application/json":
            self.error(415, "Expected application/json")
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 32768:
                raise ValueError("Expected 1–32768 bytes")
            answer = app.start(route, json.loads(self.rfile.read(size)))
        except (ValueError, TypeError, RecursionError) as exc:
            self.error(400, str(exc))
            return
        if not callable(answer):
            self.respond(200, "application/json", encode(answer))
            return
        if not RUNS[name].acquire(blocking=False):
            self.error(429, "Two runs already active")
            return

        def send(record: Record) -> None:
            self.wfile.write(encode(record) + b"\n")

        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            answer(send, self.log_message)
        except (BrokenPipeError, ConnectionResetError):
            self.log_message("Disconnected from %s", name)
        finally:
            RUNS[name].release()


class Server(ThreadingHTTPServer):
    """Threaded server with a queue long enough for a page that loads all scripts at once."""

    # The default of 5 resets connections when browsers fetch all scripts at once.
    request_queue_size = 128


def main() -> None:
    """Serve the dashboard on the loopback interface until interrupted."""
    import torch

    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with Server(("127.0.0.1", args.port), Handler) as server:
        print(f"Process lab at http://127.0.0.1:{server.server_port}", flush=True)
        with suppress(KeyboardInterrupt):
            server.serve_forever()
