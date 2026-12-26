"""Tests of the granulator app behind the shared server."""

import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from processlab.granulator.case import Case
from processlab.server import Handler


@pytest.fixture
def request_json():
    """Serve the dashboard on a free port and yield a function that sends requests."""
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, args=(0.02,))
        worker.start()

        def send(path, case=None, expected=200):
            """GET a path, or POST a case to it, check the status and return the body."""
            if not path.startswith("/common/"):
                path = "/granulator" + path  # the app under test
            conn = HTTPConnection(*server.server_address, timeout=30)
            try:
                if case is None:
                    conn.request("GET", path)
                else:
                    conn.request(
                        "POST", path, json.dumps(case), {"Content-Type": "application/json"}
                    )
                response = conn.getresponse()
                assert response.status == expected
                return response.read()
            finally:
                conn.close()

        try:
            yield send
        finally:
            server.shutdown()
            worker.join()


def test_assets_defaults_and_stream(request_json):
    """Check the page files, the defaults and a short streamed run."""
    html = request_json("/")
    assert html.index(b"ui.js") < html.index(b"backend.js") < html.index(b"app.js")
    assert b"api.defaults" in request_json("/backend.js")
    assert b"lineChart" in request_json("/common/ui.js")
    assert b"d3js.org" in request_json("/common/d3.min.js")
    defaults = json.loads(request_json("/api/default"))
    assert defaults["case"] == Case().json()
    assert {
        "batch",
        "bottom",
        "classifier",
        "cycle",
        "oscillating",
        "wet",
        "chambers",
        "gaps",
    } <= defaults["designs"].keys()
    case = defaults["case"] | {"duration": 0.2, "interval": 0.05, "classes": 80}
    header, *frames = map(json.loads, request_json("/api/run", case).splitlines())
    assert header["case"] == case
    assert len(header["grid"]["diameters"]) == 80
    assert [round(f["time"], 6) for f in frames] == [0, 0.05, 0.1, 0.15, 0.2]
    assert len(frames[-1]["q3"]) == 80 and frames[-1]["product_q3"] is None
    assert max(abs(e) for e in frames[-1]["errors"].values()) < 1e-9


def test_designs_run_briefly(request_json):
    """Check that every design runs for a short time."""
    for entry in json.loads(request_json("/api/default"))["designs"].values():
        case = entry["case"] | {"duration": 0.1, "interval": 0.05}
        assert entry["name"] and entry["description"]
        header, *frames = map(json.loads, request_json("/api/run", case).splitlines())
        assert header["case"] == case
        assert frames[-1]["time"] == pytest.approx(0.1)


def test_reject_invalid_requests(request_json):
    """Check that invalid cases and unknown paths are refused."""
    assert "error" in json.loads(request_json("/api/run", {"spray": -1}, 400))
    assert "error" in json.loads(request_json("/api/run", {"feed": 1}, 400))
    assert "error" in json.loads(request_json("/api/run", {"mode": "fed-batch"}, 400))
    assert "error" in json.loads(request_json("/api/run", {"classes": 50.5}, 400))
    assert "error" in json.loads(request_json("/api/run", {"seed_diameter": 1990}, 400))
    assert "error" in json.loads(request_json("/../case.py", expected=404))
    assert "error" in json.loads(request_json("/api/mesh", {}, 404))


def test_chamber_run_ends_without_a_server_error(request_json, capfd):
    """A train of chambers logs its step count after the last frame."""
    case = json.loads(request_json("/api/default"))["designs"]["chambers"]["case"]
    *_, last = map(
        json.loads,
        request_json("/api/run", case | {"duration": 0.1, "interval": 0.05}).splitlines(),
    )
    assert "error" not in last
    log = capfd.readouterr().err
    assert "Completed" in log and "Traceback" not in log


def test_adjoint_route(request_json):
    """Stream progress and the final sensitivities separately from simulation frames."""
    data = {"case": {"duration": 0.05}, "output": "bed_mass"}
    records = list(map(json.loads, request_json("/api/adjoint", data).splitlines()))
    assert records[0]["progress"] == 0.5
    assert records[-1]["value"] == pytest.approx(15.3)
    assert records[-1]["sensitivities"]["gradients"]["bed_mass"]["spray"] == pytest.approx(
        0.015
    )
    for invalid in ({"window": "all"}, {"output": "missing"}, {"output": "product"}):
        assert "error" in json.loads(request_json("/api/adjoint", data | invalid))
