"""HTTP interface of the local server for the spray dryer."""

import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from processlab.server import Handler


@pytest.fixture
def request_json():
    """Serve on a free port and yield a function that sends one request."""
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, args=(0.02,))
        worker.start()

        def send(path, case=None, expected=200):
            """GET the path, or POST the case to it, and return the body."""
            if not path.startswith("/common/"):
                path = "/spraydryer" + path  # the app under test
            conn = HTTPConnection(*server.server_address, timeout=10)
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


def test_case_round_trip_and_stream(request_json):
    """The page, mesh preview and run stream work for a two-inlet case."""
    html = request_json("/")
    assert html.index(b"workspace.js") < html.index(b"app.js")
    assert html.index(b"sensitivity.js") < html.index(b"app.js")
    assert b"unit/%" in request_json("/common/sensitivity.js")
    assert b"browserWorkspace" in request_json("/common/workspace.js")
    assert b"d3js.org" in request_json("/common/d3.min.js")
    demo = json.loads(request_json("/jet.json"))
    assert json.loads(request_json("/api/mesh", demo))["case"]["duration"] == 2
    case = json.loads(request_json("/api/default"))["omitted"]
    case.update(duration=0.025, nr=6, nz=9, trajectory_step=0)
    patches = case["patches"]
    next(p for p in patches if p["kind"] == "atomizer")["name"] = "Spray head"
    first = next(p for p in patches if p["kind"] == "gas_inlet")
    first["outer"] = 0.42
    patches.append(
        {**first, "name": "Cold air", "inner": 0.42, "outer": 1, "air_temp": 30, "air": 0.05}
    )
    preview = json.loads(request_json("/api/mesh", case))
    assert preview["case"] == case
    assert "Spray head" in preview["grid"]["areas"]
    header, *frames = map(json.loads, request_json("/api/run", case).splitlines())
    assert header == preview
    assert frames[-1]["gas_inlets"]["Cold air"] == pytest.approx(0.05 * 1.008)
    assert [f["step"] for f in frames] == [0, 1, 2, 3]
    assert frames[-1]["time"] == pytest.approx(0.025)
    assert all(f["continuity"] < 1e-11 for f in frames)
    assert frames[0]["pressure"] == 0
    assert frames[-1]["pressure"] != 0
    for key in ("gas_r", "gas_z", "gas_theta", "pressure"):
        assert frames[-1]["fields"][key] != frames[0]["fields"][key]
    assert all(len(v) == 54 for v in frames[-1]["fields"].values())
    assert max(frames[-1]["errors"].values()) < 1e-12


def test_reject_invalid_run(request_json):
    """Invalid cases get 400 and paths outside the app get 404."""
    assert "error" in json.loads(request_json("/api/run", {"dt": 0}, 400))
    assert "error" in json.loads(request_json("/../case.py", expected=404))


def test_live_progress_between_snapshots(request_json, monkeypatch):
    """The progress stream reports every step between snapshots."""
    monkeypatch.setattr("processlab.spraydryer.api.PROGRESS_INTERVAL", 0)
    case = {"nr": 4, "nz": 7, "dt": 0.001, "duration": 0.09}
    header, *events = map(json.loads, request_json("/api/run?progress=1", case).splitlines())
    assert header["grid"]["nr"] == 4
    assert "fields" in events[0] and "fields" in events[-1]
    assert events[1]["steps"] == 90
    assert "fields" not in events[1]["progress"]
    assert [event.get("progress", event)["step"] for event in events] == list(range(91))


def test_failure_reports_step_and_releases_run(request_json, monkeypatch):
    """A failed run names the step and frees the server for the next."""
    from processlab.spraydryer.model import Dryer

    def fail(self, dt):
        """Fail like a broken transport step."""
        raise ArithmeticError("Transport failed")

    with monkeypatch.context() as m:
        m.setattr(Dryer, "step", fail)
        for _ in range(2):
            stream = request_json("/api/run", {"duration": 0.01})
            assert "Step 1 failed" in json.loads(stream.splitlines()[-1])["error"]
    assert (
        json.loads(request_json("/api/run", {"duration": 0.01}).splitlines()[-1])["step"] == 1
    )


def test_design_picker_and_short_runs(request_json):
    """Every preset design previews and runs."""
    assert b'id="design"' in request_json("/?design=pipe")
    presets = json.loads(request_json("/api/default"))["designs"]
    assert {"flush", "inserted", "pipe", "lance", "jet", "annular", "hollow"} <= presets.keys()
    for entry in presets.values():
        c = entry["case"]
        assert entry["name"] and entry["description"]
        assert json.loads(request_json("/api/mesh", c))["case"] == c
        header, *frames = map(
            json.loads,
            request_json("/api/run", dict(c, duration=0.01, trajectory_step=0)).splitlines(),
        )
        assert header["case"]["turbulence"] == "k-epsilon"
        assert frames[-1]["time"] == pytest.approx(0.01)
        assert frames[-1]["continuity"] < 1e-11
        assert max(frames[-1]["errors"].values()) < 1e-12


def test_steady_stream_ends_converged(request_json):
    """The steady stream ends converged with sensitivities."""
    case = json.loads(request_json("/api/default"))["omitted"]
    case.update(nr=6, nz=12, turbulence="k-epsilon")
    next(p for p in case["patches"] if p["kind"] == "atomizer")["feed"] = 0
    stream = request_json("/api/steady", case).splitlines()
    header, *frames = map(json.loads, stream)
    assert header["steady"] and header["grid"]["nz"] >= 12
    assert frames[-1]["converged"] and frames[-1]["moisture"] is None
    assert "temperature" in frames[-1]["sensitivities"]["gradients"]
    plain = json.loads(
        request_json("/api/run", dict(case, duration=0.01, trajectory_step=0)).splitlines()[0]
    )
    assert "steady" not in plain
