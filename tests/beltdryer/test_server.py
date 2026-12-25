"""Belt dryer routes of the shared server."""

import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

from processlab.beltdryer.case import Case
from processlab.server import Handler

SMALL = {"layers": 3, "classes": 2, "stations": 6}


@pytest.fixture
def request_json():
    """Serve on a free port and yield a function that sends one request."""
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, args=(0.02,))
        worker.start()

        def send(path, case=None, expected=200):
            if not path.startswith("/common/"):
                path = "/beltdryer" + path  # the app under test
            conn = HTTPConnection(*server.server_address, timeout=60)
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
    """The page assets, defaults and run stream are served."""
    html = request_json("/")
    scripts = (
        "ui",
        "workspace",
        "backend",
        "economics",
        "sensitivity",
        "psd",
        "flowchart",
        "app",
    )
    order = [html.index(f'{name}.js"></script>'.encode()) for name in scripts]
    assert order == sorted(order)
    shared = ("ui", "workspace", "sensitivity")
    for name in scripts:
        assert request_json(f"/common/{name}.js" if name in shared else f"/{name}.js")
    assert b"api.defaults" in request_json("/backend.js")
    assert b"drawBed" in request_json("/app.js")
    assert b"flowchart.js" in html and b"flowDiagram" in request_json("/flowchart.js")
    defaults = json.loads(request_json("/api/default"))
    assert defaults["case"] == Case().json()
    assert "recirculation" in defaults["zone_limits"]
    case = defaults["case"] | SMALL
    header, *frames, last = map(json.loads, request_json("/api/run", case).splitlines())
    assert header["case"] == case
    assert header["grid"]["layers"] == 3 and len(header["grid"]["diameters"]) == 2
    assert header["grid"]["height"] == pytest.approx(Case().bed_height)
    assert [f["x"] for f in frames] == pytest.approx([2 * i for i in range(7)])
    assert [f["zone"] for f in frames] == [0, 0, 0, 1, 1, 2, 2]
    assert all(len(v) == 3 for v in frames[-1]["fields"].values())
    assert header["grid"]["zones"][0]["supply"] == {} and "pressure" in frames[0]["fields"]
    assert len(frames[-1]["class_moisture"]) == 3 and len(frames[-1]["by_class"]) == 2
    assert last["summary"]["moisture"] == pytest.approx(frames[-1]["moisture"])
    assert [z["name"] for z in last["summary"]["zones"]] == ["Zone 1", "Zone 2", "Zone 3"]


def test_designs_run(request_json):
    """Every design runs through the server."""
    presets = json.loads(request_json("/api/default"))["designs"]
    assert {
        "default",
        "coarse",
        "turned",
        "fresh",
        "cascade",
        "recovery",
        "shrinking",
    } <= presets.keys()
    for entry in presets.values():
        case = entry["case"] | SMALL
        assert entry["name"] and entry["description"]
        *_, last = map(json.loads, request_json("/api/run", case).splitlines())
        assert 0 < last["summary"]["moisture"] < 1


def test_reject_invalid_requests(request_json):
    """Invalid cases are rejected with a message."""

    def rejected(case):
        return json.loads(request_json("/api/run", case, 400))["error"]

    assert "feed" in rejected({"feed": 0})
    assert "Air conditions" in rejected({"air_temp": 100})
    assert "zone field" in rejected({"zones": [{"name": "A", "humidity": 0.1}]})
    assert "distinct" in rejected({"zones": [{"name": "A"}, {"name": "A"}]})
    assert "other zones" in rejected({"zones": [{"name": "A", "supply": {"B": 0.5}}]})
    assert "supply" in rejected({"zones": [{"name": "A", "supply": [1]}]})
    assert "direction" in rejected({"zones": [{"name": "A", "direction": "sideways"}]})
    assert "Bed height" in rejected({"speed": 10})
    assert "economics" in rejected({"economics": {"price": 1}})
    assert "energy_price" in rejected({"economics": {"energy_price": -1}})
    assert "size table" in rejected({"distribution": "table", "sizes": [[1000, 0]]})
    assert "error" in json.loads(request_json("/../case.py", expected=404))


def test_adjoint_stream(request_json):
    """The adjoint route streams sensitivities."""
    header, *frames, last = map(json.loads, request_json("/api/adjoint", SMALL).splitlines())
    assert len(frames) == 7 and header["grid"]["layers"] == 3
    data = last["summary"]["sensitivities"]
    assert data["gradients"]["moisture"]["Zone 1.air_temp"] < 0
    assert data["gradients"]["specific_cost"]["energy_price"] > 0
    assert data["inputs"]["Zone 1.air_temp"] == 140 and data["inputs"]["energy_price"] == 0.08
    assert all(line.keys() == data["inputs"].keys() for line in data["gradients"].values())
    assert len(data["heat"]["temperature"]) == len(frames)
    assert abs(last["summary"]["errors"]["water"]) < 1e-10
    assert "error" in json.loads(request_json("/api/adjoint", {"feed": 0}, 400))
