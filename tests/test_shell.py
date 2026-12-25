"""The tabbed shell: served by the server and bundled into the standalone page."""

import json
import re
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from urllib.parse import urljoin

import pytest

from build import build, page
from processlab.server import APPS, WEB, Handler, Server

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def get():
    """Serve all apps on a free port and fetch paths as (status, Location, body)."""
    with Server(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, args=(0.02,))
        worker.start()

        def send(path):
            conn = HTTPConnection(*server.server_address, timeout=30)
            try:
                conn.request("GET", path)
                response = conn.getresponse()
                return response.status, response.getheader("Location"), response.read()
            finally:
                conn.close()

        try:
            yield send
        finally:
            server.shutdown()
            worker.join()


def test_shell_has_a_tab_and_a_frame_per_app(get):
    """The start page names every app on a tab and gives it a frame."""
    status, _, html = get("/")
    assert status == 200
    for name, app in APPS.items():
        assert f'id="tab-{name}" data-app="{name}"'.encode() in html
        assert f'id="frame-{name}"'.encode() in html
        assert app.TITLE.encode() in html
    assert get("/shell.js")[0] == get("/shell.css")[0] == 200


@pytest.mark.parametrize("name", APPS)
def test_each_app_has_its_own_prefix(get, name):
    """An app serves its page, every linked file and its defaults below its prefix."""
    assert get(f"/{name}")[:2] == (308, f"/{name}/")
    status, _, html = get(f"/{name}/")
    assert status == 200 and f'data-app="{name}"'.encode() in html
    # Every file a page links exists under its prefix or under common/.
    for link in re.findall(rb'(?:src|href)="([^":]+)"', html):
        assert get(urljoin(f"/{name}/", link.decode()))[0] == 200, link
    assert json.loads(get(f"/{name}/api/default")[2])["designs"]
    assert get(f"/{name}/api/missing")[0] == 404


def test_only_files_of_the_pages_are_served(get):
    """Steps upwards, hidden files and deeper folders are refused."""
    for path in (
        "/../pyproject.toml",
        "/common/../../server.py",
        "/common/.hidden",
        "/a/b/c.js",
    ):
        assert get(path)[0] == 404, path


def test_standalone_page_is_current_and_self_contained():
    """The committed page matches a fresh build, loads nothing and embeds each app's page."""
    html = (ROOT / "standalone/processlab.html").read_text()
    assert html == build(), "Run: uv run python js/build.py"
    assert not re.search(r"<(script|link)[^>]*(src|href)=\"(?!data:)", html)
    assert (WEB / "common/D3-LICENSE.txt").read_text() in json.loads(
        re.search(r'<script id="page-granulator"[^>]*>(.*?)</script>', html, re.DOTALL)[1]
    )
    for name in APPS:
        embedded = re.search(rf'<script id="page-{name}"[^>]*>(.*?)</script>', html, re.DOTALL)
        assert json.loads(embedded[1]) == page(name)
