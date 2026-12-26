"""Bundle the dashboards and the JavaScript solvers into one HTML file without a server.

uv run python js/build.py            writes standalone/processlab.html, all apps in tabs
uv run python js/build.py --pages    also writes one page per app

To put the apps on another site, write the pages into its folder with its stylesheet:

uv run python js/build.py --pages --no-tabs --out DIR --theme FILE.css
"""

import argparse
import json
import re
from pathlib import Path

from processlab.server import APPS, WEB

HERE = Path(__file__).parent
OUTPUT = HERE.parent / "standalone"
# Solver modules in dependency order. Each bundle is a plain concatenation in one scope.
MODULES = {
    "spraydryer": (
        "common/case",
        "common/numerics",
        "common/gas",
        "common/economics",
        "spraydryer/case",
        "spraydryer/mesh",
        "spraydryer/transport",
        "spraydryer/turbulence",
        "spraydryer/flow",
        "spraydryer/economics",
        "spraydryer/dryer",
        "spraydryer/newton",
        "spraydryer/steady",
        "spraydryer/worker",
    ),
    "granulator": (
        "common/case",
        "granulator/case",
        "common/numerics",
        "granulator/numerics",
        "common/gas",
        "granulator/physics",
        "granulator/model",
        "granulator/train",
        "granulator/worker",
    ),
    "beltdryer": (
        "common/case",
        "beltdryer/case",
        "common/numerics",
        "beltdryer/numerics",
        "common/gas",
        "common/economics",
        "beltdryer/economics",
        "beltdryer/bdf",
        "beltdryer/model",
        "beltdryer/network",
        "beltdryer/belt",
        "beltdryer/adjoint",
        "beltdryer/worker",
    ),
}
# Page scripts that talk to the server, and what replaces them here.
OFFLINE = {"../common/api.js": "common/api.js", "backend.js": "{app}/backend.js"}
ENGINE = re.compile(r'(<span class="cpu">)[^<]*(</span>)')
SCRIPT = re.compile(r' *<script defer src="([^"]+)"></script>\n')
STYLE = re.compile(r' *<link rel="stylesheet" href="([^"]+)">\n')


def inert(text: str) -> str:
    """Keep embedded text from closing its script element.

    Parameters
    ----------
    text : str
        Script or data that goes inside a script element.

    Returns
    -------
    str
        The text with every closing script tag escaped.
    """
    return re.sub(r"</(script)", r"<\\/\1", text, flags=re.IGNORECASE)


def solver(app: str) -> str:
    """Join the solver modules of an app into one worker script.

    Parameters
    ----------
    app : str
        Name of the app, a key of MODULES.

    Returns
    -------
    str
        The modules in dependency order, without import and export keywords.
    """
    parts = []
    for name in MODULES[app]:
        text = (HERE / f"{name}.mjs").read_text()
        text = re.sub(r"^import .*\n", "", text, flags=re.MULTILINE)
        parts.append(re.sub(r"^export ", "", text, flags=re.MULTILINE))
    return '"use strict";\n' + "\n".join(parts)


def embed(name: str, kind: str, text: str) -> str:
    """Wrap text in a script element that the browser does not run.

    Parameters
    ----------
    name : str
        The element gets the id embedded-<name>.
    kind : str
        Media type. Anything but JavaScript keeps the element inert.
    text : str
        Content of the element.

    Returns
    -------
    str
        The element as HTML.
    """
    return f'<script id="embedded-{name}" type="{kind}">\n{inert(text)}\n</script>\n'


def inline(html: str, folder: Path, offline: dict[str, str] | None = None) -> tuple[str, str]:
    """Put the stylesheets and scripts of a page in the page.

    Parameters
    ----------
    html : str
        Page with linked stylesheets and deferred scripts.
    folder : Path
        Folder of the page. Links are relative to it.
    offline : dict of str to str, optional
        Linked scripts to swap, each mapped to its replacement below js/.

    Returns
    -------
    html : str
        The page with its styles inline and without the script links.
    scripts : str
        The scripts as inline elements in load order, for the end of the body.
    """
    styles = [(folder / name).read_text() for name in STYLE.findall(html)]
    html = STYLE.sub("", html)
    scripts = ""
    for name in SCRIPT.findall(html):
        file = HERE / offline[name] if offline and name in offline else folder / name
        text = file.read_text()
        if file.name == "d3.min.js":
            text = f"/*\n{file.with_name('D3-LICENSE.txt').read_text()}\n*/\n{text}"
        scripts += f"<script>\n{inert(text)}\n</script>\n"
    html = SCRIPT.sub("", html)
    html = html.replace("</head>", "<style>\n" + "\n".join(styles) + "\n</style>\n</head>", 1)
    # Inline scripts cannot be deferred, so run them after the page content.
    return html, scripts


def page(app: str, theme: str = "") -> str:
    """Build one app as a page that needs no server.

    Parameters
    ----------
    app : str
        Name of the app, a key of MODULES.
    theme : str, optional
        Stylesheet text that follows the styles of the page and so overrides them.

    Returns
    -------
    str
        The page with its styles, scripts, defaults and solver inline.

    Raises
    ------
    ValueError
        If the page lacks the engine label or the body, or if an embedded id is taken.
    """
    folder = WEB / app
    offline = {name: file.format(app=app) for name, file in OFFLINE.items()}
    html, scripts = inline((folder / "index.html").read_text(), folder, offline)
    if theme:
        html = html.replace("</head>", f"<style>\n{theme}\n</style>\n</head>", 1)
    html, count = ENGINE.subn(r"\1In browser · JS\2", html)
    if count != 1:
        raise ValueError(f"Expected one engine label in the {app} page")
    data = embed("defaults", "application/json", json.dumps(APPS[app].defaults()))
    for extra in sorted(folder.glob("*.json")):  # data the page would fetch
        data += embed(extra.stem, "application/json", extra.read_text())
    data += embed("solver", "text/plain", solver(app))
    html = html.replace("</body>", data + scripts + "</body>")
    if html.count("</body>") != 1:
        raise ValueError(f"Expected one body in the {app} page")
    ids = re.findall(r'<[a-z]+ [^>]*\bid="([^"]+)"', html.partition("<script")[0] + data)
    if len(ids) != len(set(ids)):
        raise ValueError(f"Embedded script ids clash with the {app} page")
    return html


def build(theme: str = "") -> str:
    """Build all apps behind the tabs of the shell.

    Parameters
    ----------
    theme : str, optional
        Stylesheet text that overrides the styles of the shell and of every page.

    Returns
    -------
    str
        The shell with the page of every app embedded. Each tab loads its page
        into a frame.
    """
    html, scripts = inline((WEB / "index.html").read_text(), WEB)
    if theme:
        html = html.replace("</head>", f"<style>\n{theme}\n</style>\n</head>", 1)
    pages = ""
    for app in APPS:
        # JSON keeps the page text exact. Escaped, no tag in it can end the element.
        text = json.dumps(page(app, theme)).replace("<", "\\u003c")
        pages += f'<script id="page-{app}" type="application/json">{text}</script>\n'
    return html.replace("</body>", pages + scripts + "</body>")


def main() -> None:
    """Write the tabbed page and, on request, one page per app."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("--pages", action="store_true", help="also write one page per app")
    parser.add_argument("--no-tabs", action="store_true", help="skip the tabbed page")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="folder for the pages")
    parser.add_argument("--theme", type=Path, help="stylesheet that overrides the styles")
    args = parser.parse_args()
    theme = args.theme.read_text() if args.theme else ""
    args.out.mkdir(parents=True, exist_ok=True)
    files = {} if args.no_tabs else {"processlab": build(theme)}
    if args.pages:
        files |= {app: page(app, theme) for app in APPS}
    for name, html in files.items():
        path = args.out / f"{name}.html"
        path.write_text(html)
        print(f"Wrote {path} ({path.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
