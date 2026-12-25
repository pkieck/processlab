# Process lab

Three models of solids processing behind one dashboard with a tab per model:

| Tab | Model | Solver | Guide |
| --- | --- | --- | --- |
| Spray dryer | Axisymmetric gas flow with droplets, transient and steady, with sensitivities | Torch, C++ sweeps | [docs/spraydryer.md](docs/spraydryer.md) |
| Granulator | Fluidized bed spray granulation, layering and coating, as a population balance | NumPy, SciPy | [docs/granulator.md](docs/granulator.md), [theory](docs/granulator-theory.md) |
| Belt dryer | Through-circulation belt dryer with a particle size distribution, with sensitivities | NumPy, SciPy | [docs/beltdryer.md](docs/beltdryer.md), [theory](docs/beltdryer-theory.md) |

The models are separate. They share the server, the page helpers and styles, the humid-air
properties and the build of the standalone page. Every model exists twice with the same
results: in Python behind a local server, and in JavaScript inside a single HTML file.

## Run

Without installing anything, open [standalone/processlab.html](standalone/processlab.html)
in a modern browser. It holds all three models, computes in the browser and works offline.

For the Python solvers with the same dashboard:

```sh
uv sync
uv run processlab
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). Use `--port` to change the port. The server
binds to loopback. Stop it with Ctrl+C. The first `uv sync` compiles
[native/sweep.cpp](native/sweep.cpp) and needs a C++ compiler and CMake.

A tab loads its model on first use and keeps it, so a run goes on while another tab is open.
The address keeps the tab, for example `http://127.0.0.1:8765/#beltdryer`. A model alone,
without the tabs, is at `/spraydryer/`, `/granulator/` and `/beltdryer/`.

## Layout

```
processlab/
  server.py            one server, each app under its own prefix
  gas.py               humid air for the NumPy models
  spraydryer/          model packages, each with api.py for the server
  granulator/
  beltdryer/
  web/
    index.html         shell with the tabs (shell.js, shell.css)
    common/            scripts and styles shared by the pages
    spraydryer/ …      one page per app
js/
  build.py             writes standalone/processlab.html
  common/              worker backend, gas properties and helpers shared by the solvers
  spraydryer/ …        JavaScript solver per app
native/sweep.cpp       line sweeps and band solves of the spray dryer
tests/                 per app, plus the shell
examples/              case files per app
docs/                  guide and theory per app
```

Under its prefix each app serves its page, `api/default` with the starting case, limits and
designs, and its solver routes, which answer a POST of a case with newline-delimited JSON.
The guides list the routes and the records.

## Standalone page

```sh
uv run python js/build.py           # standalone/processlab.html, all apps in tabs
uv run python js/build.py --pages   # also one page per app
uv run python js/build.py --pages --no-tabs --out DIR --theme FILE.css   # for another site
```

The build puts styles, scripts, defaults and the solver of each app into its page and the
three pages into the shell. Rebuild after any change to `processlab/web`, `js` or the
defaults. A test fails while the committed page is out of date. `--theme` appends a
stylesheet to every page, which lets a site that embeds the pages give them its own look.

## Check

```sh
uv run pytest                       # about 6 minutes
uv run pytest tests/beltdryer       # one app
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run numpydoc lint $(git ls-files 'processlab/*.py' 'js/*.py' 'benchmarks/*.py')
```

The tests compare the JavaScript solvers with Python and need Node.js for that. The browser
checks drive the pages in the installed Chrome:

```sh
uv run --with playwright python tests/browser_shell.py                             # server on 8765
uv run --with playwright python tests/browser_shell.py standalone/processlab.html
```

[CLAUDE.md](CLAUDE.md) holds the conventions for changes.
