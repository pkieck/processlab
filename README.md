# Process lab

[![CI](https://github.com/pkieck/processlab/actions/workflows/ci.yml/badge.svg)](https://github.com/pkieck/processlab/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![MIT licence](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)
[![Live demo](https://img.shields.io/badge/demo-runs%20in%20your%20browser-788851)](https://kieckhefen.eu/processlab/)

**Three differentiable models of solids processing: a spray dryer, a fluidized bed
granulator and a belt dryer, behind one dashboard.**

**[Try it in your browser](https://kieckhefen.eu/processlab/)**. Nothing to install, and
the models compute on your machine.

[![Belt dryer with the sensitivity of the product water loading to every input](docs/img/beltdryer-sensitivity.png)](https://kieckhefen.eu/processlab/#beltdryer)

## Why

I wanted to try adjoint methods on models I know very well. An adjoint gives the
sensitivity of a result to every input for about the cost of one more solve. So a dashboard
can do more than show a result: it can rank what moves the product. In the picture above,
one extra solve ranks all inputs of the belt dryer by their effect on the product water
loading.

The spray dryer and the belt dryer have these sensitivities. The granulator does not have
them yet.

> [!NOTE]
> The models are not validated. None was fitted to a plant or checked against measurements,
> and the default material constants are illustrative. If you want to use or validate one,
> [get in touch](https://kieckhefen.eu/#contact).

## The models

| | Model | Sensitivities | Solver | Guide |
| --- | --- | --- | --- | --- |
| **Spray dryer** | Axisymmetric gas flow with swirl and droplets that dry on their way down, transient and steady | Adjoint of the steady state | Torch, C++ sweeps | [guide](docs/spraydryer.md) |
| **Granulator** | Fluidized bed spray granulation by layering: a population balance with bed drying, screens, a mill and chambers with weirs | Not yet | NumPy, SciPy | [guide](docs/granulator.md), [theory](docs/granulator-theory.md) |
| **Belt dryer** | Through-circulation drying in zones, with a water loading for every particle size in every bed layer | Adjoint of the steady state | NumPy, SciPy | [guide](docs/beltdryer.md), [theory](docs/beltdryer-theory.md) |

| Spray dryer | Granulator | Belt dryer |
| --- | --- | --- |
| [![Spray dryer dashboard](docs/img/spraydryer.png)](docs/img/spraydryer.png) | [![Granulator dashboard](docs/img/granulator.png)](docs/img/granulator.png) | [![Belt dryer dashboard](docs/img/beltdryer.png)](docs/img/beltdryer.png) |

What may be worth a look:

- **Two implementations with the same results.** Every solver exists in Python and in
  JavaScript, and the tests compare them. The JavaScript version runs in a web worker
  inside a single HTML file that works offline.
- **Closures follow references.** Drag, heat and mass transfer and drying curves follow
  published correlations or established codes. The theory guides derive the equations,
  cite the sources and state the limits.
- **Balances are checked.** Each run reports its balance errors.
- **Typed, documented and tested.** Type annotations and numpydoc docstrings on every
  function, checked by ruff, mypy and numpydoc in pre-commit hooks and in CI.

## Quick start

### In the browser

Use the [GitHub Pages demo](https://pkieck.github.io/processlab/) or the
[project website](https://kieckhefen.eu/processlab/). For offline use, open
[standalone/processlab.html](standalone/processlab.html) in a modern browser. Pick a design,
change inputs and press **Run simulation**. **Theory** in each tab shows the equations.

### With the Python solvers

You need [uv](https://docs.astral.sh/uv/), a C++ compiler and CMake. The first `uv sync`
compiles [native/sweep.cpp](native/sweep.cpp).

```sh
git clone https://github.com/pkieck/processlab.git
cd processlab
uv sync
uv run processlab
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). It is the same dashboard, computed by the
Python solvers. Use `--port` to change the port. The server binds to loopback. Stop it
with Ctrl+C.

A tab loads its model on first use and keeps it, so a run goes on while another tab is open.
The address keeps the tab, for example `http://127.0.0.1:8765/#beltdryer`. A model alone,
without the tabs, is at `/spraydryer/`, `/granulator/` and `/beltdryer/`.

### From Python

```python
from processlab.beltdryer.adjoint import Adjoint
from processlab.beltdryer.case import Case

run = Adjoint(Case())  # default case: three zones
gradient = run.gradient("moisture")  # product water loading against all 35 inputs
print(gradient["Zone 1.air_temp"])  # -0.00017 kg/kg dry per °C
```

The guides show more, and [examples/](examples/) holds case files that the dashboard
imports with **Import case**.

## Layout

```
processlab/
  server.py            one server, each app under its own prefix
  common/              case and design data, humid-air equations, economics and adjoints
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

Install Node.js and run `npm ci` once before building or testing. The build uses esbuild
to bundle each worker from its JavaScript imports.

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
uv run pre-commit install           # once: run the linters before each commit
```

GitHub Actions runs the same hooks and the tests on every push.

The tests compare the JavaScript solvers with Python and need Node.js for that. The browser
checks drive the pages in the installed Chrome:

```sh
uv run --with playwright python tests/browser_shell.py                             # server on 8765
uv run --with playwright python tests/browser_shell.py standalone/processlab.html
```

[AGENTS.md](AGENTS.md) holds the conventions for changes.

## Licence

[MIT](LICENSE). The pages include [D3](https://d3js.org/), which has its own ISC licence.
