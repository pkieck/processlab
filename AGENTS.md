# Working in this repository

Process lab holds three models of solids processing (spray dryer, fluidized bed granulator,
belt dryer) behind one tabbed dashboard. [README.md](README.md) covers running it and the
layout. The guides in [docs/](docs/) cover each model. This file states what a change must
respect. `CLAUDE.md` is a link to this file.

## Map

| Where | What |
| --- | --- |
| `processlab/<app>/` | Model of one app. `case.py` reads and checks inputs, `api.py` connects the model to the server. |
| `processlab/common/` | Shared Python solver code, numerical utilities and data contracts. |
| `processlab/server.py` | The only server. Apps are listed in `APPS`. No app code belongs here. |
| `processlab/gas.py` | NumPy humid-air operations. Equations and constants used by both NumPy and PyTorch live in `processlab/common/thermodynamics.py`. |
| `processlab/web/common/` | Page code shared by the apps: `base.css`, `ui.js`, `api.js`, `workspace.js`, `sensitivity.js`, `economics.js`, D3. |
| `processlab/web/<app>/` | Page of one app. `backend.js` is its only access to a solver. |
| `processlab/web/index.html` | Shell with one tab and one frame per app. |
| `js/<app>/` | Standalone solver and worker for one app, one module per Python module where possible. |
| `js/common/` | Shared standalone solver helpers and the standalone implementation of the page API. |
| `js/build.py` | Builds `standalone/processlab.html`. |
| `native/sweep.cpp` | Compiled sweeps of the spray dryer, built by `uv sync`. |
| `tests/<app>/` | Tests per app. `tests/test_shell.py` and `tests/browser_shell.py` cover the shell. |

## Commands

```sh
uv sync                                  # install, compile native/sweep.cpp
uv run processlab --port 8765            # server with all apps
uv run python js/build.py                # rebuild standalone/processlab.html
uv run pytest tests/<app>                # tests of one app
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run numpydoc lint $(git ls-files 'processlab/*.py' 'js/*.py' 'benchmarks/*.py')
uv run pre-commit install                # once per clone: run the checks before each commit
```

The pre-commit hooks (`.pre-commit-config.yaml`) run the four linters and
`tests/test_shell.py` on the files of a commit. They do not run the tests of the apps.
GitHub Actions (`.github/workflows/ci.yml`) runs the same hooks and the tests of every app
on each push to `main` and on pull requests.

A change is done when the tests of every app it touches pass, the four linters are clean
and, if a page or a solver changed, the standalone page is rebuilt and a browser check ran.

## Rules

### Keep runs short

No command may run longer than 5 minutes. The whole test suite takes about 6, so run it per
app or per file (`timeout 280 uv run pytest tests/spraydryer/test_flow.py …`). Validate
model changes on coarse grids, for example 8 × 16 cells for the spray dryer.

### Where code belongs

- Start in the app that uses the code. Case fields, defaults, limits tied to a model,
  equations, meshes, boundary conditions, solver orchestration and model-specific output
  assembly belong in `processlab/<app>/` and their counterparts in `js/<app>/`.
- Extract code when at least two apps or solver paths use the same model-independent
  operation, or when it implements an existing shared interface. Check units, input limits,
  edge cases and numerical behavior before merging. Base the decision on shared behavior
  and contracts. Prefer an existing module named for the subject.
- Put shared Python code in `processlab/common/`. For example, put reusable validation in
  `case.py`, physical relations in `thermodynamics.py` or `bed.py`, energy accounting in
  `economics.py`, and reusable sensitivity methods in `adjoint.py` or `autograd.py`.
  The calling model supplies its states, equations and boundary conditions.
- Keep dependencies directed from app modules to shared modules. An app imports its own
  modules and shared code. Shared modules work with model-independent inputs and never
  import app packages. If only one model needs a different operation, implement that
  operation in its package.
- Put shared standalone solver logic in `js/common/`. Put shared dashboard rendering,
  interaction and browser-side client code in `processlab/web/common/`. Keep app-specific
  dashboard behavior in `processlab/web/<app>/`. The app's `backend.js` connects the two.
- Keep generic HTTP handling, app registration and static file routing in
  `processlab/server.py`. The app's `api.py` validates incoming cases, calls its solver
  and assembles the records it returns.
- When extracting shared code, preserve the existing public case and result formats.
  Run the relevant tests through each caller. For shared solver code, run the
  Python–JavaScript parity checks for each affected app.

### Python and JavaScript give the same results

Every solver exists in Python and in JavaScript, and `tests/<app>/test_standalone.py`
compares them. A change to a model goes into both in the same commit, including
defaults, limits and error messages. `js/build.py` joins the modules of an app into one
scope by removing `import` lines and `export` keywords. So imports are one line each, there
are no re-exports and no default exports, and a name is defined once per app. List a new
module in `MODULES` in dependency order.

### The apps stay separate, their conventions stay equal

The apps do not call each other. They do share one look and one vocabulary: case keys,
result keys and element ids mean the same in every app (`#run`, `#status`, `#design`,
`economics`, `specific_cost`, …). Before naming something, look for it in the other apps.

Keys of case files and of the records are an interface between the pages and both
solvers. Change a key in all of them at once. Nothing has to keep reading old case files or
old saved workspaces: when a field goes, remove it everywhere, without a fallback.

### Pages

- A page reaches its solver only through `backend` in `backend.js`. The standalone build
  swaps `web/common/api.js` and `web/<app>/backend.js` for `js/common/api.js` and
  `js/<app>/backend.js`. Both pairs must offer the same functions.
- URLs in pages are relative (`api/run`, `../common/ui.js`). An app runs under its prefix,
  inside a frame of the shell and from a single file.
- Scripts are classic scripts in one global scope, loaded with
  `<script defer src="…">` on one line each. The build reads these lines.
- Each app stores its workspace under its own name (`data-app` on `<html>`). All frames of
  the shell share one origin, so storage keys start with the app name.
- Styles used by all apps are in `common/base.css`, the rest in the app's `style.css`.
- Verify page changes in a browser, not by reading code: start the server, run
  `uv run --with playwright python tests/browser_shell.py <url or file> <folder>` and look
  at the screenshots. Playwright uses the installed Chrome (`channel="chrome"`). A run is
  over when `#status` reads "Complete". Check the server and the standalone page.

### Physics

- SI units, temperatures in °C. Enthalpies use liquid water at 0 °C as reference.
- A quantity in kg water per kg dry solids is a water loading. Write "water loading",
  "critical loading" and "equilibrium loading" in pages, plots and docs, not "moisture".
  Identifiers and case keys such as `moisture` keep their names.
- Sensitivities are shown per percent of the input: %/% or unit/%.
- For a closure (drag, heat and mass transfer, evaporation, drying curves) follow an
  established code or reference, such as the OpenFOAM Lagrangian library or the Ansys Fluent
  theory guide, and cite it in the docstring and the guide. Say plainly where no reference
  covers a case. Do not derive a closure from memory.
- Edits to shared numerics keep existing results. Wrap existing classes (`Dryer`, `Flow`,
  `Belt`, `Granulator`) instead of rewriting their physics.
- Text in the Theory dialog of a page quotes results of the default case and the designs.
  Update it when a model or a design changes.

### Python style

- Every function has type annotations. Every public module, class and function has a
  numpydoc docstring with `Parameters` and `Returns` or `Yields`, giving units. `ruff`
  (rules in `pyproject.toml`), `mypy` and `numpydoc lint` enforce this.
- Use a module-level function for a single operation. Do not wrap it in a class that
  contains only that method.
- Keep imports at module scope. Do not import inside functions or methods.
- `case.py` reads JSON by the type of the dataclass fields. Changing a field annotation
  changes what input is accepted.
- Tests need a one-line docstring that states what is checked. They need no annotations.
- Line length 96. Symbols of the equations keep their case (`N803` and `N806` are off).
- Suppress a finding only on its line, with the code and the reason:
  `# noqa: B905, lengths differ by design`.
- Comments and docs are plain: say what the code does and why, in short sentences.

### Adding an app

1. Package `processlab/<app>/` with `api.py` that fits `App` in `server.py`
   (`TITLE`, `ROUTES`, `defaults()`, `start()`), and its name in `APPS`.
2. Page `processlab/web/<app>/` built on `common/`, with `data-app="<app>"`.
3. Tab and frame in `processlab/web/index.html`.
4. Solver `js/<app>/` with `backend.js` and `worker.mjs`, and its modules in `MODULES`.
5. Tests in `tests/<app>/` for the model, the server routes and the standalone solver, and
   the app in `tests/browser_shell.py`.
6. Guide `docs/<app>.md` and a row in the README.

### Git

- Commit only when asked. The repository owner is the only author: no co-author or
  attribution lines.
- Stage only files you changed. Several agents may work in the same checkout.
- `standalone/processlab.html` is generated and committed. Never edit it by hand.
