# Spray dryer

A small axisymmetric finite-volume experiment based on [spraydryer-model-outline.md](spraydryer-model-outline.md).
The default run follows twelve seconds of spray injection into a chamber initially full of hot gas.
It solves transient low-Mach Navier–Stokes for an ideal gas, with swirl, buoyancy
and two-way spray momentum coupling. All calculations use PyTorch CPU tensors in double precision.
D3 is bundled locally.

## Run

The first sync needs a C++ compiler (Xcode Command Line Tools on macOS).
uv builds the CPU solver kernels with nanobind. After changing its C++ source,
run `uv sync --locked --reinstall-package processlab` and restart the server.

```sh
uv sync --locked
uv run processlab
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/) and pick the **Spray dryer** tab, or open
the app alone at [127.0.0.1:8765/spraydryer/](http://127.0.0.1:8765/spraydryer/). Use `--port 9000` to change the port.
The server binds to loopback. Stop it with Ctrl+C. PyTorch may warn that its optional
NumPy bridge is unavailable. Only the [steady solver](#steady-state-and-gradients)
needs NumPy and SciPy, which `uv sync` installs.

To run without a server, see [Standalone page](#standalone-page).

Click **Theory** in the header for a primer on the gas flow, droplet motion,
drying and numerics, with the assumptions behind the results. It quotes constants
from [physics.py](../processlab/spraydryer/physics.py) and results for the default case.
Update the text in [index.html](../processlab/web/spraydryer/index.html) if either changes.

Open the [jet demo](http://127.0.0.1:8765/spraydryer/#jet) to see a fast core surrounded by
a slower annular inlet. The gas initially moves down everywhere. By 0.6 s, it
moves up in about 25% of the chamber volume. The outlet still flows outward.
Blue indicates upward velocity and red indicates downward velocity when both
directions are present. **Gas flow** arrows show direction in the radial–axial
plane, and in **3D paths** the full direction including swirl. Pick **Velocity → Swirl** for the out-of-plane speed.

1. In **Geometry**, click a straight wall to insert a vertex or use **Split segment**
   to enter a percentage along a chosen segment. Both halves inherit the wall settings.
   Each segment name applies from that point to the next. Drag points to reshape the
   chamber. Depth increases downwards from zero.
2. In **Boundaries**, use **Split inlet** to divide the selected gas patch into two
   concentric regions. Pick a colored band or use the menu to edit its flow, temperature,
   humidity and swirl. Editing a shared edge resizes both neighbors. Splitting divides
   the existing dry flow. **Remove** drops that inlet's flow and extends a neighboring
   patch over the vacated area. The atomizer has its own independent settings.
3. In **Solver**, set ring and row counts, duration and time step. Click **Run simulation**.
   Changing an input preserves the last results until the next run.
4. Above the chamber, pick gas or particles, then the quantity, and for velocities
   the magnitude or one component. The tabs below hold the droplet histories,
   outlet distribution, sensitivities and costs. Switch chart metrics, hover over a cell, inspect the mesh and scrub through
   the snapshots. Colors span the visible range at the selected time. Paths follow
   three tracers released at the selected launch time. **2D section** mirrors them
   across the axis. **3D paths** shows their individual motion around the axis.
5. **Export case** saves editable inputs. **Results JSON** saves the inputs used for
   that run, grid, time histories, tracer positions and spatial fields.

### Standalone page

The **Spray dryer** tab of [processlab.html](../standalone/processlab.html) is the same
dashboard with the solver ported to
JavaScript. Open the file directly or put it on any static host. It needs no
Python, server or network. The solver runs in a Web Worker, so the page stays
responsive and **Stop** takes effect immediately. **Steady state** under **Solver** works
there too, with [the same Newton solver and adjoint](#steady-state-in-the-browser). For the direct links, build the single page
`standalone/spraydryer.html` with `--pages` (see below) and append `?design=pipe` or `#jet`
to its address. Results can only be reopened in the same browser.

Rebuild the page after changing the dashboard, the defaults or the designs:

```sh
uv run python js/build.py          # standalone/processlab.html
uv run python js/build.py --pages  # also one page per app, not committed
```

The [build](../js/build.py) embeds the files in `processlab/web/spraydryer` and
`processlab/web/common` with the
defaults, limits and designs from Python. Only [backend.js](../js/spraydryer/backend.js)
and [api.js](../js/common/api.js)
differ from the served dashboard. The numerics are a separate copy in `js/spraydryer/*.mjs`,
so a change to the Python model must be repeated there. `tests/spraydryer/test_standalone.py`
compares both solvers on every design and example and needs Node.js.

The transient port solves the same discrete equations to the same tolerances with the same
line Gauss–Seidel and banded Cholesky methods. Results
agree to solver tolerance except in nearly empty spray cells at the jet edge. In
long laminar runs these are sensitive to roundoff in either solver.

### Browser storage

The dashboard saves your working case, Undo, active tab, boundary selections,
chart and field choices, camera orientation, overlays and playback frame in browser `localStorage`.
It saves the latest completed simulation in browser IndexedDB so you can reopen
the full results without running the solver again. A reload during a run keeps
the inputs and returns to the last completed results if available. Playback stays
paused. The server has no workspace files or user accounts.

The main dashboard, each direct design link and the jet demo have separate
workspaces. Changing the Design menu edits the current workspace. Use the same
browser profile, host and port to reopen it. Storage can be blocked or cleared
by the browser. Export important cases and results to keep independent copies.

## Load a design

Pick a **Design** at the top of **Case setup**. The editor loads a fresh copy.
**Undo** restores the preceding inputs, including unsaved edits. Click **Run
simulation** to update the chamber and results. The links below open and run
each design on first visit. Later visits restore the workspace for that link.

| Design | Air and nozzle layout |
| --- | --- |
| [Center · flush](http://127.0.0.1:8765/spraydryer/?design=flush) | Centered spray at the top of the barrel |
| [Center · inserted](http://127.0.0.1:8765/spraydryer/?design=inserted) | Same nozzle 250 mm below the lid |
| [Co-flow · pipe exit](http://127.0.0.1:8765/spraydryer/?design=pipe) | Nozzle at the end of a 250 mm ID air pipe, upstream of the diffuser |
| [Co-flow · long lance](http://127.0.0.1:8765/spraydryer/?design=lance) | Same duct, with injection 250 mm inside the barrel |
| [Core jet + shroud](http://127.0.0.1:8765/spraydryer/?design=jet) | 0.34 kg/s through the center, 0.11 kg/s through the outer band |
| [Swirling air ring](http://127.0.0.1:8765/spraydryer/?design=annular) | 0.40 kg/s outer flow with 40° swirl around a 0.05 kg/s axial purge |
| [Hollow cone](http://127.0.0.1:8765/spraydryer/?design=hollow) | 80 mm inner and 160 mm outer spray diameters, 16° and 24° half-angles |

The [seven designs](../processlab/spraydryer/designs.py) share the default barrel, cone
and neck, 0.45 kg/s dry air at 165 °C, 0.01 kg/s feed, 100 µm drops, 8 m/s
axial injection, k–ε, and droplet diffusion. Full cones use a 20 mm spray
diameter with the chamber grid. Each run covers eight seconds on 32 rings and 96 rows, or
128 rows with the pipe. The dashboard starts on the pipe-exit design with 30° swirl on the drying air.
All presets launch the diagnostic drops after two mean gas residence times
(chamber volume over inlet gas volume flow), at about 4.3 s or 4.8 s with the pipe.
The launch time stays fixed if you then change the geometry, air flow or time step.
Refine the grid and time step before comparing design performance.

The pipe variants add a 300 mm straight section followed by a 350 mm conical
diffuser above the existing barrel. Depth is measured from the new top, so the
two injection depths are 0.30 and 0.90 m. The outer wall defines the air duct.
The lance sets the spray position only and does not obstruct the flow.

## Boundary patches

Import [examples/spraydryer/two-inlets.json](../examples/spraydryer/two-inlets.json) to try a hot core and
a cooler, counter-rotating annulus. In Python the equivalent layout is

```python
from processlab.spraydryer.case import Atomizer, Axis, Case, GasInlet, Outlet, Wall

case = Case(
    patches=[
        GasInlet("Hot core", outer=0.6, air=0.30, air_temp=180, swirl=0.72),
        GasInlet("Cool annulus", inner=0.6, air=0.15, air_temp=80, humidity=0.012, swirl=-0.5),
        Atomizer(),
        Axis(),
        Wall("Barrel", 0),
        Wall("Cone", 1),
        Wall("Neck", 2),
        Outlet(),
    ]
)
case.validate()
```

Each patch has a unique name. In JSON, `kind` selects `gas_inlet`, `atomizer`, `axis`,
`outlet` or `wall`. Patch order is immaterial. A wall's zero-based `segment` joins
successive profile vertices. There must be exactly one wall per segment, one axis,
one atomizer and one bottom outlet at zero gauge pressure.

Gas inlets cover the entire top face. Their `inner` and `outer` radius fractions run
from 0 to 1 without gaps or overlaps. Each `air` is the total dry-air rate in kg/s
for that patch. At the inlet, each annulus uses the part of the parabolic
profile `1 − (r/R)²` within its bounds, scaled to its specified flow. Radial
inlet speed is zero. Tangential inlet speed increases linearly with radius
within each patch. Inside the dryer all three components evolve freely.

### Swirl, spray and wall heat

Import [examples/spraydryer/inserted-nozzle.json](../examples/spraydryer/inserted-nozzle.json) for a split barrel,
35° gas swirl, a nozzle 0.28 m below the top and heat exchange with ambient air.

- In **Boundaries**, switch **Rim swirl** to **Swirl angle** for each gas inlet.
  Gas rim speed is the patch mean axial speed times the tangent of `swirl_angle`.
  Omit the angle or set it to null to use `swirl` in m/s. Droplets start with
  zero tangential velocity and can acquire swirl by drag.
- The centered nozzle injects at `depth` metres below the top. Its outer radius is
  `spray` times the local chamber radius. The outer half-angle `angle` sets radial
  speed at the outer rim to `speed × tan(angle)`.
  The speed components use physical axial and radial directions. The nozzle
  does not obstruct the carrier flow.
- Under **Boundaries → Atomizer**, set **Inner cone diameter (m)** to zero for
  a full cone or a positive value for a hollow cone. This is the diameter of
  the unsprayed core at the nozzle exit. It must be smaller than the outer
  diameter at the chosen insertion depth. The solver distributes the same
  wet feed uniformly per unit active area.
  The core remains open to gas and can receive particles downstream.
  The existing `diameter` field still sets the droplet diameter in µm.
- **Critical moisture** (`critical_moisture`, default 1 kg water/kg dry solids) is
  where drying starts to slow and the outer diameter stops shrinking.
  The three **Sorption** fields set the GAB isotherm of the solids: the monolayer
  moisture (`monolayer_moisture`, default 0.06 kg/kg) and the constants C
  (`gab_c`, default 10) and K (`gab_k`, default 0.9). The isotherm gives the
  water that stays bound at the local gas humidity and temperature. Set the
  critical and monolayer moistures to zero for drops that evaporate freely down
  to dry solids.
- For a hollow cone, **Inner half-angle (°)** sets the launch direction at
  the inner rim, measured from the nozzle axis. Choose 0° through the outer
  half-angle. Radial speed varies linearly between the two rim speeds at
  constant axial speed. Leave the field blank (omit `inner_angle` or use
  `null` in JSON) to keep radial speed proportional to radius as before.
  [examples/spraydryer/hollow-cone.json](../examples/spraydryer/hollow-cone.json) uses 12° at the
  0.26 m inner diameter and 25° at the 0.38 m outer diameter.
- Incoming momentum enters the particle velocity used for transport on the
  injection step. The three passive tracers start at the inner edge, midpoint
  and outer edge. They keep separate launch velocities even in a shared cell.
  They follow local gas drag and gravity using each tracer's own shrinking
  diameter. Their paths are diagnostic. Only the Eulerian particle fields carry
  mass, momentum and energy in the chamber budgets.
- Under **Wall heat exchange**, choose a segment, set the overall coefficient
  `heat_transfer` in W/(m² K) and `ambient` in °C, or apply the values to all segments.
  Zero U insulates a segment and is the default. The outer gas cells exchange heat
  with fixed ambient reservoirs using the revolved wall area. This model omits wall
  thermal storage. The monitor offers wall heat flow and
  cumulative wall energy. Positive values add heat to the gas. JSON reports
  `wall_heat` in W and `wall_energy` in J.

### 3D paths on a 2D section

Select **3D paths** above the chamber. Drag to rotate, or adjust **Orbit** and
**Tilt**. The gas and particle fields stay on the x–z slice through the axis.
The wireframe shows the chamber walls. Dashed trajectory sections pass behind
the slice. Depth z increases downwards. A camera angle of ±90° places the slice
edge-on. **Reset view** returns to the initial camera angle.

The three representative drops start at azimuth zero with zero tangential
velocity. Gas drag transfers swirl to each drop. The solver accumulates the
signed angular displacement from each step's radial and tangential motion
before sampling the path. **Azimuth** in the history chart uses degrees and
continues past 360°. The flow solution remains axisymmetric. Runs saved before
angular tracking was added require one rerun for the 3D view.

To try it, import [examples/spraydryer/swirl-trajectories.json](../examples/spraydryer/swirl-trajectories.json)
and run the case. The launch at step 2400 gives the swirling inlet three seconds
to develop. Pick the gas **Velocity → Swirl** and scrub the second half of the run.

### Drying along trajectories

Under **Solver → Time integration**, enter a **Droplet launch time** or scrub to
a saved frame and click the button with its time. Click **Run simulation** to
apply it. At 2.5 s, three fresh diagnostic droplets leave the nozzle. The gas
and continuous spray evolve from startup as usual. The case file stores the
launch as `trajectory_step`, a whole number of solver steps from 0 through the
step before the end. Changing the time step in the dashboard keeps the launch
time.

Turn on **Paths** and hover over either side of a trajectory. **Droplet history**
highlights the selected path and plots the chosen quantity against flight time.
Move across the chart to locate the corresponding point in the chamber.
Use **Inner**, **Middle** or **Outer** when paths overlap. The history starts
at launch and ends at the selected snapshot or the outlet crossing.

- **Evaporation** is the water loss per droplet in µg/s. **Drying rate** is
  the same loss divided by that drop's dry mass, in kg water/(kg dry solids · s).
  Both are positive during drying and averaged over the preceding saved interval.
  The launch sample has no preceding interval and displays zero.
- [The tracers](../processlab/spraydryer/tracers.py) have individual heat and water
  balances. They sample local gas conditions once per step, apply the same
  heat-transfer and evaporation model in the passive limit, and stop at the
  outlet. They do not consume additional gas heat or add vapour to the simulation.
  The chamber and outlet distribution still describe the whole spray.

Each snapshot's `trajectories` contains three lists of new samples in launch
order, or an empty list before launch or without feed. The solver also saves
a snapshot at the exact launch step. Concatenate each path across snapshots.
Each sample records simulation `time` and flight `age` (s), `radius`, `x`, `y` and `z` (m),
`azimuth` (radians), `speed` and signed `tangential_speed` (m/s),
`temperature` (°C), `diameter` (µm), `water` (kg), `moisture` (kg/kg dry),
`evaporation` (kg/s per drop) and `drying_rate` (kg/kg dry/s).

### Turbulence and droplet spreading

Select **Solver → Gas model → k–ε** or import
[examples/spraydryer/turbulent.json](../examples/spraydryer/turbulent.json). Cases default to
`"turbulence": "laminar"`. For `"k-epsilon"`, **Boundaries** lets each inlet
specify `intensity` in percent (default 5) and `length_scale` in metres
(default 0.03). Use measured values where possible. Each ring uses its local
inlet speed including swirl, with `k = 1.5 (I U)²` for fractional intensity I
and `ε = 0.09^0.75 k^1.5 / length_scale`.

[turbulence.py](../processlab/spraydryer/turbulence.py) transports k and ε with
[standard k–ε coefficients](https://doc.openfoam.com/2212/tools/processing/models/turbulence/ras/linear-evm/rtm/kEpsilon/).
Production includes cylindrical shear, rotation gradients and hoop strain.
It is limited to 10 ε. Destruction and diffusion are implicit. Both fields
start from the inlet profiles and use flow-weighted inlet values for backflow.
The [smooth-wall approximation](https://doc.openfoam.com/2606/tools/processing/models/turbulence/ras/wall-functions/)
switches from a viscous estimate to a log law at y⁺ = 11.5. Check mesh
sensitivity, particularly near walls, in steep tapers and in strong swirl.
Scalar diffusion uses a two-point approximation on the sloped grid.

- Eddy viscosity `νt = 0.09 k²/ε` augments gas momentum diffusion. Pressure
  includes the isotropic turbulent stress. Gas enthalpy and composition mix
  with diffusivity `νt/0.85`. Droplet drag uses molecular viscosity alone.
- **Droplet diffusion** (`drop_diffusion`, enabled with k–ε by default)
  transports all seven spray inventories across internal faces with the same
  diffusivity. The estimate `Dp = νt / [Scp (1 + τp/T)]` uses local Stokes
  response time τp and an assumed eddy time `T = 0.15 k/ε`. Increase
  `particle_schmidt` from its default of 0.85 to reduce spreading. The default
  matches gas mixing, so drops with negligible inertia spread like vapour. This is an
  uncalibrated model. Spray momentum affects turbulence through mean gas shear.
- Inspect the particle **Loading** for dispersion. The three launch paths remain
  deterministic. Turbulent runs export `k` (m²/s²), `epsilon` (m²/s³),
  `eddy_viscosity` and `drop_diffusivity` (both m²/s). In empty cells the
  diffusivity estimates the response of a fresh droplet.

### Powder moisture distribution

The histogram in the **Powder moisture** tab shows the percentage of exiting particles in
each moisture band, in kg water/kg dry solids. Hover for the range and share.
**Current step** samples a single discharge. **Cumulative** includes every
step through the selected time, including those between snapshots. Each
outlet ring contributes its actual discharged particle count at its mean
moisture. The single population per cell cannot resolve within-ring variation.

The `outlet_moisture` object contains `step_counts`, `cumulative_counts`,
`bin_width` and the unbinned `cumulative_mean` (total water / total dry solids).
Index 0 holds completely dry particles. For indices 1–512 the range is
`((i-1) × bin_width, i × bin_width]`, up to the feed moisture. The chart
groups neighboring bins for readability and shows any remaining wet tail
beyond the group containing the 99.5th percentile in orange.

### Mesh targets

Request 2–192 rings and 2–512 rows. The mesher adds cells as needed for inlet edges,
the nozzle plane and profile corners. The viewer and exported `grid.nr` and `grid.nz`
use the actual counts. A spray edge within 1e-8 of an inlet edge shares its mesh
line with area weighting. Use up to 48 vertices with at least 0.1 mm axial spacing.

Angles accept decimals independently of the grid. More rings resolve narrower
radial gradients. More rows resolve changes along the dryer. A straight taper
already follows the exact wall angle. Axisymmetry excludes azimuthal variation.

### Small nozzles and time steps

For chamber-scale studies, choose **Solver → Spray mesh → Chamber grid**
(`fit_nozzle: false`). By default the mesher fits the nozzle rims, which
can create very thin rings from the inlet all the way to the outlet.
Chamber grid keeps the inlet boundaries and nozzle depth fitted. It integrates
mass and the three momentum components over the overlap of each ring with
the physical spray annulus. Droplet size, feed and launch speeds stay unchanged.
When both rims lie in one cell, that cell receives an averaged source. A
subcell hollow core and the local jet peak cannot be resolved this way.

Try [examples/spraydryer/small-nozzle.json](../examples/spraydryer/small-nozzle.json) for a 2 mm outer
diameter, 1 mm core, 25 m/s axial speed and 30 µm droplets. A 0.1 s startup
on 32 × 96 cells at 0.00025 s per step gives peak gas and spray Courant
numbers of 0.12 and 0.56. Halving the time step changes cumulative evaporation
by about 0.4%. Check your own outputs under both time and mesh refinement.

The monitor estimates a step for a peak Courant number near one from the
largest share of a cell's gas mass or spray volume that flows out in one transport step.
It checks gas everywhere and spray above 1e-10 kg/m³ loading. This threshold
only affects the diagnostic. Values above one can smear transients even when
the implicit solve converges. Local drag uses an exponential update with the
drag coefficient frozen over the step.
The allowed step range is 0.00001–0.1 s with up to 100,000 steps per run.

On the development Mac, 600 default steps at 96 × 240 took about 5 s
without visualization. A 192 × 512 case with 40.5° swirl and 15.5° spray
half-angle took about 16 s for 200 steps including HTTP streaming.
The server process held about 0.6 GiB after that run.
Pressure factor storage grows with rows times rings squared. Refining only
the rows is cheaper when the main gradient is axial.

## Check the model

```sh
uv run pytest -q tests/spraydryer
uv run pytest -qs tests/spraydryer/test_flow.py
uv run pytest -qs tests/spraydryer/test_dryer.py::test_startup_refinement
uv run python benchmarks/gs.py
uv run ruff check
```

With the server running, Playwright and its Chromium browser installed, run
`python tests/spraydryer/browser_workspace.py` to check reload and Undo in an isolated profile.
Pass `standalone/spraydryer.html`, built with `--pages`, to check the standalone page without
a server.

| Stage | What the harness checks |
| --- | --- |
| Mesh | JSON round-trip, invalid inputs, cylinder and frustum volumes and revolved surface areas |
| Gas | Local continuity in tapers, laminar pipe convergence, inlet splitting, spontaneous jet recirculation, outlet backflow, swirl reversal, spray feedback, contraction of cooled gas |
| Turbulence | Inlet and wall values, rigid rotation, shear, homogeneous decay, conservative diffusion and spray spread under time-step refinement |
| Outlet | Particle counts by moisture, dry and empty discharge, cumulative counts and a shortened last step |
| Spray | Conservative implicit upwinding at high Courant numbers, analytic slip decay, inert and dry feeds |
| Trajectories | Integrated evaporation and moisture loss, passive heat and water balance, wet-bulb plateau, partial outlet crossing |
| Exchange | Closed-cell energy and water, empty cells, gas saturation, wet-bulb plateau, falling rate to the sorption equilibrium, shrinkage and locked diameter, step-size sensitivity, gas density and isotherm values |
| Calibration | Falling rate against the wet-bulb rate of a single drop, recovery of a known critical moisture from a drying curve |
| Startup | Independent integrated chamber budgets, finite inventories, tracer exit, mesh and time-step sensitivity |
| HTTP | Static assets, case round-trip, streamed snapshots, shortened final step and rejection of invalid input |

At each step the solver checks dry air, total water, dry solids, particle count and
thermal enthalpy. The displayed peak is the largest normalized step imbalance.
For energy the solver subtracts signed wall heat from `new − old − in + out` and
normalizes by the magnitude of the previous inventory plus incoming energy and
absolute wall heat. Other budgets use the same calculation with zero wall term.
A relative error of 1e-10 or larger stops the run, as do nonfinite fields or negative
mass or count. Sensible enthalpy is signed relative to 0 °C.

The straight pipe test checks the outlet velocity profile and pressure drop
after 0.30 s. Pressure drops in Pa converge to the Poiseuille reference.

| Gas temperature | 8 × 24 | 16 × 48 | 32 × 96 | Reference |
| --- | ---: | ---: | ---: | ---: |
| 20 °C | 0.30504 | 0.32843 | 0.33503 | 0.33734 |
| 165 °C | 0.62251 | 0.66283 | 0.67410 | 0.67803 |

Example results on `Case()` at 6 s, the values for omitted fields, are regression references only.

| Rings × rows | Step (s) | Powder moisture (kg water/kg dry solids) | Solved pressure drop (Pa) |
| --- | ---: | ---: | ---: |
| 16 × 48 | 0.010 | 0.41782 | 7.66908 |
| 32 × 96 | 0.010 | 0.45242 | 7.60092 |
| 16 × 48 | 0.005 | 0.41285 | 7.67092 |

Doubling spatial resolution changes pressure drop by 0.9% and moisture by 8%.
Halving the step changes pressure drop by 0.02% and moisture by 1.2%. Refine time
and space independently for any new case. The tests check internal consistency.
These closures have no experimental calibration.

## Steady state and gradients

[steady.py](../processlab/spraydryer/steady.py) is a second solver for the same case files.
[residual.py](../processlab/spraydryer/residual.py) evaluates the balances and
[newton.py](../processlab/spraydryer/newton.py) solves them on one mesh.
Instead of marching in time it solves all balances of all cells as one nonlinear
system by Newton's method, and it is differentiable: one extra linear solve gives
the derivative of any result with respect to every input.

In the dashboard, open **Solver** and set **Solve for** to **Steady state**. The
chamber then shows the iterations in place of time steps. When the residual
reaches 1e-9 the run ends, and three things appear:

- **Sensitivity** in the monitor ranks the inputs by the change they cause in the
  chosen output for a 1 % rise of each. **%/%** gives the change relative to the
  output, `(∂y/∂p) · p/y`, and **unit/%** in the unit of the output,
  `(∂y/∂p) · p/100`. Temperatures count in °C, so 1 % of 165 °C is 1.65 °C. Inputs at
  zero have no such sensitivity and are left out. Hover a bar for details. Choose **All outputs × inputs**
  in its menu for every output against every input at once.
- Above the chamber, a list next to the field switches from its **Value** to its
  **Sensitivity** to any input: the change in each cell for the same 1 % rise.
  Fields can cross zero, so **%/%** refers to the largest value in the chamber here.
  It takes one forward solve per input.
- The phase list gains **Output influence**: the change in any output for heat, vapour or
  downward force added in each cell. The source is 1 % of the heat input, of the
  evaporation or of the axial momentum flow of the inlet gas. Where that reference is
  zero the map is per kW, g/s or N. These
  maps show where an intervention would matter, before deciding what it is.
- **Paths** fly the transient model's three diagnostic drops through the steady gas.

From Python or the shell:

```python
from processlab.spraydryer.case import Case
from processlab.spraydryer.mesh import build_mesh
from processlab.spraydryer.steady import Steady

case = Case(turbulence="k-epsilon")
steady = Steady(build_mesh(case), case).solve()
steady.report()["moisture"]  # 0.284 kg/kg
steady.gradient("moisture")["Hot air.air_temp"]  # -0.0040 per K
steady.gradient(lambda out: out["evaporation"] / out["gas_in"], ["Nozzle.feed"])
steady.influence("moisture")["enthalpy"]  # per W added to the gas of each cell
```

```sh
uv run python -m processlab.spraydryer.steady examples/spraydryer/turbulent.json --gradient moisture
```

Inputs are named `<patch name>.<field>`. Change `steady.inputs` before `solve()`
to move them without rebuilding the mesh. `solve(start=dryer)` continues from a
transient `Dryer`.

### How it differs from the transient model

It reuses the transient model's geometry, face fluxes, stress and diffusion terms,
wall functions and physical closures, and `tests/spraydryer/test_steady.py` checks one against
the other. The two are not identical:

- Velocities and pressure share one unknown vector, coupled through face fluxes
  with a pressure smoothing term (Rhie–Chow) instead of a projection.
- The spray is solids per volume plus moisture, heat and momentum per kg of solids.
  All drops hold the same solids, so the count is not a separate unknown. Inlet gas
  carries 1e-12 kg/m³ of fresh feed, so drop properties exist in every cell.
- Three switches of the transient model are smooth here, because Newton's method
  and gradients need them to be: the wall function blends between the viscous and
  logarithmic layers around y⁺ = 11.5, the drying rate has no jump at the critical
  moisture, and the wet-bulb root is differentiated implicitly.

On the `Case()` chamber with k–ε at 16 × 48 the steady state gives 129.70 °C,
5.89 g/s evaporated and 0.284 kg/kg powder moisture. The transient model settles
at 129.85 °C, 5.87 g/s and 0.292 kg/kg. Gradients match finite differences of the
steady solver to 1e-8, and reverse-mode differentiation through the transient
model ([adjoint.py](../processlab/spraydryer/adjoint.py)) to a few percent.

### Limits

- A steady state must exist. Laminar chambers with a spray usually keep moving, and
  the solver then stops with an error after its iteration limit. Use k–ε.
- The iteration starts from the transient model's impulsive start. If it finds no
  steady state, the dashboard runs the transient model for the case's duration and
  continues from there. Choose a duration of several residence times.
- Meshes of 1500 cells or more are first solved on a quarter and a half of their
  rings and rows, each starting from the one before. On the 32 × 128 pipe design
  this takes about 3 min, against 18 min through a transient start.
- If the finest mesh does not converge but a coarser one does, the result is that
  of the coarser mesh, with a warning. The starting case does this: it stops at
  16 × 64 after about 4 min. If no mesh converges, the solver restarts from a
  transient run of the case's duration. Choose several residence times.
- One iteration takes about 0.8 s at 16 × 48 and 2–5 s at 32 × 96, most of it in
  the Jacobian and its sparse factorisation. The gradient of one more output costs about 10 ms.
- Derivatives are with respect to the continuous inputs: flows, temperatures,
  humidity, turbulence, feed properties, drop size, spray speed and angle, sorption
  constants and wall heat transfer. Geometry and mesh are fixed.
- The standalone page has its own port of this solver. See
  [Steady state in the browser](#steady-state-in-the-browser).

### Steady state in the browser

The standalone page solves the same balances by the same iteration.
[newton.mjs](../js/spraydryer/newton.mjs) is a port of [steady.py](../processlab/spraydryer/steady.py):
the residual of every balance, the pseudo-transient Newton iteration, the outputs,
the adjoint gradients and the influence maps. JavaScript has no automatic
differentiation and no sparse direct solver, so two parts differ:

- The Jacobian comes from differences of the residual. No balance reads an
  unknown more than two cells away, so 25 groups of cells times 14 unknowns give
  it in 350 residual evaluations, or 700 two-sided ones for the gradients. The
  step is 1e-7 of each unknown: upwinding and limiters put kinks in the balances,
  and a larger step that straddles one gives the mean of two slopes. The wet-bulb
  root is refined to roundoff for the same reason.
- The linear solves use a banded LU with row pivoting, as a preconditioner for
  GMRES. Only the pressure is read two rows away. The factors leave that coupling
  out by moving it one row nearer, which halves the bands, and they are kept
  while GMRES still converges in 60 iterations with them. The `Case()` chamber at
  16 × 48 then takes 12 factorisations for 31 iterations.

On the `Case()` chamber with k–ε the page takes the same iterations as Python and
ends in the same state: 26 at 6 × 18 and 31 at 16 × 48, with the unknowns equal to within
2e-9 of their scales and the outputs to 14 digits. The gradients of all six
outputs in all 22 inputs agree with Python's adjoint to 2e-8 of the largest
change in each output, the influence maps to 2e-7, and both agree with central
differences of either solver to five digits. `tests/spraydryer/test_standalone.py` checks
this at 6 × 18.

At 16 × 48 the solve takes 35–50 s in Node.js and the gradients of all outputs
another 4 s, against 25 s in Python. A factorisation takes about 2.5 s there and
65 MB. At 32 × 96 one takes 16 s and 0.48 GB, so a preset at its own resolution
should take several minutes. That is an estimate from one factorisation, not a
measured run. Coarsen the mesh for a quick answer.

A fill-reducing ordering would not help much. With the unknowns in cell order
the factors of the full Jacobian hold 7.0 million entries at 16 × 48 and 55
million at 32 × 96 (bandwidths 472 and 920). SciPy's column ordering brings that
to 5.9 and 41 million. Its speed comes from compiled dense kernels.

It takes coarser meshes first and restarts from a transient run as Python
does. If that fails, or the factors would need
more than 0.75 GB, a note says so and the page falls back to marching. It runs the transient
solver until the outlet changes by less than 1e-7 over a quarter residence time,
then copies the settled state into a run with one input raised, marches that
until it settles again, and divides the change of each output by the rise. The
chart then says "finite differences". Stopping during this second stage keeps the
steady state. At 16 × 48 the `Case()` chamber settles in about 8 s and its 22
inputs take another 35 s. These slopes agree with the Python steady solver as
closely as the two models agree, a few percent, and there are no influence maps.
A case that never settles ends with an error after 75 residence times.

### Reading the gradients

The gradient of an output is one number per input, and the adjoint behind it is
one number per balance per cell. The dashboard shows both:

- The sensitivity chart multiplies each derivative by a 1 % rise of its input,
  so that inputs with different units can share one axis. The sign is the colour.
  This answers "which knob matters". The chart for one output lists every input
  that moves it, largest first, and counts the rest. **All outputs × inputs**
  shades each cell against the largest change in its column, since the outputs
  can have different units too. Rows are ordered by their strongest cell. Click a
  column for the chart of that output.
- The influence maps show the adjoint itself in the chamber, scaled to 1 % of the
  matching stream. The exported results hold them per kW, g/s and N. Blue cells lower the output and red cells raise it. This
  answers "where would it matter": heat is worth most where wet drops pass, and
  little behind them.

For a change of several inputs at once, add the bars: the outputs are linear in
the inputs for small changes. The exported results hold all derivatives under
`sensitivities` of the last frame.

The chart draws whatever outputs and inputs `sensitivities` holds. To
differentiate another output, add its name to `OUTPUTS` in
[steady.py](../processlab/spraydryer/steady.py). A row in `metrics` of
[charts.js](../processlab/web/spraydryer/charts.js) gives it a title and unit, and without one
its name is shown as it is. The charts are drawn by
[sensitivity.js](../processlab/web/common/sensitivity.js), which the belt dryer shares.

## Energy and cost

[economics.py](../processlab/spraydryer/economics.py) turns the streams of either solver into
energy use, heat losses and process cost. The **Energy & cost** tab lists them,
every one can be plotted, and the steady sensitivity chart
ranks the inputs for cost per powder, energy per powder and recoverable heat.

Set prices and assumptions under **Costs**, or in the case file as `economics`.
They do not act on the flow. Run again to apply a change. The defaults are
placeholders, not quotes or measurements.

| Key | Default | Meaning |
| --- | ---: | --- |
| `energy_price` | 0.08 €/kWh | Heater fuel or steam |
| `electricity_price` | 0.20 €/kWh | Fan |
| `heater_efficiency` | 0.9 | Heat into the feed streams per unit bought |
| `fan_pressure` | 3000 Pa | Pressure drop of the whole plant. The solved chamber drop is a few Pa and is not added |
| `fan_efficiency` | 0.65 | |
| `other_cost` | 0 €/h | Labour, maintenance, capital |
| `ambient_temperature` | 20 °C | Reference state, and where air and feed come from |
| `condenser_temperature` | 20 °C | Exhaust leaving the heat recovery. Not below ambient |
| `recovery_efficiency` | 0.7 | Share of the ideal recovery down to that temperature |

Raw material, the atomizer's drive and the cost of the recovery equipment are not included.

### Accounting basis

Dry air, solids and liquid water at ambient temperature carry no heat. Inlet humidity
counts as ambient vapour, so neither its latent heat nor the fuel behind a
direct-fired heater's moisture is bought. With the gas inlets and feed warmed
from ambient,

    heat_input = recoverable_heat + unrecoverable_heat + heat_storage

- `heat_input` is the sensible heat given to the inlet air and the feed.
  `fuel_power` is that divided by the heater efficiency. A stream colder than
  ambient enters the balance but is not billed or credited.
- `recoverable_heat` is what cooling the net exhaust to the condenser outlet
  releases, sensible and latent, times the recovery efficiency. Water condenses
  down to saturation at that temperature, at most as much as the dryer added.
  Above the exhaust dew point there is no latent part.
- `unrecoverable_heat` is the rest of the exhaust (`exhaust_loss`), the heat
  leaving through the walls (`wall_loss`, negative for a gain) and the sensible
  heat in the powder (`powder_heat`).
- `heat_storage` is the heat building up in the chamber gas and drops. It is zero
  at steady state. In a transient run the figures are those of one time step.

Product is the powder leaving through the outlet, including its residual moisture
(`specific_cost`, `specific_energy`). `specific_cost_dry` is per kg of dry solids.
Cost is `energy_cost` (heater and fan) plus `other_cost`. `recoverable_value` is
what the recoverable heat would cost to buy, and is not subtracted.
`specific_energy` counts bought heat and fan power. `heat_per_water` is the billed
heat per kg evaporated. Per-product figures stay blank until the powder carries
10% of the fed solids.

In Python the same names are entries of `report()` and `outputs()`, in SI units,
with costs in € per hour and per kg.

## Model and limits

- [case.py](../processlab/spraydryer/case.py) defines the JSON format, example values and input ranges.
  [mesh.py](../processlab/spraydryer/mesh.py) creates annular quadrilateral cells with exact frustum
  volumes, a station at each wall corner and ring edges at the inlet perimeters.
  Spray rim fitting is optional.
  Each depth has one positive outer radius. Internal obstacles are outside this version.
- [flow.py](../processlab/spraydryer/flow.py) advances axial and radial momentum and specific
  angular momentum `r uθ`, including centrifugal acceleration and cylindrical
  viscous terms. The axis is symmetric and gas walls are stationary and no-slip.
  Each substep uses two pressure–velocity iterations with fixed advecting fluxes.
  A Poisson solve corrects the shared face mass fluxes for local continuity.
  [linear.py](../processlab/spraydryer/linear.py) factors the pressure system once per mesh
  with banded Cholesky and reuses triangular solves.
  Fast rotation can trigger smaller gas steps. The laminar solver also
  substeps near-axis diffusion. Turbulent runs treat curvature diffusion implicitly.
- The initial velocity comes from projecting the imposed inlet flux from rest.
  The initial pressure is set to zero to discard the startup impulse. Thereafter
  the pressure drop is the area-weighted pressure extrapolated to the inlet
  relative to the zero-gauge outlet. The hydrostatic head of the mixed inlet gas
  is excluded.
- The gas is an ideal gas at 1 atm. Its density follows the local temperature
  and humidity, 0.80 kg/m³ for the default inlet at 165 °C. Faces carry mass
  fluxes and cells store velocity, so the pressure equation keeps constant
  coefficients (a low-Mach projection). After each exchange step, the gas that
  no longer fits its cell at 1 atm becomes the net outflow the next projection
  enforces. Heating, cooling and evaporation therefore expand or contract the
  flow one step late. In the default run cell masses stay within 0.07% of the
  ideal-gas value. A moving front between 165 °C and 80 °C streams reaches 1.7%.
  Buoyancy acts on the density difference from the mixed inlet gas.
  Gas stress and droplet drag use local dynamic viscosity from
  [Sutherland's law for air](https://doc.comsol.com/6.3/doc/com.comsol.help.cfd/cfd_ug_fluidflow_high_mach.08.43.html)
  with 1.716 × 10⁻⁵ Pa·s at 273 K and a Sutherland constant of 111 K.
  Humidity has no direct effect on viscosity. The dashboard displays µPa·s
  and the exported `viscosity` field uses Pa·s. The model omits viscous heating.
  First-order upwinding adds numerical diffusion even with droplet diffusion off.
- [model.py](../processlab/spraydryer/model.py) transports gas scalars and a single population
  of shrinking spheres with [implicit signed upwinding](../processlab/spraydryer/transport.py).
  A [CPU line Gauss–Seidel kernel](../native/sweep.cpp) works directly on PyTorch
  tensors with five coefficients per cell. It solves each radial row exactly,
  sweeping down and up in turn from the previous field. Independent systems,
  such as k and ε, are interleaved in one call. It checks each component's L1
  residual against 1e-14 times its right-hand-side norm and stops the run
  if the iteration limit is reached without convergence.
  [The GS benchmark](../benchmarks/gs.py) compares the native line solver
  with vectorized red–black sweeps in eager Torch. It checks solution agreement
  and times one momentum system with a single CPU thread.
  The accepted face flows transport inventories before local exchange. The gas
  momentum solve then includes the reaction from drag and vapour entrainment.
  Particle velocities relax by drag with gravity and centrifugal acceleration.
  Drag is Stokes drag times `1 + Re^(2/3)/6` up to Re = 1000 and `0.424 Re/24` above,
  as in OpenFOAM's
  [SphereDragForce](https://github.com/OpenFOAM/OpenFOAM-dev/blob/master/src/lagrangian/parcel/submodels/Momentum/ParticleForces/Drag/SphereDrag/SphereDragForce.C).
  Re uses the slip speed at the start of the step. The frozen coefficient keeps
  the exponential update exact. Droplet diffusion still uses the Stokes response time.
  The solver recomputes diameter from constituent volumes and number. Drops shrink
  with their water down to `critical_moisture`. Below it the outer diameter stays
  fixed. Solids remain in transport after drying. No wall deposition is modeled.
- [physics.py](../processlab/spraydryer/physics.py) couples the heat and water balance of the
  drops in each cell, following the droplet laws of OpenFOAM's
  [liquidEvaporationBoil](https://github.com/OpenFOAM/OpenFOAM-dev/blob/master/src/lagrangian/parcel/submodels/Reacting/PhaseChangeModel/LiquidEvaporationBoil/LiquidEvaporationBoil.C)
  and the
  [Fluent theory guide](https://www.afs.enea.it/project/neptunius/docs/fluent/html/th/node253.htm).
  - Nu and Sh follow Ranz–Marshall, `2 + 0.6 Re^1/2 Pr^1/3` and `2 + 0.6 Re^1/2 Sc^1/3`,
    with Pr = 0.7 and Sc = 0.6. Conductivity `cp μ/Pr` and `ρD = μ/Sc` use the air
    viscosity at the film temperature `(2 Tdrop + Tgas)/3`.
  - The evaporation rate is `Sh π d ρD ln(1 + B)` with `B = (Ys − Y)/(1 − Ys)`.
    `Ys` is the saturated vapour mass fraction at the drop temperature from the
    Antoine equation at 1 atm. The vapour pressure is capped at 0.999 atm, so a drop
    near 100 °C boils as fast as heat arrives. Condensation is not modeled.
  - Evaporation takes its latent heat from the drops. The wet-bulb temperature
    follows from the balance. The Bird correction `φ/(e^φ − 1)`, with
    `φ = ṁ cp,vapour/(Nu π d λ)`, reduces heat transfer to evaporating drops.
  - Below `critical_moisture` the rate is the wet-bulb rate of the local gas times
    `(X − Xeq)/(Xcritical − Xeq)` (a linear characteristic drying curve, as in
    [Langrish and Kockel](https://doi.org/10.1016/S1385-8947(00)00384-3)). Neither
    reference code has a falling-rate law for drops with solids. The transfer
    coefficients use the film temperature of the warming particle, so the rate
    runs up to about 12% above the strictly linear curve.
  - The equilibrium moisture `Xeq` follows the GAB isotherm
    `Xm C K aw/((1 − K aw)(1 − K aw + C K aw))`. The water activity `aw` is the
    relative humidity of the gas at its own temperature at the start of the step.
    `Xeq` is capped at the critical moisture. Particles drier than `Xeq` do not
    take water back up. The default constants are illustrative, not measured.
  - Each cell takes one backward Euler step for drop temperature, water, gas
    temperature and gas humidity. Chandrupatla's bracketed root finding solves
    for the wet-bulb temperature and, where the surface is still wet, for the
    drop temperature to 1e-9 K. The update conserves water and energy to
    roundoff whatever the convergence.
  - [calibrate.py](../processlab/spraydryer/calibrate.py) dries one drop in a steady air
    stream with the same closures. `fit_critical_moisture` fits the critical
    moisture to a measured drying curve by least squares:
    `uv run python -m processlab.spraydryer.calibrate curve.csv --air-temp 70 --speed 1 --diameter 1500`.
    The CSV holds time in s and moisture in kg water/kg dry solids.
  The energy budget includes sensible heat and vapour latent heat relative to liquid
  at 0 °C. It excludes mechanical energy. Moisture is on a dry basis. Recovery is
  cumulative discharged solids divided by cumulative injected solids.

## Local API

`GET /spraydryer/api/default` returns the starting case, limits, designs and the values of
omitted fields (`omitted`). Both POST endpoints take a JSON
case object. Omitted keys inherit those values. If supplied, `patches` replaces the
entire patch list. Boundary
conditions belong on patches. Top-level fields such as `air` are rejected. Each snapshot reports moist gas rates in kg/s
by patch in `gas_inlets` and their sum in `gas_in`.

`gas_out` is net discharge. `gas_backflow` is the positive rate entering through
the outlet, with inlet-averaged humidity and specific enthalpy and zero incoming
momentum. Outlet temperature and humidity sample only exiting gas. `reverse_volume`
is the chamber volume fraction with negative axial gas speed. `continuity` is
the largest absolute departure of a cell's net mass outflow from its target,
divided by the total inlet mass flow.
The solver stops if this exceeds 1e-9.

`POST /spraydryer/api/steady` streams the same header with `steady: true`, then one snapshot
per iteration of the [steady solver](#steady-state-and-gradients). `time` and
`step` hold the iteration and `residual` the scaled residual. The last snapshot has
`converged: true`, the drop `trajectories`, `sensitivities` (`inputs`,
`gradients[output][input]` in API units and the `method` that found them) and
influence fields named
`influence_<output>_<heat|vapour|push>`. `tangents[input][field]` holds the change
of each cell field per unit of each input, on meshes up to 12,000 cells. A `note`
record reports a transient start.

`POST /spraydryer/api/mesh` returns the validated
case and grid. `POST /spraydryer/api/run` returns newline-delimited JSON, beginning with
that same header, then snapshots including the initial and final states. A record
with an `error` key indicates a failed run. Disconnecting cancels computation.

The dashboard uses `POST /spraydryer/api/run?progress=1`. Between full snapshots it
streams lightweight `progress` reports with the overall `steps` count at
roughly 0.3 s intervals, checked after each completed step. The monitor
shows live values while the chamber shows the last full field and its time.
The export includes these reports in `history`. The plain endpoint retains
the snapshot-only format. The server logs completion, rejection, disconnects
and solver failures.

```sh
curl -N -H 'Content-Type: application/json' --data @examples/spraydryer/two-inlets.json \
  http://127.0.0.1:8765/spraydryer/api/run > run.ndjson
```

Field arrays are flattened in axial-major order, with radius varying fastest.
At station `i`, ring edge `j` is at `grid.radius[i] * grid.x[j]` metres.
Tracks store fractional radius and depth in metres. The `path` array holds
intermediate samples since the previous snapshot. API units are SI except
temperatures in °C and diameters in µm. Humidity is kg vapour/kg dry air.
Powder moisture is null without measurable solids discharge. Particle properties
in empty cells are zero placeholders. The viewer masks them below 1e-10 kg/m³.
