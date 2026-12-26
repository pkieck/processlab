# Granulator

A model of fluidized bed spray granulation by layering (coating), batch or continuous,
with a local dashboard. It is a sister project of the spray dryer and the
[belt dryer](beltdryer.md) and shares their case format, server and page layout.

The model has two coupled parts:

- a **population balance** for the particle size distribution, after Heinrich, Peglow,
  Ihlow, Henneberg and Mörl (2002): every particle grows at the same rate, product leaves
  through a classifying outlet or an external screen and mill cycle;
- a **bed heat and water balance** over the bed height, reduced from Heinrich and Mörl
  (1999): a liquid film covers part of the particle surface (the degree of wetting) and
  evaporates into air that rises through a stack of compartments;
- a **spray deposition profile** from a top or bottom nozzle, after the jet model of
  Grünewald, Dinkova and Kind (2007) with the collection efficiency of a wet scrubber.

The equations below follow the published model structure. The deposition equation is taken
from Grünewald et al. (2007), its constants are attributed to Löffler (1988). The
[references](#references) state what has not been checked. Treat the constants and the
reductions listed under [Limits](#limits) as a first version.

## Run

Open [processlab.html](../standalone/processlab.html) directly in a modern browser and pick
the **Granulator** tab for
the [standalone JavaScript version](#standalone-page). It works offline.

To use the Python solver with the same dashboard, run

```sh
uv sync
uv run processlab
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/) and pick the **Granulator** tab, or open the
app alone at [127.0.0.1:8765/granulator/](http://127.0.0.1:8765/granulator/). Use `--port` to
change the port. The server
binds to loopback. Stop it with Ctrl+C. The solver uses NumPy and SciPy. D3 is bundled.
The first sync needs a C++ compiler for the spray dryer's kernels.

Click **Theory** in the header for a primer on growth, fluidization, spray deposition,
drying, continuous operation and weirs.

1. Pick a **Design** or edit the inputs. **Process** holds the mode, the fluidizing air
   and the spray. **Solids** holds the starting bed and the nuclei. **Outlet** applies to
   continuous operation. **Solver** sets the size grid and the times.
2. Click **Run simulation**. Snapshots stream in while the run proceeds.
3. The centre panel draws the granulator at the selected snapshot: bed height, a sample of
   particles drawn by mass with their relative sizes, and the air, spray and product
   streams. The nozzle sits where the case puts it. The spray cone ends where 95 % of the
   drops have been caught. Compartments are shaded by their degree of wetting and
   particles are coloured by the local solids temperature. Three charts below show where
   the spray lands, the wetting and the temperatures over the bed height. Beside it is the size distribution of the bed, of the start and of the product
   withdrawn since the previous snapshot. Dashed lines mark the cut, the screens and the
   mill size. Tick **Log sizes** for a logarithmic size axis.
4. Scrub or play the snapshots. The monitor on the right plots any three histories.
5. **Export case** saves the inputs. **Results JSON** saves the inputs, grid and snapshots.

| Design | What it shows |
| --- | --- |
| Batch coating | 15 kg of 500 µm cores gain a 54 µm layer in two hours |
| Batch coating, bottom spray | A shallow bed sprayed from the distributor. The spray reaches 7–10 cm |
| Continuous, classifying outlet | Nuclei feed and coarse product reach a steady state |
| Continuous, screen and mill | Milling oversize to 600 µm settles after damped swings |
| Screen and mill, oscillating | Milling to 450 µm gives a sustained limit cycle |
| Three chambers with overflow weirs | A horizontal granulator: two spray chambers and a cooling chamber |
| Three chambers with underflow gaps, screens and mill | Gaps level the bed weights. The screened stream over the last weir feeds a mill cycle |
| Batch, too much spray | The spray exceeds the drying capacity and the bed floods |

The same cases are in [examples/granulator/](../examples/granulator).

## Transient sensitivities

After **Run simulation** finishes, open **Sensitivity** in the run monitor. Choose an
output and a window, then click **Calculate sensitivities**. This repeats the completed
case and runs a discrete adjoint backwards through it. Edits to the form take effect
after the next simulation. **Results JSON** includes the selected objective, window,
input values and slopes after calculation.

A batch defaults to the final state. Continuous operation defaults to the last quarter
of the run. Neither requires a steady bed. For the oscillating design, the default
window covers hours 45 through 60. Try a longer window to see how much the result
depends on where the cycle ends.

| Output | How the window is used |
| --- | --- |
| Bed d₅₀, temperature, water loading, mass | Final value or time average of the linearly interpolated snapshots |
| Bed d₅₀ standard deviation | Spread over time of the snapshot medians, with the same time weights as the mean |
| Product mass | Total dry solids withdrawn in the window |
| Product rate, recycle rate | Total dry solids in that stream divided by window duration |
| Product d₅₀ | Median of the pooled product mass distribution, undefined without product |

For a chamber train the bed mass covers the whole train. The other bed outputs describe
the last chamber. Product and recycle use interval totals. If the window starts inside a
reporting interval, it includes the corresponding fraction of the interval's withdrawals.
Use a short enough snapshot interval to resolve oscillations. Changing this interval can
also change the solver's time steps.

The chart shows the local response per 1% increase in an input, as %/% or in the output
unit per %. A zero input has no percentage increment and is omitted from the chart.
The API returns derivatives per input unit. For example, to calculate how the pooled
product median changes with mill size, run

```python
from processlab.granulator.adjoint import sensitivities
from processlab.granulator.designs import designs

case = designs()["oscillating"][2]
for record in sensitivities(case, "product_d50", window=0.25):
    if "sensitivities" in record:
        slopes = record["sensitivities"]["gradients"]["product_d50"]
        print(record["value"], slopes["mill_diameter"])
```

The same request goes to `POST /granulator/api/adjoint` as a JSON object with `case`,
`output` and `window` (fraction of duration, zero for the final state). The response
streams progress followed by the result or an error. Chamber inputs use one-based keys
such as `1.spray`. The output keys are `d50`, `bed_temp`, `moisture`, `bed_mass`,
`d50_std`, `product`, `product_rate`, `recycle_rate` and `product_d50`.

### How to interpret a slope

The forward pass saves a checkpoint per snapshot. The reverse pass replays one interval
at a time, retaining accepted drying substeps and weir transfers only for that interval.
It transposes the two growth stages, the active flux limiter, discharge, screening and
chamber exchange. Drying and weir balances use transposed linear solves at the converged
states. Small central differences of local residuals and feed distributions supply
partial derivatives. Initial bed size, mass and temperature enter through the initial
state as well.

The derivative holds the step schedule fixed. A changed input can cause a different
number of steps, move an outlet strip across a compartment boundary, switch the active
flow limit or reverse flow in a gap. At such a switch a unique slope may not exist.
At zero flow through a gap the derivative uses the forward donor. Check important slopes
with several small perturbations and compare windows before extrapolating. A terminal
sensitivity can grow as an oscillation shifts phase. A failed implicit solve cannot
provide a valid gradient.

## Standalone page

The **Granulator** tab of [processlab.html](../standalone/processlab.html) contains the
dashboard, D3, the eight designs and the solver. **Run simulation** starts a Web Worker that streams
snapshots to the page. **Stop** terminates it. Both versions use the same case and
results JSON formats.

### Hosting with Spraydryer

`uv run python js/build.py --pages` writes one page per app into `standalone/`.
Copy `granulator.html` and `spraydryer.html` into any directory on the same static
site. Link to them using relative paths, such as `./granulator.html` and
`./spraydryer.html`. Neither page needs API routes or additional assets. If the
site sets a content security policy, allow the embedded scripts and styles and
`blob:` workers for these pages.

A link like `./granulator.html?design=gaps` opens the underflow train on the first
visit. Each link keeps its own draft in browser storage, separate from the main
page and Spraydryer. The design keys are `batch`, `bottom`, `classifier`, `cycle`,
`oscillating`, `chambers`, `gaps` and `wet`.

### Rebuilding

After changing the dashboard, case defaults, limits, designs or JavaScript solver, run

```sh
uv run python js/build.py
```

The [build](../js/build.py) embeds the Python defaults and replaces the HTTP
[backend](../processlab/web/granulator/backend.js) with a [worker adapter](../js/granulator/backend.js).
The bundler is shared by all three apps. The gas properties and array helpers in
[js/common/](../js/common) are shared with the belt dryer.

Keep [model.mjs](../js/granulator/model.mjs), [train.mjs](../js/granulator/train.mjs),
[physics.mjs](../js/granulator/physics.mjs), [numerics.mjs](../js/granulator/numerics.mjs),
[case.mjs](../js/granulator/case.mjs), [gas.mjs](../js/common/gas.mjs) and the shared
[numerics.mjs](../js/common/numerics.mjs) in sync with the Python equations and input checks.
The JavaScript solver uses double precision. Roundoff can change when a drying step
is split, particularly during startup of an initially dry cooling chamber.

## Model

### Size distribution

[model.py](../processlab/granulator/model.py) solves

```
∂n/∂t + G ∂n/∂d = nuclei + recycle − product,      G = 2 Ṁ / (ρ A)
```

for the number density `n(d, t)`. `Ṁ` is the sprayed solids rate that reaches particles,
`ρ` the particle density and `A` the total particle surface. Solids deposit in proportion
to surface, so the diameter growth rate `G` is the same for every size.

- **Grid.** Finite volumes in diameter, with equal class widths (`grid: "linear"`, from
  zero) or widths in proportion to size (`"geometric"`, from `min_diameter`). The
  geometric grid resolves fine nuclei beside coarse product with fewer classes. It is
  solved in `ln d`, where the classes are uniform. Both grids agree to 0.3 % in the batch
  test.
- **Transport.** Upwind fluxes with the Koren limiter and Heun's method. The step keeps
  the growth below 0.4 classes at any occupied face.
- **Mass.** On a grid the growth rate is set so that the mass gained by particles crossing
  class boundaries equals the deposited mass exactly. It tends to `2 Ṁ / (ρ A)` as the
  grid is refined (0.1 % apart at 200 classes). The solids balance closes to roundoff.
- **Dust.** A share `overspray` of the sprayed solids dries before reaching a particle.
  Spray that passes through the bed from a bottom nozzle adds to it. The filter returns
  the share `dust_return` of this dust to the bed, and the rest leaves the process with
  the exhaust (`dust_return: 0` removes all dust). Of the returned dust the share
  `dust_integration` sticks to particles and grows them like sprayed solids. The rest
  stays in the bed as nuclei with a normal mass distribution (`nuclei_diameter`,
  `nuclei_spread`). `seed_feed` adds external nuclei with the same sizes.
- **Bed mass control.** In continuous operation product is withdrawn so that the bed mass
  stays at `bed_mass`, up to what the outlet opening passes and up to `max_discharge`.
- **Outlet opening.** Bed material leaves through a round opening in one side of the wall
  (`outlet_diameter`, centre at `outlet_height`). It passes
  `C ρ₀ A √(2 g H₀)` of bed material (Jones and Davidson 1965, `outlet_coefficient` C ≈ 0.5
  for a sharp edge), with the bulk density `ρ₀` and the bed depth `H₀` above the opening
  at incipient fluidization. Only the part of the opening below the bed surface counts.
  With the bed surface below the opening nothing leaves and the bed grows until it
  reaches it. Product carries the water and heat of the compartments at its height.
  - *Classifying outlet*: particles leave with probability `Φ((d − cut)/(sharpness · cut))`,
    a cumulative normal curve.
  - *Screens and mill*: unclassified bed material is withdrawn. The share between the
    two screens is product. Undersize returns unchanged. Oversize returns milled to a
    normal mass distribution (`mill_diameter`, `mill_spread`). Both screens use the same
    relative sharpness. The cycle has no hold-up or delay.
- **Initial bed.** `bed_mass` of seeds with a normal mass distribution.

Without nuclei a classifying outlet runs out of particles, and with too many the bed
cannot reach product size and its mass rises above the setpoint. The dashboard warns in
both cases. The screen and mill cycle makes its own nuclei, and oscillates when the mill
makes too many at once, as in Heinrich et al. (2002) and Radichkov et al. (2006).

### Spray deposition

Drops leave the nozzle along the vessel axis and are caught by the particles in their
way. Along the spray path `z` the drop flow decays by the capture law that Grünewald et al.
(2007) use for drops caught by particles. The [theory guide](granulator-theory.md) derives
it:

```
dṀ/dz = −λ Ṁ,     λ = 3/2 · (1 − ε_jet)/ε_jet · η / d32
η = (St/(St + a))^b,     St = ρ_drop u_drop d_drop² / (18 μ d32)
```

`ε_jet` is the voidage inside the spray jet (`jet_voidage`), which the atomizing air keeps
well above that of the bed. `η` is the impingement efficiency of a drop on a single
particle, the wet scrubber model of Löffler (1988), with `a` and `b` tabulated against the
Reynolds number of the particle in the jet. Every drop that hits a particle sticks.

- **Top spray** (`nozzle: "top"`) points down. Drops fly unhindered to the bed surface and
  are caught from there downward. A nozzle below the bed surface sprays from its own
  height. Drops that reach the distributor land in the lowest compartment.
- **Bottom spray** (`"bottom"`) points up from `nozzle_height`. Drops that pass the bed
  surface dry in the freeboard. Their solids return as nuclei, in addition to `overspray`,
  and their water joins the exhaust.

Each snapshot reports the share landing in each compartment (`profile.spray`), the depth
at which 95 % of the drops are caught (`spray_reach`) and the share lost as dust
(`spray_dust`). With the default 40 µm drops at 20 m/s the spray penetrates 3 to 4 cm of
a 500 µm bed, so a top spray wets only the uppermost compartment.

### Bed drying

The bed is split into `compartments` of equal solids mass over its height. Each holds its
own water and enthalpy. The size distribution is common to all. Air crosses the
compartments in turn from the distributor up, and within each:

```
evaporation = Ṁair (Ysat(T) − Yin) (1 − exp(−NTU φ)),     NTU = β ρair A / Ṁair
heat        = Ṁair cp (Tin − T) (1 − exp(−α A / (Ṁair cp)))
φ           = min(1, water / (ρwater δ A))
```

`φ` is the degree of wetting: the share of the particle surface covered by a film of
thickness `δ` (`film_thickness`). Only that share evaporates. All of the surface takes
heat. Solids, with the water and heat they carry, exchange between neighbouring
compartments at the rate `compartments² / mixing_time`, so `mixing_time` is the time to
mix the whole bed height. One compartment gives the well-mixed bed.

Water and enthalpy are integrated with backward Euler and Newton's method in steps of at
most 30 s inside each growth step. The transfer area of a fluidized bed is so large that
the air reaches the solids temperature within the lowest compartment, and the spray zone
is dried by air that is already cool and humid. With fast mixing the bed is uniform to a
fraction of a kelvin. With slow mixing the spray zone runs cooler and wetter than the
bottom. When the spray exceeds what the air can take up, `φ` reaches 1, water
accumulates and the dashboard reports a flooded bed.

- Sherwood and Nusselt numbers follow Gnielinski (1980) for beds, with the Sauter
  diameter, `Re/ε` and the factor `1 + 1.5 (1 − ε)`. Pr = 0.7, Sc = 0.6.
- The bed voidage follows `ε = ((18 Re + 0.36 Re²)/Ar)^0.21`, between 0.4 and 0.95.
- Minimum fluidization uses Wen and Yu (1966), terminal velocities Haider and Levenspiel
  (1989). The bed pressure drop is the bed weight over the cross-section.
- Gas properties, the Antoine vapour pressure and the enthalpy reference (liquid water at
  0 °C) are those of the spray dryer ([gas.py](../processlab/gas.py)).
- Water and energy balances close to roundoff.

### Chambers and weirs

With a non-empty `chambers` list the granulator is horizontal: a row of fluidized
chambers of common `width`, each with its own `length`, air `velocity` (superficial, at
its inlet temperature), `air_temp` and `spray`. Every chamber is a bed of its own with
its size distribution, height compartments, nozzle and dust handling
([train.py](../processlab/granulator/train.py)). Nuclei (`seed_feed`) enter the first chamber. The
starting `bed_mass` is spread over the chambers by length.

Solids pass the weir at the downstream end of each chamber as a liquid would:

```
overflow:   Ṁ = 2/3 · C ρ (1 − ε) b √(2g) h^1.5        h: bed level above the crest
underflow:  Ṁ = C b s √(2 ρ₀ Δp)                       s: gap height, Δp: difference in bed weight per area
```

`weir_height` is the crest height or the gap height, `C` is `weir_coefficient`. An
overflow weir holds the bed at its crest. A gap levels the bed weights of the two
chambers and lets solids flow either way. The last chamber needs an overflow weir. Its
stream is the product (`discharge: "weir"`), or it is screened, with fines and milled
oversize returned to the first chamber (`"screen-mill"`). Chambers exchange solids every
60 s or less. The exchange solves all weirs together for the levels at its end, so the
levels follow the weir laws and `weir_coefficient`, not the exchange step. `wall_loss`
is shared between the chambers by their length.

The dashboard draws the row from the side, with bed levels, weirs and nozzles. Click a
chamber or use the selector to show its size distribution, profiles and histories.

### Limits

- Growth is by layering only. There is no agglomeration, attrition or breakage in the bed.
- One particle density for cores and coating. No shell porosity.
- The drying side does not act on the growth side. Overspray is an input, not a result of
  the drying conditions, and a flooded bed still grows by layering.
- All spray water that lands joins the film on the bed. The water of the overspray leaves
  with the exhaust.
- The bed is resolved over its height only. The spray zone has no radial extent, so the
  local wetting next to the nozzle is averaged over the cross-section.
- Solids deposit in proportion to surface over the whole bed. A spray zone that coats only
  the particles passing through it, with its residence time distribution, is not modelled.
- Drops do not dry before they land, do not rebound and do not bridge particles. The jet
  voidage is an input.
- A Wurster tube is not modelled.
- The weir laws are the hydraulic formulas for a liquid with one coefficient for both
  kinds. They are not fitted to fluidized solids. Chambers do not exchange gas, and a
  weir passes all sizes alike: fines do not prefer the overflow, coarse particles do not
  prefer the gap.
- Dust comes from the spray only. Fines are not blown out of the bed, and the share that
  sticks to particles is an input, not a result of the wetting.
- The vessel is not axisymmetric: the nozzle is on the axis and the outlet on one side. The
  model resolves height only, so the distance between spray zone and outlet plays no part.
- The vessel `height` gives the freeboard and warnings when the bed outgrows the vessel or
  covers a top nozzle. There is no elutriation, transport disengaging height or freeboard
  drying beyond the dust of a bottom spray.
- Only the first drying period: the solids hold no bound water.
- Gas that could carry out part of the bed raises a warning. Nothing is elutriated.

The equations, their sources and the numerical method are set out in the
[theory guide](granulator-theory.md).

## Local API

`GET /granulator/api/default` returns the starting case, the input limits and the designs.
`POST /granulator/api/run` takes a case object. Omitted keys take their defaults, unknown keys are
rejected. It returns newline-delimited JSON: a header with `grid` (`diameters`, `edges`,
`widths` in µm) and the validated `case`, then one snapshot per `interval` including the
initial state. A record with an `error` key reports a failed run.

```sh
curl -N -H 'Content-Type: application/json' --data @examples/granulator/screen-mill.json \
  http://127.0.0.1:8765/granulator/api/run > run.ndjson
```

Units: flows in kg/h, times in h, diameters in µm, temperatures in °C, humidity in kg
vapour per kg dry air, everything else SI. `q3` and `product_q3` are mass density
distributions in 1/µm by class. `product_q3` covers the product withdrawn since the
previous snapshot and is null without any. Rates (`product_rate`, `recycle_rate`,
`milled_rate`) are averages over the same span. `growth` is `dd/dt` in µm/h and `layer`
the thickness added to every particle since the start. `errors` holds the relative
solids, water and energy balance errors. `profile` holds, per compartment from the
distributor up, the mid `height` (m), the `spray` share landing there, `wetting`,
`solid_temp`, `gas_temp` and `gas_humidity` of the air leaving it.

With chambers, `chambers` is a list of objects with `name`, `length` (m), `velocity`
(m/s), `air_temp`, `spray` (kg/h), `weir` (`"overflow"` or `"underflow"`) and
`weir_height` (m). Each snapshot then holds a `chambers` list with a full snapshot per
chamber plus `air` (kg/h), `transfer` (kg/h over its weir since the previous snapshot)
and its inputs. The top level repeats the last chamber, with the hold-up, product,
recycle and the worst balance errors of the whole row.

## Check the model

```sh
uv run pytest tests/granulator
uv run ruff check . && uv run ruff format --check .
```

The tests compare batch growth with the mass balance `d = d₀ (M/M₀)^(1/3)`, check the
growth rate against `2 Ṁ / (ρ A)`, the steady bed against the evaporation it must carry,
both outlets for a steady product equal to the feed, and the two mill sizes for settling
and for sustained oscillation.

With Node.js installed, [the standalone tests](../tests/granulator/test_standalone.py) also compare
the bundled worker with Python at every snapshot of all eight designs and check
custom inputs and invalid cases. The build check runs even without Node.js.
For an optional browser check, build the single page with `uv run python js/build.py --pages`
and run `python tests/granulator/browser_standalone.py` in an
environment with Playwright and Chromium installed. Pass a static page URL as
the first argument to test the hosted copy.

## References

- S. Heinrich, M. Peglow, M. Ihlow, M. Henneberg, L. Mörl, Analysis of the start-up process in
  continuous fluidized bed spray granulation by population balance modelling, Chem. Eng. Sci. 57
  (2002) 4369–4390.
  doi:[10.1016/S0009-2509(02)00352-4](https://doi.org/10.1016/S0009-2509(02)00352-4). The model
  follows its structure; the equations were not checked against its text.
- S. Heinrich, L. Mörl, Fluidized bed spray granulation – A new model for the description of
  particle wetting and of temperature and concentration distribution, Chem. Eng. Process. 38
  (1999) 635–663.
  doi:[10.1016/S0255-2701(99)00065-3](https://doi.org/10.1016/S0255-2701(99)00065-3). The model
  follows its structure; the equations were not checked against its text.
- G. Grünewald, A. Dinkova, M. Kind, Fluidized bed spray granulation – From process
  understanding to modeling of nucleation and dust integration, Proceedings of the European
  Congress of Chemical Engineering (ECCE-6), Copenhagen, 16–20 September 2007,
  [full text](https://skoge.folk.ntnu.no/prost/proceedings/ecce6_sep07/upload/2824.pdf).
- F. Löffler, Staubabscheiden, Thieme, Stuttgart (1988). ISBN 3-13-712201-5. The book was not
  consulted; the [theory guide](granulator-theory.md#12-references) states which constants of
  the collection efficiency are confirmed.
- D. R. M. Jones, J. F. Davidson, The flow of particles from a fluidised bed through an orifice,
  Rheol. Acta 4 (1965) 180–192. doi:[10.1007/BF01969254](https://doi.org/10.1007/BF01969254).
  Only the abstract was consulted.
- R. Radichkov, T. Müller, A. Kienle, S. Heinrich, M. Peglow, L. Mörl, A numerical bifurcation
  analysis of continuous fluidized bed spray granulation with external product classification,
  Chem. Eng. Process. 45 (2006) 826–837.
  doi:[10.1016/j.cep.2006.02.003](https://doi.org/10.1016/j.cep.2006.02.003).
- V. Gnielinski, Wärme- und Stoffübertragung in Festbetten, Chem.-Ing.-Tech. 52 (1980) 228–236.
  doi:[10.1002/cite.330520306](https://doi.org/10.1002/cite.330520306).
- B. Koren, A robust upwind discretization method for advection, diffusion and source terms, in:
  C. B. Vreugdenhil, B. Koren (Eds.), Numerical Methods for Advection–Diffusion Problems, Notes
  on Numerical Fluid Mechanics 45, Vieweg, Braunschweig (1993) 117–138,
  [full text](https://ir.cwi.nl/pub/2269).
- C. Y. Wen, Y. H. Yu, A generalized method for predicting the minimum fluidization velocity,
  AIChE J. 12 (1966) 610–612.
  doi:[10.1002/aic.690120343](https://doi.org/10.1002/aic.690120343).
- A. Haider, O. Levenspiel, Drag coefficient and terminal velocity of spherical and nonspherical
  particles, Powder Technol. 58 (1989) 63–70.
  doi:[10.1016/0032-5910(89)80008-7](https://doi.org/10.1016/0032-5910(89)80008-7).
