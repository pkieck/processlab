# Belt dryer

A steady-state model of a through-circulation belt dryer for particulate solids with a
particle size distribution, with a local dashboard. It is a sister project of the spray
dryer and the [granulator](granulator.md) and shares their case format, server
and page layout.

A bed of wet particles rides a perforated belt through one or more zones. In each zone hot
air crosses the bed upward or downward. The bed is split into layers over its height and
into size classes within each layer. **Every size class in every layer has its own
water loading and temperature**, so the model shows fines over-drying while coarse particles
leave wet, and the wet side of the bed that the air reaches last.

The correlations below were selected for demonstration and have not been checked against the
text of the cited sources. Treat the constants as a first version.

## Run

Open [processlab.html](../standalone/processlab.html) in a modern browser and pick the
**Belt dryer** tab for the
[standalone JavaScript version](#standalone-page). It works offline.

To use the Python solver with the same dashboard, run

```sh
uv sync
uv run processlab
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/) and pick the **Belt dryer** tab, or open the
app alone at [127.0.0.1:8765/beltdryer/](http://127.0.0.1:8765/beltdryer/). Use `--port` to
change the port. The server
binds to loopback. Stop it with Ctrl+C. The solver uses NumPy and SciPy. D3 is bundled.
The first sync needs a C++ compiler for the spray dryer's kernels.

Click **Theory** in the header for a primer on evaporation, the drying front, the drying
curve, particle size, air flow, recirculation, heat and sensitivities, with the assumptions
behind the results. It quotes results for the default case and four other designs. Update
the text in [index.html](../processlab/web/beltdryer/index.html) if the model or a design changes.
The [theory guide](beltdryer-theory.md) has the full equations.

1. The page opens on the [flowchart](#particle-and-exhaust-flowchart). Pick a **Design** or
   edit the inputs. An edit brings up the bed, except for prices. **Feed** holds throughput,
   belt and fresh air. The note below it gives the resulting bed height and residence time.
   **Solids** holds the size distribution with a chart of its classes, the bed and the drying
   kinetics. **Zones** lists the zones in belt order, **Solver** the resolution and **Costs**
   the prices.
2. For [sensitivities](#steady-state-sensitivities), set **Solver → Solve for** to **Steady
   state + sensitivities**. Click **Run simulation**. The results appear once all zones
   agree. The Python solver takes longer for designs that lead exhaust back to earlier zones.
3. The centre panel shows a field over belt length and bed height: water loading or
   temperature of the solids, air temperature, humidity or pressure, or the water loading of
   one size class. Arrows by the zone names give the air direction, `↻` the share of its own
   exhaust a zone takes back, and arcs the exhaust led from one zone to the inlet of another.
4. Move the slider to a position along the belt. **Profiles** shows the water loading of
   each size class and the selected field over the bed height at that position.
5. **Results** gives the product water loading, the mass share above the target, evaporation,
   heat per kilogram of water, three quantities of your choice along the belt and the
   balance checks. The **Energy & cost** tab under the
   bed holds the [heat, power and cost figures](#energy-and-cost).

The browser keeps the inputs and the last completed run. After an edit the status reads
**Inputs changed** until the next run. **Undo** takes back a change of design.

Water per dry solids in kg/kg is called a **water loading** here. The case and result files
use the key `moisture`.

| Design | What it shows |
| --- | --- |
| Three zones | Air up, down and up through a 116 mm bed, half the exhaust recirculated |
| Wide size distribution, slow coarse particles | Diffusion in the particle holds back the coarse classes: 38 % of the mass leaves above target |
| Two belts with a transfer | Mixing the bed between belts evens out the layers |
| Three zones without recirculation | Drier product for about 20 % more heat per kg of water |
| Counter-current air cascade | Air passes zone 3, 2 and 1 in turn: product at 0.010 instead of 0.012 kg/kg for 1 % less heat per kg of water |
| Cooling zone with heat recovery | Warm cooler exhaust as make-up air saves 3 % of the heat |
| Shrinking product | The bed settles from 116 to 47 mm and the last zone's pressure drop falls by a third |

The same cases are in [examples/beltdryer/](../examples/beltdryer).

## Particle and exhaust flowchart

The page opens on the flowchart. After an edit, choose **Flowchart** in the centre panel
to see the new connections. Follow the teal arrows from wet feed to product. **Mix bed**
marks a transfer that mixes the layers. Blue arrows bring in fresh air, orange
loops return a zone’s own exhaust, purple lines carry exhaust to other zones and
grey arrows vent the remainder. Dots mark pipe connections.

Select any zone in the diagram or under **Zone flows** to see its air sources
and exhaust destinations. The percentages on the diagram refer to the receiving
zone’s inlet. After a run, the two columns show the split of incoming and outgoing
dry air separately, with rates in kg/h. For example, in the heat recovery design,
the cooler supplies 30% of each of the first two inlets. This uses about 40% and
43% of the cooler exhaust, respectively.

The solved diagram also shows wet particle flow in kg/h between zones and the
water loading leaving each zone in kg per kg dry solids. Switching views keeps
the current run and the selected bed position.

## Standalone page

The **Belt dryer** tab of [processlab.html](../standalone/processlab.html) contains the
dashboard, D3, all seven designs and the JavaScript solver. **Run simulation** starts a Web
Worker. Once the zones converge, it sends the stations and summary to the dashboard.
**Stop** terminates the worker. Both versions use the same case and results JSON
formats.

### Hosting on one site

`uv run python js/build.py --pages` writes one page per app into `standalone/`.
Put `beltdryer.html`, `granulator.html` and `spraydryer.html` together in any static
directory. Relative links such as `./beltdryer.html` work under a subdirectory.
No API routes or additional assets are needed. If the site sets a content security
policy, allow embedded scripts and styles and `blob:` workers for these pages.

A link like `./beltdryer.html?design=recovery` opens the cooling and heat recovery
case on the first visit. Each design link keeps a separate draft in browser storage.
Add `&view=section` to open on the bed instead of the flowchart.
The keys are `default`, `coarse`, `turned`, `fresh`, `cascade`, `recovery` and
`shrinking`. The unqualified page and the two sister projects keep their own drafts.

### Rebuilding

After editing the dashboard, defaults, designs or JavaScript solver, run

```sh
uv run python js/build.py
```

The [build](../js/build.py) embeds the Python defaults and input limits and
substitutes a [worker adapter](../js/beltdryer/backend.js) for the HTTP backend. The
bundler is shared by all three apps. The [gas properties](../js/common/gas.mjs) are shared
with the granulator.

Keep the JavaScript equations in [model.mjs](../js/beltdryer/model.mjs), the air network
in [network.mjs](../js/beltdryer/network.mjs) and the [station and summary outputs](../js/beltdryer/belt.mjs)
in sync with [model.py](../processlab/beltdryer/model.py). The [BDF integrator](../js/beltdryer/bdf.mjs)
is adapted from SciPy with the same local error tolerances. The two solvers can
take different adaptive steps. Differences are most visible inside a layer where
a size class dries rapidly. The Python correlations and model limits apply to both.

## Steady-state sensitivities

Set **Solver → Solve for** to **Steady state + sensitivities** in either dashboard and
run. **Sensitivity** ranks the inputs by their effect on one result, or maps all results
against all inputs. Everything is shown for a 1 % rise of an input, in one of two units:

| Unit | Shown value |
| --- | --- |
| **%/%** | Relative change of the result per relative change of the input, `(∂y/∂p) · p/y` |
| **unit/%** | Change of the result in its own unit, `(∂y/∂p) · p/100` |

Temperatures count in °C, so 1 % of 140 °C is 1.4 °C. Inputs at zero have no such
sensitivity and are left out. **Results JSON** holds the raw slopes per unit of the input
in `summary.sensitivities.gradients` and the input values in `inputs`, the same format as
in the spray dryer.

For example, in the default three-zone case at 90 stations, the Zone 1 air temperature has
a sensitivity of −2.0 %/% on the product water loading, a slope of −0.000173 kg/kg per °C.
Rerunning at 141 °C instead of 140 °C gives −0.000168 kg/kg. These are local estimates.
Rerun a proposed setting to check its effect and feasibility.

**Heat influence map** shows where extra heat acts: the change for heat worth 1 % of the
heater duty, delivered to the solids in one layer over the interval ending at each station.
It uses the unit chosen for the sensitivities. Blue lowers the selected result and red
raises it. The maps in `summary.sensitivities.heat` are per kW and have one row per
station, with layers ordered from the belt up. The inlet row is zero. Heater duty and cost
include changes in recovered exhaust heat. The external heat source itself is excluded.

### Using the solvers directly

In [Python](../processlab/beltdryer/adjoint.py), run with `uv run python` from the project directory.

```python
from processlab.beltdryer.adjoint import Adjoint
from processlab.beltdryer.case import Case

run = Adjoint(Case())
print(run.gradient("moisture")["Zone 1.air_temp"])
print(run.influence("moisture")[-1])
```

For [JavaScript](../js/beltdryer/adjoint.mjs), use **Export case** on the default design
and save the complete case in the project directory. Run this as a Node ES module.

```js
import {readFileSync} from "node:fs";
import {Adjoint} from "./js/beltdryer/adjoint.mjs";

const c = JSON.parse(readFileSync("beltdryer-case.json", "utf8"));
const run = new Adjoint(c);
console.log(run.gradient("moisture")["Zone 1.air_temp"]);
console.log(run.influence("moisture").at(-1));
```

Both versions cache the solution. Create a new instance for a changed case.
`run.sensitivities()` returns all gradients, input values, heat maps, the reverse
sweep count and the scaled residual. The Python server accepts the same case
at `POST /beltdryer/api/adjoint` as at `POST /beltdryer/api/run`.

- Outputs are `moisture`, `temperature`, `evaporation`, `heater`, `fan`, `product`,
  `specific_cost` and, for positive evaporation, `specific_energy`. Derivatives use the units
  of the summary and case JSON. The share above target changes in discrete jumps.
- Inputs include feed, air, belt, material and kinetic properties, analytic size
  distribution parameters, zone settings, existing exhaust links and the prices. Grid sizes,
  switches and sieve rows stay fixed. Diffusivity is included when positive.
  Slopes near physical bounds or changes in drying regime need extra care.

### Numerical method and accuracy

The plain **Steady state** solver uses BDF with adaptive steps. The adjoint uses implicit Euler with four
substeps per station interval, conserving water and enthalpy in the solids. Both
use the same exchange, pressure drop and air network model. The adjoint reverses
the discrete balances through the bed and belt transfers, iterating the pressure
and recirculation feedback until the scaled residual is below 1e-8. Central
differences evaluate local partial derivatives. All inputs share one forward solve.

Increase the station count to check grid accuracy. At 180 stations the example
slope is −0.000170 kg/kg per °C. Length derivatives hold the number of stations in
each zone fixed, even if a new run would round the allocation differently. If the
cell derivative matrices exceed 384 MiB, reduce stations, layers or size classes.

## Energy and cost

**Costs** holds prices, efficiencies and recovery assumptions. The defaults are assumed
values. The keys and definitions follow the spray dryer, in
[economics.py](../processlab/beltdryer/economics.py):

- **Heat into air and feed** is the heater duty of all zones plus the heat that brought the
  feed from the fresh air temperature to its own. Purchased heater energy is this heat over
  `heater_efficiency`. A zone that would need cooling is not credited.
- **Fan power** is the ideal power for bed and belt in every zone plus `fan_pressure` for
  ducts and filters on the fresh air, over `fan_efficiency`.
- **Recoverable heat** is the share `recovery_efficiency` of what the mixed vented air gives
  off down to `condenser_temperature`, with the heat of condensing water. The outlet cannot
  be colder than the fresh air. Its value is shown but not deducted from the cost.
- **Unrecoverable heat** is the rest of the exhaust and the heat in the product. Heat in and
  out agree to the convergence of the air network, about 1e-6, and to 1e-9 on the fixed grid.
- **Process cost** is heater energy, electricity and `other_cost` per hour.

The default case costs €0.079 per kg of product with these prices, nearly all of it heat.
Casing losses are not included.

## Model

### Bed and size classes

[case.py](../processlab/beltdryer/case.py) derives the bed height from the dry feed rate, the bulk
density `ρp (1 − ψ)`, the belt width and the belt speed. The classes stay evenly mixed
over its height.

With `shrinkage = s` a particle loses the share `s` of its volume on drying from the feed
loading to zero, linearly in its water loading: `V/V₀ = 1 − s (1 − X/X₀)`. Its diameter
follows `(V/V₀)^(1/3)` and its surface the square of that. Each layer settles with the
volume of its particles at constant voidage. The field plot keeps the feed height.

The mass distribution is log-normal (`median`, geometric standard deviation `spread`),
RRSB (`median` as the characteristic size d′ with 63.2 % finer, exponent `uniformity`) or
a sieve table of `[diameter µm, mass share]` rows. Analytic distributions are cut at 0.5 %
and 99.5 % passing and split into `classes` of equal width in `ln d`. Each class is
represented by its geometric mean diameter.

### Exchange in a layer

[model.py](../processlab/beltdryer/model.py) lets the air cross one layer at a time. For class `i`
with surface `Aᵢ = 6 mᵢ/(ρp dᵢ)`:

```
evaporation ṁᵢ = Kᵢ fᵢ (Ysat(Tᵢ) − Ȳ),     Kᵢ = Shᵢ (μ/Sc) Aᵢ/dᵢ · ln(1 + B)/B / (1 + Y)
heat        qᵢ = Hᵢ (T̄ − Tᵢ),              Hᵢ = Nuᵢ λ Aᵢ/dᵢ
```

- `Sh` and `Nu` follow Gnielinski (1980) for packed beds, each class with its own
  diameter: `Re = u d/(ν ψ)`, `2 + √(Nu_lam² + Nu_turb²)` times `1 + 1.5 (1 − ψ)`.
  Pr = 0.7, Sc = 0.6.
- `ln(1 + B)/B` with `B = (Ysat − Y)/(1 + Y)` is the Stefan flow correction, evaluated
  with the humidity entering the layer. The vapour pressure is capped at 0.999 atm.
- `Ȳ` and `T̄` are the mean humidity and temperature of the air inside the layer. The air
  approaches the state at which it would be in balance with all classes exponentially,
  with `N = Σ Kᵢ fᵢ / G` transfer units. Using the mean makes the sum over the classes
  equal the change of the air exactly. The air temperature leaving the layer follows
  from the enthalpy balance, so water and energy are conserved to roundoff in each layer.
- `fᵢ` is the **normalized drying curve**: 1 above `critical_moisture`, and
  `ηⁿ` below it with `η = (X − Xeq)/(Xcr − Xeq)` and `n = exponent`. `Xeq` is the
  constant `equilibrium_moisture`, capped at 90 % of the critical loading.
  The curve is rounded off towards `η = 0`, which keeps its slope continuous for exponents
  above 0.5. The [theory guide](beltdryer-theory.md) gives the form.
  Solids below equilibrium do not take water back up.
- With `diffusivity > 0` the rate of a class is also capped by diffusion inside the
  particle, the linear driving force `60 D/d² (X − Xeq)` (Glueckauf). This is what makes
  drying time grow with the square of the diameter for coarse classes. Without it the
  size effect comes from the surface per mass and the transfer coefficient, which both
  fall with size. In the same air, drying time then grows roughly with `d^1.6`, about
  three times as long for twice the diameter.
- Cold wet solids condense vapour from humid air through the same expression.
- Particles of different classes exchange heat only through the air.

Each class then follows

```
dXᵢ/dt = −ṁᵢ/mᵢ,     mᵢ (cs + cl Xᵢ) dTᵢ/dt = qᵢ − ṁᵢ (L + (cv − cl) Tᵢ)
```

with time measured along the belt, `t = x / belt speed`.

### Zones

- **Marching.** Air only carries information downstream. The layers are therefore
  integrated one at a time in the order the air meets them, each with a stiff solver
  (BDF) over the residence time of the zone. Each layer sees the history of the gas
  leaving the previous one, sampled four times per reporting interval and interpolated
  monotonically. Upward air meets the layer on the belt first.
- **Air network.** A zone takes the share `recirculation` of its inlet air from its own
  mixed exhaust and the shares in `supply` from the exhaust of other zones, by name. The
  rest is fresh air. The heater restores `air_temp`. Whatever is not drawn from an
  exhaust is vented. A run fails if more is drawn from a zone than it gives off, or if a
  loop has no fresh air.
- **Solving the network.** Solids and exhaust led to a later zone carry information down
  the belt only. Exhaust led back to an earlier zone ties the zones in between into one
  block. Blocks are solved one after another. Within a block the loop is torn at the
  evaporation of each zone, which hardly depends on its inlet humidity: with the
  evaporation known, the inlet humidities of all zones follow from one linear system,
  exactly, for any wiring. Each sweep marches the zones of the block, updates the
  evaporation and its slope against the inlet humidity (by secant) and solves the system
  again, until the humidities move by less than 1e-5 kg/kg plus 1e-4 of their value.
  Zones whose inputs did not change are not marched again. The default takes 12 marches,
  the cascade 24.
- **Air distribution.** `velocity` is the mean superficial velocity of a zone at inlet
  conditions. All positions along the zone share the pressure difference between plenum
  and hood, so the local air flux `G` follows from

  ```
  Δp = Σ layers (a G + b G²) + ζ/2 · ρ u²
  ```

  with Ergun's coefficients `a`, `b` for each layer (local Sauter diameter, layer height
  and gas state) and the belt loss `ζ` (`belt_loss`, in velocity heads). `Δp` is set so
  that the mean flux matches `velocity`. Cold wet bed lets more air through than hot dry
  bed, a settled bed more than a fresh one. The flux is updated in the same sweeps as
  the humidities, to 0.5 % of the mean. A higher belt loss evens the air out.
- **Turning.** A zone with `turn` mixes the bed over its height on entry, class by class,
  as at a transfer between belts.
- **Energy.** The heater duty of a zone is its air flow times the enthalpy rise from the
  mix of fresh and recirculated air to the inlet state. `specific_energy` is the total
  duty per kilogram of water evaporated. Casing losses and leakage are not included.
- **Fan and lifting.** The fan power is the ideal `Δp V̇`. Upward air whose bed pressure
  drop exceeds the local bed weight raises a warning.
- **Hot supply air.** A zone whose mixed supply air is hotter than `air_temp` reports a negative
  heater duty and a warning. The model does not cool or bypass the air.

### Limits

- Steady state only. No start-up, feed changes or belt stops.
- Plug flow of solids along the belt and of air across the bed. No bypass at the belt
  edges, no cracks or channels, no segregation of the bed. Shrinkage does not change
  the voidage and does not crack the bed.
- One fan setpoint per zone. No fan curves, no duct or damper losses and no leakage
  between zones. Exhaust of a zone is fully mixed before it is split.
- One critical and one equilibrium loading for all sizes and air states. There is no
  sorption isotherm: in the designs it only shifted the final loading, by about 0.01 kg/kg,
  and heat per kilogram of water by less than 1.5 %. For a product dried close to
  equilibrium, set the loading measured at the state of the last zone. The default kinetic
  constants are illustrative, not measured.
- The air can exceed saturation by a few percent just above a cold bed, since heat and
  vapour transfer are not coupled by a fog model. A warning appears above 105 %.
- The zone exhaust humidity and enthalpy come from what the solids lost. This closes the
  water balance exactly and the heat balance as far as the air network has converged.
  Summing the gas leaving each station by the trapezoid rule gives the
  same water to within 3 % of the dryer's evaporation in the designs, mostly below 0.5 %
  (`balance` per zone). The gap grows with fewer stations.

The equations, their sources and the numerical method are set out in the
[theory guide](beltdryer-theory.md).

## Local API

`GET /beltdryer/api/default` returns the starting case, `limits`, `zone_limits`, `economics_limits` and the designs.
`POST /beltdryer/api/run` takes a case object. Omitted keys take their defaults. If supplied,
`zones` replaces the whole list. Air conditions belong on zones, and unknown keys are
rejected. It returns newline-delimited JSON: a header with `grid` and the validated
`case`, one frame per station along the belt, and a last record with `summary`. A record
with an `error` key reports a failed run.

```sh
curl -N -H 'Content-Type: application/json' --data @examples/beltdryer/coarse.json \
  http://127.0.0.1:8765/beltdryer/api/run > run.ndjson
```

Units: feed in kg/h, belt speed in m/min, particle sizes in µm, temperatures in °C,
moisture in kg water per kg dry solids, humidity in kg vapour per kg dry air, everything
else SI. Frame arrays by layer start at the belt. `fields` holds layer values of the bed
(`moisture`, `solid_temp`) and of the gas leaving each layer. `class_moisture` and
`class_temp` are indexed `[layer][class]`. `by_class` is the mean over the height.
`time` is the residence time in minutes. `velocity` is the local superficial air
velocity at inlet conditions, `bed_drop` and `belt_drop` the two parts of the zone
pressure difference in Pa, `bed_height` the settled bed height in m, and
`fields.pressure` the pressure above the outlet side at the middle of each layer.

A zone's `supply` maps the names of other zones to the share of this zone's inlet air
taken from their exhaust:

```json
{"zones": [
  {"name": "Wet end", "air_temp": 140, "supply": {"Dry end": 0.7}},
  {"name": "Dry end", "air_temp": 100}
]}
```

In the summary, zone `evaporation`, `air`, `fresh` and `vent` are in kg/h, `heater` and
`fan` in kW, `pressure_drop` in Pa, `velocity` and `bed_drop` give the lowest and highest
value along the zone, `specific_energy` is the heat per water evaporated in kJ/kg, and
`marches` counts zone solutions. `economics` holds the energy and cost figures in SI units.

## Check the model

```sh
uv run pytest tests/beltdryer
uv run ruff check . && uv run ruff format --check .
```

The tests check that a layer conserves water and energy to roundoff, that wet solids in
plenty of air settle near the wet-bulb temperature, that fines dry first and diffusion
holds back the coarse classes, that reversing the air mirrors the bed, that the
recirculation loop and a three-zone air cascade close, that impossible wiring is refused,
that every position of a zone sees the same pressure difference, that a shrinking bed
settles by the volume its particles lose, and that turning conserves water and heat.
[Cost tests](../tests/beltdryer/test_economics.py) check the figures by hand and close the heat balance.

[Adjoint tests](../tests/beltdryer/test_adjoint.py) compare directional derivatives with fresh
forward solves and check the heat map by adding a known power to the bed.

With Node.js installed, [the standalone tests](../tests/beltdryer/test_standalone.py) compare
the bundled worker with Python at every station for all seven designs, a sieve table,
an RRSB distribution and a single class. They also compare gradients and heat maps
on smaller grids and check invalid inputs and impossible air connections. The build check runs even without Node.js.

For an optional browser check, build the single page with `uv run python js/build.py --pages`
and run `python tests/beltdryer/browser_standalone.py` with
Playwright and Chromium installed. Pass the hosted page URL as the first argument
to check a static deployment.

## References

- V. Gnielinski, Wärme- und Stoffübertragung in Festbetten, Chem.-Ing.-Tech. 52 (1980) 228–236.
  doi:[10.1002/cite.330520306](https://doi.org/10.1002/cite.330520306).
- S. Ergun, Fluid flow through packed columns, Chem. Eng. Prog. 48 (1952) 89–94.
- D. A. van Meel, Adiabatic convection batch drying with recirculation of air, Chem. Eng. Sci. 9
  (1958) 36–44.
  doi:[10.1016/0009-2509(58)87005-0](https://doi.org/10.1016/0009-2509(58)87005-0). (Normalized
  drying curve.)
- E. Glueckauf, Theory of chromatography. Part 10. Formulae for diffusion into spheres and their
  application to chromatography, Trans. Faraday Soc. 51 (1955) 1540–1551.
  doi:[10.1039/TF9555101540](https://doi.org/10.1039/TF9555101540). (Linear driving force.)
