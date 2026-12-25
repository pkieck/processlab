# Theory guide: fluidized bed spray granulation

This guide derives the equations of the granulator model, states the assumptions behind each of
them and describes how they are solved. It is written for an engineer who wants to understand
the model or check it. The [user guide](granulator.md) covers running the model and the case
format.

Quantities are in SI units, except that temperatures are in °C. Where an absolute temperature is
needed it is written $\Theta$ and given in K. Enthalpies are zero for dry solids, dry air and
liquid water at 0 °C. The case format uses kg/h, h and µm for some inputs, and these are
converted before the equations of this guide apply. Defaults quoted in the text are those of
[case.py](../processlab/granulator/case.py).

## 1. The process and the scope of the model

### 1.1 Physical picture

In fluidized bed spray granulation a solution or suspension is sprayed onto particles that are
held in suspension by an upward stream of hot gas. The drops spread on the particle surface, the
solvent evaporates into the gas, and the dissolved or suspended solids remain as a thin solid
layer. A particle passes the spray many times and grows shell by shell. If the feed and the gas
are chosen so that the surface stays nearly dry, particles do not stick to one another and
layering is the only growth mechanism. The same process with a thin final layer is called
coating.

Two balances describe the process. The first is a balance of particle numbers over particle
size, the population balance. It determines how the sprayed solids are shared among the
particles, and with nuclei formation, classification and milling it determines the product size.
The second is a balance of water and enthalpy of the bed, which determines whether the sprayed
water can be evaporated and at which temperature. The model solves both for a single vessel,
operated batchwise or continuously, and for a row of fluidized chambers joined by weirs. The
solvent is water and the gas is humid air.

### 1.2 Separation of time scales

The structure of the model rests on three different time scales. The default case, a batch of 15
kg of 500 µm cores in a vessel of 0.4 m diameter with 900 kg/h of air and 20 kg/h of spray,
serves as an example.

- The liquid film on the particles is replaced within about one second. This is the ratio of the
  water held by the bed, about 5 g, to the evaporation rate of 14 kg/h.
- The bed temperature follows a change of the gas temperature within the time
  $M c_\mathrm{s}/(\dot M_\mathrm{a} c_\mathrm{g})$, the heat capacity of the bed over that of
  the gas stream. It is 88 s for the default case.
- The particle size changes over hours.

The solids mix over the bed height in seconds to minutes, which is fast compared with growth but
not with the drying of the film. The size distribution is therefore taken as uniform over the
bed height, while water and enthalpy are resolved over it.

### 1.3 State variables and what is resolved

The state of one bed consists of

- the number $N_i(t)$ of particles in each size class $i = 1 \dots I$, common to the whole bed,
  and
- the mass $W_k(t)$ of liquid water (kg) and the enthalpy $H_k(t)$ (J) of the wet solids in each
  of $K$ compartments of equal solids mass, stacked over the bed height and numbered from the
  distributor upward ($K = 8$ by default).

Every compartment holds the solids mass $M/K$ and the particle surface $A/K$, where $M$ is the
dry solids mass of the bed and $A$ its total particle surface.

| Resolved | Not resolved |
| --- | --- |
| Particle size distribution in time | Agglomeration, attrition and breakage in the bed |
| Water and heat of the bed over its height | Radial position, the spray zone as a separate region |
| Landing of the spray over the height | Drying of drops in flight, rebound of drops |
| Batch and continuous operation, two kinds of outlet | Elutriation of fines from the bed, drying in the freeboard |
| Dust that is removed, or filtered and returned | Dust integration as a result of the wetting |
| A row of chambers joined by weirs | Size segregation at weirs, gas exchange between chambers |
| Side outlet opening and its capacity | Bubbles, slugging and the solids flow pattern |

### 1.4 Status of the sources

The population balance and the drying model follow the structure of Heinrich et al. (2002) and
Heinrich and Mörl (1999). The spray deposition follows Grünewald et al. (2007). That paper gives
the form of the impingement efficiency but not its constants, which are attributed to Löffler
(1988). The [references](#12-references) state what has not been checked. The constants should be
treated as a first version until they have been compared with the originals.

## 2. Population balance

### 2.1 Number balance on a size interval

Let $n(d,t)$ be the number density of the particles in the bed, so that
$n\thinspace \mathrm{d}d$ is the number of particles with diameters between $d$ and
$d + \mathrm{d}d$. Its unit is 1/m. The control volume is the interval from $d_1$ to $d_2$ on
the size axis. The number of particles in it changes because particles grow into it at $d_1$ and
out of it at $d_2$, and because particles are added or removed at sizes within it. With the
growth rate $G = \mathrm{d}d/\mathrm{d}t$ of the diameter (m/s),

$$
\frac{\mathrm{d}}{\mathrm{d}t} \int_{d_1}^{d_2} n \thinspace \mathrm{d}d
= G n \Big\vert_{d_1} - G n \Big\vert_{d_2} +
\int_{d_1}^{d_2} \left( \dot n_\mathrm{in} - \dot n_\mathrm{out} \right) \mathrm{d}d
\tag{2.1}
$$

The terms $\dot n_\mathrm{in}$ and $\dot n_\mathrm{out}$ are the numbers added and removed per
unit of size and time, in 1/(m s). The interval is arbitrary, so the integrand must vanish:

$$
\frac{\partial n}{\partial t} + \frac{\partial (G n)}{\partial d}
= \dot n_\mathrm{in} - \dot n_\mathrm{out}
\tag{2.2}
$$

This is the population balance of a well-mixed vessel with growth (Hulburt and Katz 1964,
Ramkrishna 2000). Aggregation and breakage would add integral terms on the right-hand side. The
model has none. Particles enter as nuclei (section 2.4) or as recycled material from a mill, and
leave through the outlet (section 6), so that

$$
\frac{\partial n}{\partial t} + \frac{\partial (G n)}{\partial d}
= \dot n_\mathrm{nuc} + \dot n_\mathrm{rec} - \dot n_\mathrm{prod}
\tag{2.3}
$$

### 2.2 Growth rate

The growth rate follows from a mass balance on a single particle. Three assumptions are made:

1. particles are smooth spheres;
2. the core and the deposited layer have the same apparent density $\rho_\mathrm{p}$ (1500 kg/m³
   by default);
3. the deposited solids are spread evenly over the total particle surface of the bed, whatever
   the size of the particle.

The mass and the surface of a particle of diameter $d$ are

$$
m = \rho_\mathrm{p} \frac{\pi}{6} d^3, \qquad a = \pi d^2
\tag{2.4}
$$

Let $\dot M_\mathrm{dep}$ be the rate at which solids are deposited in the bed (kg/s). The third
assumption gives each particle the share $a/A$ of it, where

$$
A = \pi \int_0^\infty n d^2 \thinspace \mathrm{d}d
\tag{2.5}
$$

is the total particle surface in m². The mass balance of the particle is then

$$
\frac{\mathrm{d}m}{\mathrm{d}t} = \rho_\mathrm{p} \frac{\pi}{2} d^2 G
= \frac{\pi d^2}{A} \dot M_\mathrm{dep}
\tag{2.6}
$$

The factor $d^2$ cancels, and the growth rate becomes

$$
G = \frac{2 \dot M_\mathrm{dep}}{\rho_\mathrm{p} A}
\tag{2.7}
$$

A large particle receives more solids than a small one, but it also needs more to thicken by the
same amount. All particles therefore grow in diameter at the same rate, and $G$ depends on time
but not on size. This is the surface-proportional growth law used by Heinrich et al. (2002). In
equation (2.3) the growth term simplifies to $G \thinspace \partial n / \partial d$: without
sources the distribution moves along the size axis without changing its shape. The thickness of
the layer that every particle present from the start has gained is

$$
s_\mathrm{lay}(t) = \frac{1}{2} \int_0^t G \thinspace \mathrm{d}t'
\tag{2.8}
$$

The model solves equation (2.3) with a growth rate that is a discrete form of equation (2.7).
The discrete form, given in section 8.3, deposits the solids exactly on a grid of finite width.

### 2.3 Consistency of growth with the solids balance

Multiplying the growth part of equation (2.3) by the particle mass and integrating by parts over
all sizes shows that growth adds exactly the deposited solids:

$$
\frac{\mathrm{d}M}{\mathrm{d}t} \bigg\vert_\mathrm{growth}
= \int_0^\infty G n \frac{\mathrm{d}m}{\mathrm{d}d} \thinspace \mathrm{d}d
= \frac{\rho_\mathrm{p}}{2} G A = \dot M_\mathrm{dep}
\tag{2.9}
$$

The number of particles does not change by growth. For a batch of $N$ particles of one size
without nuclei, $M \propto N d^3$ at constant $N$, so the diameter follows from the bed mass
alone:

$$
d = d_0 \left( \frac{M}{M_0} \right)^{1/3}
\tag{2.10}
$$

The subscript 0 denotes the start of the batch. In the default case the bed grows from 15 kg to
27 kg in two hours, and equation (2.10) gives 608 µm for cores of 500 µm. Equation (2.10) is one
of the tests of the numerical solution (section 10).

### 2.4 Dust and nuclei

The spray of rate $\dot M_\mathrm{spr}$ (kg/s) contains the mass fraction $w_\mathrm{s}$ of
solids. The solids and the water supplied are

$$
\dot M_\mathrm{s} = w_\mathrm{s} \dot M_\mathrm{spr}, \qquad
\dot M_\mathrm{w} = (1 - w_\mathrm{s}) \dot M_\mathrm{spr}
\tag{2.11}
$$

Not all drops reach a particle. A share $x_\mathrm{o}$, the overspray, dries before it meets
one. It is an input (`overspray`, default 0). Of the remaining spray, a share
$\psi_\mathrm{pass}$ passes through the bed when the nozzle sprays upward (section 4.3). The
solids of all these drops become dust. Their share of the sprayed solids is

$$
\chi = x_\mathrm{o} + (1 - x_\mathrm{o}) \psi_\mathrm{pass}
\tag{2.12}
$$

The dust leaves the bed with the gas and is caught in a filter. Two further inputs set its fate.
The filter returns the share $x_\mathrm{r}$ (`dust_return`, default 1) to the bed, and the rest
leaves the process. Of the returned dust, the share $x_\mathrm{i}$ (`dust_integration`, default
0) sticks to particles and contributes to their layer, and the rest stays loose and forms new
nuclei. The dust rate $\chi \dot M_\mathrm{s}$ is thus divided into three streams:

$$
\dot M_\mathrm{lost} = (1 - x_\mathrm{r}) \chi \dot M_\mathrm{s}
\tag{2.13}
$$

$$
\dot M_\mathrm{int} = x_\mathrm{r} x_\mathrm{i} \chi \dot M_\mathrm{s}
\tag{2.14}
$$

$$
\dot M_\mathrm{nuc} = x_\mathrm{r} (1 - x_\mathrm{i}) \chi \dot M_\mathrm{s} +
\dot M_\mathrm{seed}
\tag{2.15}
$$

Here $\dot M_\mathrm{lost}$ leaves with the exhaust, $\dot M_\mathrm{int}$ is integrated into
the layers, and $\dot M_\mathrm{nuc}$ is the supply of nuclei. The last includes an external
feed $\dot M_\mathrm{seed}$ (`seed_feed`), which exists in continuous operation only. The case
$x_\mathrm{r} = 0$ represents an external filter or scrubber whose solids are discarded, and
$x_\mathrm{r} = 1$ an internal filter that returns all dust to the bed. The deposition rate in
equation (2.7) is the sum of the solids that land directly and the integrated dust:

$$
\dot M_\mathrm{dep} = \left( 1 - \chi + x_\mathrm{r} x_\mathrm{i} \chi \right) \dot M_\mathrm{s}
\tag{2.16}
$$

Constant shares of the dust for nuclei and for integration are the approach that Grünewald et
al. (2007) attribute to the model of Heinrich and co-workers. Grünewald et al. themselves
compute the integration from the deposition of dust on that part of the wetted surface which is
not yet occupied by dust. In their model it depends on the wetting. Here it does not.

### 2.5 Size distributions of added particles

Nuclei, the initial bed and milled material are added with prescribed mass distributions. Each
is a normal distribution of mass over diameter with a mean $\bar d$ and a standard deviation
$s_d$. The mass fraction that falls between two sizes $d_a$ and $d_b$ is

$$
w(d_a, d_b) = \frac{1}{C_\mathrm{N}} \left[ \Phi \left( \frac{d_b - \bar d}{s_d} \right) -
\Phi \left( \frac{d_a - \bar d}{s_d} \right) \right], \qquad
\Phi(x) = \frac{1}{\sqrt{2 \pi}} \int_{-\infty}^{x} e^{-\xi^2/2} \thinspace \mathrm{d}\xi
\tag{2.17}
$$

The constant $C_\mathrm{N}$ makes the fractions sum to one over the size grid, so the tails
outside the grid are cut off without a loss of mass. The number of particles follows from the
mass by division by $m$ of equation (2.4).

| Material | Mean (µm) | Standard deviation (µm) | Case fields |
| --- | --- | --- | --- |
| Initial bed | 500 | 40 | `seed_diameter`, `seed_spread` |
| Nuclei from dust and from the external feed | 150 | 25 | `nuclei_diameter`, `nuclei_spread` |
| Milled oversize | 450 | 60 | `mill_diameter`, `mill_spread` |

The initial bed has the mass `bed_mass` (15 kg by default). It is dry and has the uniform
temperature `bed_temp` (20 °C).

### 2.6 Solids balance of the bed

The sum of deposition, nuclei supply and product withdrawal is the balance of the dry solids:

$$
\frac{\mathrm{d}M}{\mathrm{d}t} = \dot M_\mathrm{dep} + \dot M_\mathrm{nuc} -
\dot M_\mathrm{prod}
= \left[ 1 - (1 - x_\mathrm{r}) \chi \right] \dot M_\mathrm{s} + \dot M_\mathrm{seed} -
\dot M_\mathrm{prod}
\tag{2.18}
$$

Recycling of milled or undersize material does not appear, because it returns to the bed the
mass that it took from it. Equation (2.18) holds for a single vessel. In a row of chambers the
streams over the weirs are added (section 7).

## 3. Gas and state of the fluidized bed

### 3.1 Gas properties

The fluidizing gas is a stream $\dot M_\mathrm{a}$ of dry air (kg/s) that carries $Y$ kg of
vapour per kg of dry air. It enters with the temperature $T_\mathrm{in}$ (90 °C) and the
humidity $Y_\mathrm{in}$ (0.008). Both constituents are ideal gases at the pressure $p$ =
1.01325 × 10⁵ Pa. The volume of gas per kg of dry air is
$(R_\mathrm{a} \Theta / p)(1 + Y/0.622)$, where $R_\mathrm{a}$ = 287.05 J/(kg K) is the gas
constant of dry air and 0.622 the ratio of the molar masses of water and air. The density of the
humid gas is therefore

$$
\rho_\mathrm{g} = \frac{p (1 + Y)}{R_\mathrm{a} \Theta (1 + Y/0.622)}, \qquad \Theta
= T + 273.15
\tag{3.1}
$$

The viscosity is that of dry air by the law of Sutherland (1893):

$$
\mu = 1.716 \times 10^{-5} \left( \frac{\Theta}{273} \right)^{3/2}
\frac{273 + 111}{\Theta + 111}
\qquad \text{in Pa s, with } \Theta \text{ in K}
\tag{3.2}
$$

The heat capacities of dry air, vapour and liquid water are constant: $c_\mathrm{a}$ = 1005,
$c_\mathrm{v}$ = 1860 and $c_\mathrm{l}$ = 4180 J/(kg K). The latent heat of evaporation at 0 °C
is $\Delta h_\mathrm{v}$ = 2.5 × 10⁶ J/kg. The saturation pressure of water follows an Antoine
equation, and the humidity of saturated air follows from it:

$$
p_\mathrm{sat}(T) = 133.322 \times 10^{8.07131 - 1730.63/(233.426 + T)}
\qquad \text{in Pa, with } T \text{ in °C}
\tag{3.3}
$$

$$
Y_\mathrm{sat}(T) = 0.622 \frac{p_\mathrm{sat}(T)}{p - p_\mathrm{sat}(T)}
\tag{3.4}
$$

In equation (3.4) the saturation pressure is limited to $0.999 p$, which keeps the humidity
finite at the boiling point. These functions are in [gas.py](../processlab/gas.py).

The transfer coefficients and the bed expansion use one gas state for the whole bed. Its density
and viscosity are evaluated at the mean bed temperature

$$
T_\mathrm{bed} = \frac{\sum_k H_k}{M c_\mathrm{s} + c_\mathrm{l} \sum_k W_k}
\tag{3.5}
$$

and at the inlet humidity. The heat capacity of the dry solids is $c_\mathrm{s}$ (1500 J/(kg K)
by default). The superficial velocity, the volume flow over the cross-section $A_\mathrm{bed}$
of the empty vessel, is

$$
u = \frac{\dot M_\mathrm{a} (1 + Y_\mathrm{in})}{\rho_\mathrm{g} A_\mathrm{bed}}
\tag{3.6}
$$

The bed temperature is used in place of the inlet temperature because the gas is cooled to the
temperature of the solids within a small part of the bed height (section 5.3).

### 3.2 Characteristic size and dimensionless groups

The size distribution enters the closures through the Sauter mean diameter, the diameter of a
sphere with the same ratio of volume to surface as the whole bed:

$$
d_{32} = \frac{\sum_i N_i d_i^3}{\sum_i N_i d_i^2}
\tag{3.7}
$$

It is the proper mean where a process depends on the surface per volume, as in transfer and in
spray interception. It is used as the characteristic length of all dimensionless groups of the
bed. The characteristic velocity is the superficial velocity $u$. The Reynolds number and the
Archimedes number are

$$
Re = \frac{\rho_\mathrm{g} u d_{32}}{\mu}, \qquad
Ar = \frac{g d_{32}^3 \rho_\mathrm{g} (\rho_\mathrm{p} - \rho_\mathrm{g})}{\mu^2}
\tag{3.8}
$$

with $g$ = 9.81 m/s². The Reynolds number compares inertial with viscous forces in the flow
around a particle. The Archimedes number compares the weight of the particle less its buoyancy
with viscous forces and contains no velocity.

### 3.3 Bed expansion and bed height

A fluidized bed expands when the gas velocity rises. The model treats the expansion as
homogeneous and takes the voidage $\varepsilon$, the gas volume per bed volume, from the
relation of Goroshko, Rozenbaum and Todes:

$$
\varepsilon = \left( \frac{18 Re + 0.36 Re^2}{Ar} \right)^{0.21}, \qquad
0.4 \le \varepsilon \le 0.95
\tag{3.9}
$$

The two terms of the numerator represent viscous and inertial drag. For $\varepsilon = 1$ the
relation gives $Re = Ar/18$ when the first term dominates, which is Stokes' law for a single
sphere, and $Re^2 = Ar/0.36$ when the second dominates, which corresponds to a constant drag
coefficient of 0.48. The unlimited relation thus reaches a voidage of one at the terminal
velocity of a single particle. At the other end, $\varepsilon = 0.4$ gives $Re = Ar/1410$ and
$Re = \sqrt{Ar}/5.32$ in the two limits, which is the velocity at which the bed begins to
expand. The model limits the result to the voidage of a packed bed, $\varepsilon_0 = 0.4$, from
below and to 0.95 from above. The upper limit keeps the bed height finite when the gas velocity
approaches the terminal velocity.

The volume of the particles is $M/\rho_\mathrm{p}$, and it fills the share $1 - \varepsilon$ of
the bed. The height of the expanded bed is therefore

$$
h = \frac{M}{\rho_\mathrm{p} (1 - \varepsilon) A_\mathrm{bed}}
\tag{3.10}
$$

A real gas-fluidized bed of coarse particles passes part of the gas as bubbles and expands less
evenly. The model does not represent this, so $h$ is a mean level without fluctuations. The
difference between the vessel height (`height`, default 1.5 m) and $h$ is reported as the
freeboard.

### 3.4 Limits of fluidization and pressure drop

Two velocities bound the operating range. They are reported and give rise to warnings, but they
do not enter the balances.

At minimum fluidization the pressure drop of the packed bed equals the weight of the bed per
area. The equation of Ergun (1952) for the pressure drop of spheres, written for this condition
with the voidage $\varepsilon_\mathrm{mf}$, gives a quadratic equation for the Reynolds number:

$$
\frac{1.75}{\varepsilon_\mathrm{mf}^3} Re_\mathrm{mf}^2 +
\frac{150 (1 - \varepsilon_\mathrm{mf})}{\varepsilon_\mathrm{mf}^3} Re_\mathrm{mf} = Ar
\tag{3.11}
$$

The voidage at minimum fluidization is rarely known well. Wen and Yu (1966) replaced the two
groups that contain it, together with the particle shape in the general form of the equation, by
constants. The solution of the quadratic equation is then

$$
Re_\mathrm{mf} = \sqrt{33.7^2 + 0.0408 Ar} - 33.7, \qquad
u_\mathrm{mf} = \frac{Re_\mathrm{mf} \mu}{\rho_\mathrm{g} d_{32}}
\tag{3.12}
$$

The model uses equation (3.12). Equation (3.11) is given for its origin only. Below
$u_\mathrm{mf}$ the bed is not fluidized and the assumptions of the model do not hold.

The terminal velocity of a single particle is the largest gas velocity at which it does not
leave with the gas. It follows from the equation of Haider and Levenspiel (1989) in its form for
spheres:

$$
Re_\mathrm{t} = d^\ast \left( \frac{18}{d^{\ast 2}} + \frac{0.591}{\sqrt{d^\ast}} \right)^{-1},
\qquad
d^\ast = Ar_i^{1/3}, \qquad u_{\mathrm{t},i} = \frac{Re_\mathrm{t} \mu}{\rho_\mathrm{g} d_i}
\tag{3.13}
$$

It is evaluated for every size class, with the Archimedes number $Ar_i$ and the Reynolds number
formed with the class diameter $d_i$. The model reports the mass share of the classes with
$u_{\mathrm{t},i} \lt u$ as the part of the bed that the gas could carry out. This part stays in
the bed, since elutriation is not modelled.

The pressure drop of the fluidized bed is the weight of the dry solids per area:

$$
\Delta p_\mathrm{bed} = \frac{M g}{A_\mathrm{bed}}
\tag{3.14}
$$

The validity ranges of the correlations in this section and the next are not stated here,
because the originals were not at hand. The table in section 5.6 gives the values at which they
are used.

## 4. Spray deposition

### 4.1 Interception of drops along the spray

Drops leave the nozzle on the vessel axis and move through the bed until a particle catches
them. The particles act as collectors, as drops do for dust in a wet scrubber. The control
volume is a slice of the spray jet of cross-section $S$ and thickness $\mathrm{d}s$, where $s$
is the distance along the jet. Let $c$ be the mass of drops per volume of gas and $v$ their
velocity along the jet. The particles are taken to be at rest compared with the drops. The drops
occupy the gas volume only, so with the voidage $\varepsilon_\mathrm{jet}$ of the jet their mass
flow is

$$
\dot M = c \varepsilon_\mathrm{jet} v S
\tag{4.1}
$$

The slice contains $6 (1 - \varepsilon_\mathrm{jet})/(\pi d^3)$ particles per volume, each with
the projected area $\pi d^2/4$. Their projected area per volume of the jet is

$$
a_\mathrm{pr} = \frac{6 (1 - \varepsilon_\mathrm{jet})}{\pi d^3} \frac{\pi d^2}{4}
= \frac{3}{2} \frac{1 - \varepsilon_\mathrm{jet}}{d}
\tag{4.2}
$$

A share $\eta$ of the drops that move toward this area hits it. The balance of drops on the
slice is $\mathrm{d}\dot M = -\eta c v a_\mathrm{pr} S \thinspace \mathrm{d}s$. Eliminating $c$
with equation (4.1) and using the Sauter diameter for $d$ gives

$$
\frac{\mathrm{d}\dot M}{\mathrm{d}s} = - \lambda \dot M, \qquad
\lambda = \frac{3}{2} \frac{1 - \varepsilon_\mathrm{jet}}{\varepsilon_\mathrm{jet}}
\frac{\eta}{d_{32}}
\tag{4.3}
$$

The decay constant $\lambda$ (1/m) does not depend on the cross-section of the jet. It is
constant along the path, since the model does not follow the deceleration of the drops, the
widening of the jet or a change of its voidage. The drop flow falls exponentially, and 95 % of
the drops are caught within

$$
s_{95} = \frac{3}{\lambda}
\tag{4.4}
$$

because $e^{-3} = 0.05$. This length is reported as the reach of the spray.

Grünewald et al. (2007) write the same exponential law for the capture of dust by drops (their
equation 4) and a rate equation for the capture of drops by moving particles in the jet (their
equation 11), in which velocities and concentrations vary along the jet. Equation (4.3) is a
reduction of that model to constant conditions.

The voidage $\varepsilon_\mathrm{jet}$ is well above that of the bed, because the atomizing air
displaces the particles from the jet. It is an input (`jet_voidage`, default 0.97) and has a
strong effect: at constant $\eta$ the reach is proportional to
$\varepsilon_\mathrm{jet}/(1 - \varepsilon_\mathrm{jet})$.

### 4.2 Impingement efficiency

A drop that moves toward a particle hits it only if its inertia carries it across the
streamlines of the gas, which bend around the particle. The Stokes number compares the distance
in which a drop loses its velocity in the gas with the size of the obstacle. A small drop of
diameter $d_\mathrm{drop}$ and density $\rho_\mathrm{w}$ follows changes of the gas velocity
with the relaxation time $\rho_\mathrm{w} d_\mathrm{drop}^2/(18 \mu)$. Multiplied by the
velocity $u_\mathrm{rel}$ of the drop relative to the gas and divided by the particle diameter,
this gives

$$
St = \frac{\rho_\mathrm{w} u_\mathrm{rel} d_\mathrm{drop}^2}{18 \mu d_{32}}
\tag{4.5}
$$

The characteristic length is the particle diameter, not the radius that some authors use. The
density is that of water, 1000 kg/m³, also for a suspension. The gas in the bed rises with the
interstitial velocity $u/\varepsilon$, and the drops keep their velocity $u_\mathrm{drop}$ at
the nozzle. A spray from the top moves against the gas and a spray from below with it, so

$$
u_\mathrm{rel} = u_\mathrm{drop} + \frac{u}{\varepsilon} \quad \text{(top)}, \qquad
u_\mathrm{rel} = \left\lvert u_\mathrm{drop} - \frac{u}{\varepsilon}
\right\rvert \quad \text{(bottom)}
\tag{4.6}
$$

The impingement efficiency has the form given by Löffler (1988) for wet scrubbers and used by
Grünewald et al. (2007, their equation 9):

$$
\eta = \left( \frac{St}{St + a_\eta} \right)^{b_\eta}
\tag{4.7}
$$

It vanishes for small Stokes numbers, where drops follow the gas, and tends to one for large
ones. The constants depend on the flow around the particle, described by the Reynolds number
$Re_\mathrm{p} = \rho_\mathrm{g} u_\mathrm{rel} d_{32}/\mu$ with the relative velocity of
equation (4.6):

| Range of $Re_\mathrm{p}$ | $a_\eta$ | $b_\eta$ |
| --- | --- | --- |
| below 1 | 0.65 | 3.7 |
| 1 to below 30 | 1.24 | 1.95 |
| 30 to below 50 | 1.03 | 2.07 |
| 50 to below 90 | 0.506 | 1.84 |
| 90 and above | 0.25 | 2.0 |

The five pairs and the range limits appear in Table 4.1 of the dissertation of Z. Li
(Karlsruhe Institute of Technology, 2013), which attributes them to Löffler (1988). For
$Re_\mathrm{p} \ge 50$ the assignment of the two numbers to $a_\eta$ and $b_\eta$ is
confirmed there. For $Re_\mathrm{p} < 50$ Li's table, read literally, has them the other way
round, while the pair for $Re_\mathrm{p} < 1$ as used here agrees with values quoted from
Schuch and Löffler (1978). Löffler's book was not consulted, so the assignment below
$Re_\mathrm{p} = 50$ stays open. At $St = 1$ the two readings give $\eta$ = 0.16 against 0.37
below $Re_\mathrm{p} = 1$.

A table applied range by range would make $\eta$ jump at the limits of the ranges: at
$St = 1$ from 0.23 to 0.47 at $Re_\mathrm{p} = 50$. The model therefore assigns the constants
of a range to its geometric middle, $Re_\mathrm{p} = \sqrt{30}$, $\sqrt{1500}$ and
$\sqrt{4500}$ for the three closed ranges, and to the limits 1 and 90 of the two open ranges.
Between these points $a_\eta$ and $b_\eta$ are interpolated linearly in
$\ln Re_\mathrm{p}$, and below 1 and above 90 they are constant. The efficiency is then
continuous in $Re_\mathrm{p}$. With the default drops $\eta$ is above 0.99, and the constants
hardly matter.

Every drop that hits a particle sticks. Grünewald et al. multiply $\eta$ by an adhesion
probability that depends on the impact velocity, after Mundo et al. (1995). The model does not
include it.

### 4.3 Shares of the spray over the bed height

The shares of the spray that land in the compartments follow by integrating equation (4.3) over
each of them. Let $z$ be the height above the distributor and $z_k = k h/K$ the upper edge of
compartment $k$, with $z_0 = 0$. Drops fly without loss through the freeboard, so the
interception starts at the height

$$
z_\mathrm{s} = \min (z_\mathrm{n}, h)
\tag{4.8}
$$

where $z_\mathrm{n}$ is the height of the nozzle (`nozzle_height`, default 0.8 m).

A nozzle at the top sprays downward. The share of the drops still in flight at the height $z$ is
$\exp [ -\lambda \max (z_\mathrm{s} - z, 0) ]$, and the share caught in compartment $k$ is the
difference between its two edges:

$$
\psi_k = e^{-\lambda \max (z_\mathrm{s} - z_k, 0)} - e^{-\lambda
\max (z_\mathrm{s} - z_{k-1}, 0)}
\tag{4.9}
$$

If the nozzle lies below the bed surface, the compartments above it receive nothing. Drops that
reach the distributor, a share $e^{-\lambda z_\mathrm{s}}$, are assigned to the lowest
compartment, so all drops land and $\psi_\mathrm{pass} = 0$.

A nozzle at the bottom sprays upward from $z_\mathrm{s}$. The share caught in compartment $k$
and the share that leaves through the bed surface are

$$
\psi_k = e^{-\lambda \max (z_{k-1} - z_\mathrm{s}, 0)} - e^{-\lambda
\max (z_k - z_\mathrm{s}, 0)}, \qquad
\psi_\mathrm{pass} = e^{-\lambda (h - z_\mathrm{s})}
\tag{4.10}
$$

In both cases $\sum_k \psi_k + \psi_\mathrm{pass} = 1$. The overspray is taken off before the
drops reach the bed, and compartment $k$ receives the solids
$(1 - x_\mathrm{o}) \psi_k \dot M_\mathrm{s}$ and the water
$(1 - x_\mathrm{o}) \psi_k \dot M_\mathrm{w}$. The drops that do not land dry in the gas above
the bed. Their solids become the dust of equation (2.12), and their water
$\chi \dot M_\mathrm{w}$ joins the exhaust (section 5.5).

### 4.4 Orders of magnitude

At the start of the default case, drops of 40 µm meet particles of 497 µm Sauter diameter at 22
m/s relative to the gas. The Stokes number is 220, nearly every drop on its way to a particle
hits it, and the reach is 3.2 cm in a bed 37 cm high. A spray from the top therefore wets only
the uppermost compartment, and a spray from the distributor the lowest one or two. The reach
grows with the voidage of the jet (9.9 cm for 0.99) and with the particle size, and it grows
when the drops are so fine that they follow the gas (4.7 cm for drops of 3 µm). A shallow bed
sprayed from below loses part of the spray as dust: at the start of the design "Batch coating,
bottom spray", with 4 kg in the bed, 1 % of the drops pass.

## 5. Drying of the bed

### 5.1 Heat and mass transfer coefficients

Heat and mass are transferred between the gas and the particle surface with the coefficients
$\alpha$ in W/(m² K) and $\beta$ in m/s. They are made dimensionless with the Sauter diameter:

$$
Nu = \frac{\alpha d_{32}}{k_\mathrm{g}}, \qquad Sh = \frac{\beta d_{32}}{D_\mathrm{v}}
\tag{5.1}
$$

Here $k_\mathrm{g}$ is the thermal conductivity of the gas and $D_\mathrm{v}$ the diffusivity of
vapour in air. Both follow from the viscosity through the Prandtl number and the Schmidt number,
which are taken as constant:

$$
Pr = \frac{c_\mathrm{a} \mu}{k_\mathrm{g}} = 0.7, \qquad
Sc = \frac{\mu}{\rho_\mathrm{g} D_\mathrm{v}} = 0.6
\tag{5.2}
$$

The Nusselt number is that of Gnielinski (1980) for particles in a bed. It starts from a single
sphere, superposes the laminar and the turbulent boundary layer on the limit of pure conduction,
$Nu = 2$, and accounts for the neighbouring particles by the interstitial velocity
$u/\varepsilon$ and by a factor that depends on the voidage:

$$
Nu = \left[ 1 + 1.5 (1 - \varepsilon) \right]
\left( 2 + \sqrt{Nu_\mathrm{lam}^2 + Nu_\mathrm{turb}^2} \right)
\tag{5.3}
$$

$$
Nu_\mathrm{lam} = 0.664 Re_\varepsilon^{1/2} Pr^{1/3}
\tag{5.4}
$$

$$
Nu_\mathrm{turb} = \frac{0.037 Re_\varepsilon^{0.8} Pr}
{1 + 2.443 Re_\varepsilon^{-0.1} \left( Pr^{2/3} - 1 \right)}, \qquad
Re_\varepsilon = \frac{Re}{\varepsilon}
\tag{5.5}
$$

The Sherwood number follows from the same equations with $Sc$ in place of $Pr$, by the analogy
of heat and mass transfer. The correlation was developed for packed beds. It is applied to the
fluidized bed with the voidage of equation (3.9).

### 5.2 Degree of wetting

The liquid does not cover the whole particle surface. Following Heinrich and Mörl (1999), it is
described as a film of constant thickness $\delta$ (`film_thickness`, default 50 µm) that covers
a part of the surface. The water in compartment $k$ then covers the area
$W_k/(\rho_\mathrm{w} \delta)$, and the degree of wetting, the covered share of the surface
$A/K$, is

$$
\varphi_k = \min \left( 1, \frac{K W_k}{\rho_\mathrm{w} \delta A} \right)
\tag{5.6}
$$

Water evaporates from the wetted share only, while the whole surface exchanges heat with the
gas. The solids hold no bound water, so the vapour pressure over the film is that of free water
at the temperature of the solids. The model therefore covers the first drying period only.

### 5.3 Gas passing a compartment

The control volume for the gas is a thin slice of compartment $k$ that contains the particle
surface $\mathrm{d}a$. The following assumptions apply:

1. the gas rises in plug flow and exchanges heat and vapour with the solids only;
2. the solids of the compartment have one temperature $T_k$, and the film has the same
   temperature;
3. the gas is in a steady state, because it stays in the bed for less than a second and holds
   little heat;
4. evaporation does not alter the transfer coefficients, and the driving force for mass transfer
   is written as a difference of humidities.

The density of the dry air in the gas is $\rho_\mathrm{g}/(1 + Y_\mathrm{in})$. The balance of
vapour on the slice is

$$
\dot M_\mathrm{a} \thinspace \mathrm{d}Y
= \frac{\beta \rho_\mathrm{g}}{1 + Y_\mathrm{in}} \varphi_k
\left[ Y_\mathrm{sat}(T_k) - Y \right] \mathrm{d}a
\tag{5.7}
$$

Integration over the surface $A/K$ from the entering humidity $Y_{k-1}$, with
$Y_0 = Y_\mathrm{in}$, shows that the gas approaches saturation exponentially. The evaporation
rate $\dot M_{\mathrm{v},k}$ (kg/s) of the compartment is

$$
\dot M_{\mathrm{v},k} = \dot M_\mathrm{a} \left[ Y_\mathrm{sat}(T_k) - Y_{k-1} \right]
\left( 1 - e^{-NTU_\beta \varphi_k} \right), \qquad
NTU_\beta = \frac{\beta \rho_\mathrm{g} A/K}{\dot M_\mathrm{a} (1 + Y_\mathrm{in})}
\tag{5.8}
$$

The number of transfer units $NTU_\beta$ compares the capacity of the surface for mass transfer
with the flow of air. If the entering gas is more humid than saturated gas at $T_k$, the driving
force is negative and vapour condenses. Condensation takes place on the whole surface, and
$\varphi_k$ is replaced by 1 in the exponent of equation (5.8).

The heat balance of the slice has the same form with the whole surface and the heat capacity
$c_{\mathrm{g},k} = c_\mathrm{a} + c_\mathrm{v} Y_{k-1}$ of the entering gas per kg of dry air:

$$
\dot M_\mathrm{a} c_{\mathrm{g},k} \thinspace \mathrm{d}T_\mathrm{g} = - \alpha (T_\mathrm{g} -
T_k) \thinspace \mathrm{d}a
\tag{5.9}
$$

The heat transferred to the solids of the compartment (W) follows by integration from the
entering gas temperature $T_{\mathrm{g},k-1}$, with $T_{\mathrm{g},0} = T_\mathrm{in}$:

$$
\dot Q_k = \dot M_\mathrm{a} c_{\mathrm{g},k} \left( T_{\mathrm{g},k-1} - T_k \right)
\left( 1 - e^{-NTU_\alpha} \right), \qquad
NTU_\alpha = \frac{\alpha A/K}{\dot M_\mathrm{a} c_{\mathrm{g},k}}
\tag{5.10}
$$

The state of the gas that leaves the compartment and enters the next one follows from the
balances of vapour and enthalpy. The vapour enters the gas with the temperature $T_k$ of the
solids:

$$
Y_k = Y_{k-1} + \frac{\dot M_{\mathrm{v},k}}{\dot M_\mathrm{a}}
\tag{5.11}
$$

$$
\left( c_\mathrm{a} + c_\mathrm{v} Y_k \right) T_{\mathrm{g},k}
= \left( c_\mathrm{a} + c_\mathrm{v} Y_{k-1} \right) T_{\mathrm{g},k-1} -
\frac{\dot Q_k}{\dot M_\mathrm{a}} +
\frac{\dot M_{\mathrm{v},k}}{\dot M_\mathrm{a}} c_\mathrm{v} T_k
\tag{5.12}
$$

The latent heat does not appear in equation (5.12), because it is part of the enthalpy of the
vapour on both sides.

The particle surface of a fluidized bed is very large. In the default case $NTU_\alpha$ is about
30 to 40 for a single compartment, so the gas reaches the temperature of the solids within the
lowest one. The exponent of mass transfer, in contrast, contains the degree of wetting. Only a
small $\varphi_k$ is needed to evaporate the spray, and the gas takes up vapour gradually on its
way through the bed. In normal operation $\varphi_k$ is below 1 %.

### 5.4 Water and enthalpy balances of the solids

The solids are exchanged between neighbouring compartments by the circulation in the bed. The
exchange is described as dispersion over the height. A quantity $\Gamma_k$ held by compartment
$k$, water or enthalpy, spreads according to

$$
\frac{\partial \Gamma}{\partial t} = D_z \frac{\partial^2 \Gamma}{\partial z^2}
\quad \longrightarrow \quad
\frac{\mathrm{d}\Gamma_k}{\mathrm{d}t} = \frac{D_z}{(h/K)^2}
\left( \Gamma_{k+1} - 2 \Gamma_k + \Gamma_{k-1} \right)
= \frac{K^2}{\tau} \left( \Gamma_{k+1} - 2 \Gamma_k + \Gamma_{k-1} \right)
\tag{5.13}
$$

with the compartment height $h/K$ and the mixing time $\tau = h^2/D_z$ (`mixing_time`, default 5
s). Nothing passes the distributor or the bed surface, so the exchange term of the lowest and of
the highest compartment contains only its one neighbour. The model takes $\tau$ as the input.
The time $\tau$ is that of dispersion over the whole bed height, and the slowest profile over
the height decays with the time constant $\tau/\pi^2$. With $K = 1$ the exchange vanishes and
the bed is well mixed.

The water in compartment $k$ is supplied by the spray that lands there, removed by evaporation
and exchanged by mixing:

$$
\frac{\mathrm{d}W_k}{\mathrm{d}t} = (1 - x_\mathrm{o}) \psi_k \dot M_\mathrm{w} -
\dot M_{\mathrm{v},k} +
\frac{K^2}{\tau} \left( W_{k+1} - 2 W_k + W_{k-1} \right)
\tag{5.14}
$$

The enthalpy balance of the wet solids contains the enthalpy brought in, the heat from the gas,
the enthalpy carried away by the vapour, the heat loss through the wall and the exchange:

$$
\frac{\mathrm{d}H_k}{\mathrm{d}t} = \dot H_{\mathrm{in},k} + \dot Q_k -
\dot M_{\mathrm{v},k} \left( \Delta h_\mathrm{v} + c_\mathrm{v} T_k \right) -
\frac{UA_\mathrm{w}}{K} \left( T_k - T_\mathrm{amb} \right) +
\frac{K^2}{\tau} \left( H_{k+1} - 2 H_k + H_{k-1} \right)
\tag{5.15}
$$

The term $\Delta h_\mathrm{v} + c_\mathrm{v} T_k$ is the enthalpy of vapour at $T_k$, referred
to liquid water at 0 °C. The conductance $UA_\mathrm{w}$ (`wall_loss`, default 0, in W/K) is
divided evenly among the compartments, and $T_\mathrm{amb}$ is the ambient temperature
(`ambient`, 20 °C). The enthalpy brought in is

$$
\dot H_{\mathrm{in},k} = \left\lbrace
\left[ (1 - x_\mathrm{o}) \psi_k + \frac{x_\mathrm{r} \chi}{K} \right] \dot M_\mathrm{s}
c_\mathrm{s} +
(1 - x_\mathrm{o}) \psi_k \dot M_\mathrm{w} c_\mathrm{l} \right\rbrace T_\mathrm{spr} +
\frac{\dot M_\mathrm{seed}}{K} c_\mathrm{s} T_\mathrm{amb}
\tag{5.16}
$$

The spray enters with the temperature $T_\mathrm{spr}$ (`spray_temp`, 20 °C). The dust that the
filter returns is distributed evenly over the height and is assigned the spray temperature, and
external nuclei enter evenly at the ambient temperature. The temperature of a compartment
follows from its enthalpy:

$$
T_k = \frac{H_k}{(M/K) c_\mathrm{s} + W_k c_\mathrm{l}}
\tag{5.17}
$$

The solids mass $M$ in equation (5.17) grows during a step of the drying calculation at the rate
$\dot M_\mathrm{dep} + \dot M_\mathrm{nuc}$.

The ratio of water to dry solids of the whole bed, $X = \sum_k W_k/M$ in kg/kg, is reported as
its water loading. The result carries the name `moisture`.

### 5.5 Exhaust gas

The gas leaves the uppermost compartment with $Y_K$ and $T_{\mathrm{g},K}$. The drops that do
not land evaporate in it. Their water $\chi \dot M_\mathrm{w}$ enters as liquid at
$T_\mathrm{spr}$ and takes its heat of evaporation from the gas. The balances of vapour and
enthalpy give the humidity and the temperature of the exhaust:

$$
Y_\mathrm{out} = Y_K + \frac{\chi \dot M_\mathrm{w}}{\dot M_\mathrm{a}}
\tag{5.18}
$$

$$
T_\mathrm{out} = \frac{\dot M_\mathrm{a} \left( c_\mathrm{a} + c_\mathrm{v} Y_K \right)
T_{\mathrm{g},K} +
\chi \dot M_\mathrm{w} \left( c_\mathrm{l} T_\mathrm{spr} - \Delta h_\mathrm{v} \right)}
{\dot M_\mathrm{a} \left( c_\mathrm{a} + c_\mathrm{v} Y_\mathrm{out} \right)}
\tag{5.19}
$$

The heat exchanged with the dust itself is neglected. The relative humidity of the exhaust is
the ratio of its vapour pressure to the saturation pressure at $T_\mathrm{out}$:

$$
RH_\mathrm{out} = \frac{p Y_\mathrm{out}}{(0.622 + Y_\mathrm{out})
\thinspace p_\mathrm{sat}(T_\mathrm{out})}
\tag{5.20}
$$

### 5.6 Drying capacity and flooding

The largest amount of water that the gas can take up without heat loss follows from saturation
of the exhaust. If the heat stored and carried by the solids is neglected, the enthalpy given up
by the gas on cooling to the temperature $T_\mathrm{max}$ evaporates the spray water:

$$
\left( c_\mathrm{a} + c_\mathrm{v} Y_\mathrm{in} \right) \left( T_\mathrm{in} - T_\mathrm{max}
\right)
= \left[ Y_\mathrm{sat}(T_\mathrm{max}) - Y_\mathrm{in} \right]
\left( \Delta h_\mathrm{v} + c_\mathrm{v} T_\mathrm{max} - c_\mathrm{l} T_\mathrm{spr} \right)
\tag{5.21}
$$

The model does not solve equation (5.21). It is a check on the result. For the default air it
gives 32.6 °C and an evaporation of 21.3 kg/h. The default spray brings 14 kg/h of water, which
the bed evaporates at about 52 °C. The design "Batch, too much spray" brings 31.5 kg/h. Its bed
settles near 32.4 °C with an evaporation of 21.0 kg/h, and the rest of the water stays on the
particles.

When water accumulates, $\varphi_k$ rises to one, first in the spray zone if mixing is slow and
then in the whole bed. The model reports this as a fully wetted surface. It does not describe
what follows in reality, which is agglomeration and the collapse of fluidization.

The following values at the start and at the end of the default batch show the range in which
the closures are used.

| Quantity | Start | After 2 h |
| --- | --- | --- |
| Bed mass $M$ (kg) | 15 | 27 |
| Sauter diameter $d_{32}$ (µm) | 497 | 603 |
| Particle surface $A$ (m²) | 121 | 179 |
| Mean bed temperature $T_\mathrm{bed}$ (°C) | 20 | 51.7 |
| Superficial velocity $u$ (m/s) | 1.67 | 1.85 |
| Minimum fluidization velocity $u_\mathrm{mf}$ (m/s) | 0.115 | 0.153 |
| Reynolds number $Re$ | 55 | 62 |
| Archimedes number $Ar$ | 6560 | 9050 |
| Voidage $\varepsilon$ | 0.785 | 0.762 |
| Bed height $h$ (m) | 0.370 | 0.601 |
| Heat transfer coefficient $\alpha$ (W/(m² K)) | 490 | 473 |
| Mass transfer coefficient $\beta$ (m/s) | 0.460 | 0.492 |
| $NTU_\alpha$, $NTU_\beta$ of one compartment | 29, 33 | 42, 47 |
| Reach of the spray $s_{95}$ (cm) | 3.2 | 3.9 |
| Degree of wetting, mean over the bed (%) | 0 | 0.053 |

## 6. Outlet and classification

### 6.1 Flow through an opening in the side wall

In continuous operation of a single vessel, bed material leaves through a round opening of
diameter $D_\mathrm{o}$ (`outlet_diameter`, default 50 mm) in the side wall. Its centre lies at
the height $z_\mathrm{o}$ (`outlet_height`, default 0.1 m). The nozzle is on the axis and the
opening on one side, so the vessel is not axisymmetric. The model resolves the height only, and
the opening acts on the compartments at its level.

Fluidized solids flow out of an opening much as a liquid does. The pressure in the bed at a
point exceeds that outside by the weight of the bed above it. With the bulk density
$\rho_\mathrm{b}$ of the bed at incipient fluidization and the depth $h_0$ of the bed above the
point in the same state, this pressure is $\rho_\mathrm{b} g h_0$. Bernoulli's equation gives
the velocity $\sqrt{2 g h_0}$ of the jet, and a discharge coefficient $C_\mathrm{o}$ accounts
for its contraction and for friction. The solids flow through an opening of area $A_\mathrm{o}$
under a uniform depth is

$$
\dot M_\mathrm{o} = C_\mathrm{o} \rho_\mathrm{b} A_\mathrm{o} \sqrt{2 g h_0}, \qquad
\rho_\mathrm{b} = \rho_\mathrm{p} (1 - \varepsilon_0)
\tag{6.1}
$$

This is the equation of Jones and Davidson (1965). Their coefficient is about 0.5
for orifice plates and approaches one for long shaped nozzles. The default is 0.5
(`outlet_coefficient`). The voidage at incipient fluidization is taken as that of the packed
bed, $\varepsilon_0 = 0.4$.

The operating bed is expanded. The solids above the height $z$ are the same in both states,
which converts the expanded depth $h - z$ to the depth at incipient fluidization:

$$
h_0(z) = \max (h - z, 0) \thinspace \frac{1 - \varepsilon}{1 - \varepsilon_0}
\tag{6.2}
$$

The depth varies over the opening, and the bed surface may lie within it. The flow is therefore
integrated over the opening. With the radius $R_\mathrm{o} = D_\mathrm{o}/2$,

$$
\dot M_\mathrm{o} = C_\mathrm{o} \rho_\mathrm{b}
\int_{z_\mathrm{o} - R_\mathrm{o}}^{z_\mathrm{o} + R_\mathrm{o}} \sqrt{2 g h_0(z)} \thinspace
2 \sqrt{R_\mathrm{o}^2 - (z - z_\mathrm{o})^2} \thinspace \mathrm{d}z
\tag{6.3}
$$

The parts of the opening above the bed surface pass nothing. A half-covered opening passes less
than half of the flow of an opening deep in the bed, because the depth above its covered part is
small. If the bed surface is below the opening, no solids leave and the bed grows until it
reaches the opening.

Equation (6.3) gives the largest flow of unclassified bed material, that is, a capacity. The
flow that is withdrawn is set by the control of the bed mass.

### 6.2 Control of the bed mass

In continuous operation the bed is held at the mass $M_\mathrm{set}$, which is the initial mass
(`bed_mass`). When the solids exceed it, a stream $\dot M_\mathrm{draw}$ of bed material is
presented to the classifier or to the screens. Let $P(d)$ be the probability that a particle of
size $d$ in this stream becomes product. The bed is well mixed with respect to size, so product
leaves with the number rate

$$
\dot n_\mathrm{prod} = \frac{\dot M_\mathrm{draw}}{M} P(d) \thinspace n
\tag{6.4}
$$

The stream $\dot M_\mathrm{draw}$ is the smallest one that removes the excess of solids as
product, subject to two limits. It cannot exceed the capacity $\dot M_\mathrm{o}$ of the
opening. It is also limited by the capacity $\dot M_\mathrm{max}$ of the conveying equipment
behind the opening (`max_discharge`, default 500 kg/h). With a classifying outlet this limit
applies to the product, and with screens it applies to the whole withdrawn stream, because all
of it is conveyed.

If the bed contains too little material of product size, the excess cannot be removed and the
bed mass rises above its setpoint. Without a supply of nuclei, in contrast, the number of
particles falls, since each particle that leaves is not replaced.

### 6.3 Classifying outlet

Classifying air blown into the outlet returns fine particles to the bed and lets coarse ones
pass. The probability that a particle leaves is a cumulative normal distribution about the cut
size $d_\mathrm{cut}$ (`cut_diameter`, default 900 µm):

$$
P(d) = P_\mathrm{cut}(d) = \Phi \left( \frac{d - d_\mathrm{cut}}{\sigma d_\mathrm{cut}} \right)
\tag{6.5}
$$

The relative spread $\sigma$ (`cut_sharpness`, default 0.08) describes the sharpness of the cut.
The cut size could be derived from the velocity of the classifying air as the size whose
terminal velocity equals it, as in Heinrich et al. (2002). In this model the cut size is the
input, and the classifying air does not enter the balances of the bed.

### 6.4 Screens and mill

In the second arrangement unclassified bed material is withdrawn and screened outside the
granulator. It passes an upper screen of size $d_\mathrm{u}$ (default 1000 µm) and then a lower
screen of size $d_\mathrm{l}$ (700 µm). The probabilities that a particle stays on these
screens, $P_\mathrm{u}(d)$ and $P_\mathrm{l}(d)$, have the form of equation (6.5) with
$d_\mathrm{u}$ or $d_\mathrm{l}$ in place of $d_\mathrm{cut}$ and the same $\sigma$. A particle
is oversize with the probability $P_\mathrm{u}$, product with $(1 - P_\mathrm{u}) P_\mathrm{l}$
and undersize with $(1 - P_\mathrm{u})(1 - P_\mathrm{l})$. The three add up to one.

Product leaves by equation (6.4) with $P = (1 - P_\mathrm{u}) P_\mathrm{l}$. Undersize returns
to the bed unchanged. Oversize is milled and returns with the mass density $q_\mathrm{mill}(d)$
(1/m) of the normal distribution of section 2.5. The mill conserves mass, so the recycle term of
equation (2.3), net of the oversize that is taken out, is

$$
\dot n_\mathrm{rec} = \frac{\dot M_\mathrm{over}}{m(d)} q_\mathrm{mill}(d) -
\frac{\dot M_\mathrm{draw}}{M} P_\mathrm{u} n, \qquad
\dot M_\mathrm{over} = \frac{\dot M_\mathrm{draw}}{M} \int_0^\infty P_\mathrm{u} n m \thinspace
\mathrm{d}d
\tag{6.6}
$$

The cycle has no hold-up and no delay, and neither screens nor mill change the water or the heat
of the recycled material.

A bed with this cycle makes its own nuclei, and the number of nuclei depends on the oversize
that the bed has produced. This feedback can be unstable. When the mill supplies too many nuclei
at once, the particle surface of the bed rises, growth slows down by equation (2.7), and the
product stream stops until the new particles have reached product size. The process then settles
into a limit cycle. Heinrich et al. (2002) and Radichkov et al. (2006) analyse this behaviour.
The designs in [designs.py](../processlab/granulator/designs.py) contain a case that settles,
with oversize milled to 600 µm, and one that keeps oscillating, with 450 µm.

### 6.5 Water and heat of the product

The product carries the water and the enthalpy of the compartments in front of the opening. Let
$\omega_k$ be the share of the flow (6.3) that comes from compartment $k$. A product mass
$\Delta M$ then takes with it

$$
\Delta W = \Delta M \sum_k \omega_k \frac{W_k}{M/K}, \qquad
\Delta H = \Delta M \sum_k \omega_k \frac{H_k}{M/K}
\tag{6.7}
$$

The product taken from a compartment cannot exceed its solids mass, so $\Delta M \omega_k$ is
limited to $M/K$. The solids that leave in front of the opening are replaced from all heights,
since every compartment again holds the same share of the solids. The amounts $\Delta W$ and
$\Delta H$ are for this reason not taken from the compartments at the opening alone. Every
compartment gives up the same fraction $\Delta W/\sum_k W_k$ of its water and
$\Delta H/\sum_k H_k$ of its enthalpy.

## 7. Row of chambers with weirs

### 7.1 Chambers

A horizontal granulator is a row of fluidized chambers of common width $B$ (`width`, default 0.3
m). Particles stay for very different times in a single mixed bed, and a row of beds narrows
this distribution. The chambers can also be operated differently, for example with a last
chamber that cools the product without spray.

Chamber $j$ has the length $L_j$ and is a bed of its own with the equations of sections 2 to 5:
its own size distribution, compartments, nozzle and dust. Its cross-section is $L_j B$. Its
spray, its inlet temperature $T_{\mathrm{in},j}$ and the superficial velocity $u_j$ at this
temperature are inputs. The air flow follows from the velocity:

$$
\dot M_{\mathrm{a},j} = L_j B
\frac{u_j \rho_\mathrm{g}(T_{\mathrm{in},j}, Y_\mathrm{in})}{1 + Y_\mathrm{in}}
\tag{7.1}
$$

The chambers have separate air and do not exchange gas. The initial bed mass is distributed in
proportion to the length. The external nuclei enter the first chamber. The wall conductance $UA_\mathrm{w}$ of the
vessel is likewise divided in proportion to the length, since the wall area of a chamber grows
with it. All other inputs apply to each chamber with their full value. The
side opening and the bed mass control of section 6 are not used, because the weirs set the
hold-up.

The weirs treat the fluidized solids as a liquid. No weir law measured on fluidized solids was
consulted. One coefficient $C_\mathrm{w}$ (`weir_coefficient`, default 0.6) serves both kinds of
weir.

### 7.2 Overflow weir

At an overflow weir the bed spills over a crest at the height $z_\mathrm{w}$ when its level $h$
is above it. A layer at the height $z$ between the crest and the bed surface has the velocity
$\sqrt{2 g (h - z)}$ by Bernoulli's equation. Integration over the head $h - z_\mathrm{w}$ and
multiplication by the coefficient give the weir formula of Poleni, here for the mass flow of
solids:

$$
\dot M_\mathrm{of} = C_\mathrm{w} \rho_\mathrm{p} (1 - \varepsilon) B
\int_{z_\mathrm{w}}^{h} \sqrt{2 g (h - z)} \thinspace \mathrm{d}z
= \frac{2}{3} C_\mathrm{w} \rho_\mathrm{p} (1 - \varepsilon) B \sqrt{2 g}
\thinspace (h - z_\mathrm{w})^{3/2}
\tag{7.2}
$$

There is no flow for $h \le z_\mathrm{w}$. The crest height and the bed expansion set the
hold-up of the chamber. A higher gas velocity expands the bed, so that the same level
corresponds to fewer solids.

### 7.3 Underflow gap

At an underflow weir the solids pass a gap of height $s_\mathrm{gap}$ at the distributor. The
pressure there is the weight of the bed per area, and its difference between the chamber $j$ and
the next one drives the flow:

$$
\Delta p_j = g \left( \frac{M_j}{L_j B} - \frac{M_{j+1}}{L_{j+1} B} \right)
\tag{7.3}
$$

With the velocity $\sqrt{2 \lvert \Delta p_j \rvert/\rho_\mathrm{b}}$ and the bulk density
$\rho_\mathrm{b}$ of equation (6.1),

$$
\dot M_\mathrm{uf} = C_\mathrm{w} B s_\mathrm{gap} \sqrt{2 \rho_\mathrm{b} \lvert
\Delta p_j \rvert}
\tag{7.4}
$$

in the direction of the lower pressure, which may be back toward the feed. A gap evens out the
bed weights per area of the two chambers and not their levels, so the chamber with the higher
gas velocity stands higher. A gap does not hold back any solids by itself. The level is set by
the next overflow weir downstream, and the last chamber must therefore have one.

### 7.4 Streams between the chambers

A weir passes all sizes alike, so the stream has the size distribution of the bed that it
leaves. It carries the water and the heat of the uppermost compartment at an overflow weir and
of the lowest one at a gap. As at the product outlet, all compartments of the bed then give up
the same fraction of their water and enthalpy. The receiving chamber spreads what it receives
evenly over its height.

The stream over the last weir is the product. If the case has screens and a mill, the stream is
divided as in section 6.4, and the undersize and the milled oversize return to the first chamber
with a share of the water and heat of the stream in proportion to their mass.

## 8. Numerical method

### 8.1 Size grid

The size axis is divided into $I$ classes (200 by default) with the edges $d_{i+1/2}$, from
$d_{1/2}$ at the lower end to $d_{I+1/2}$ at `max_diameter` (2000 µm). All particles of a class
have the representative diameter $d_i$ and the mass $m_i = \rho_\mathrm{p} \pi d_i^3/6$. Bed
mass and surface are the sums

$$
M = \sum_i N_i m_i, \qquad A = \pi \sum_i N_i d_i^2
\tag{8.1}
$$

Two grids are available. The linear grid starts at zero, has the equal class width $\Delta d$,
and $d_i$ is the arithmetic mean of the two edges. The geometric grid starts at `min_diameter`
(20 µm). Neighbouring edges have the constant ratio $r = d_{i+1/2}/d_{i-1/2}$, and $d_i$ is the
geometric mean of the edges. Its classes are uniform in $\ln d$, and it resolves fine nuclei
next to coarse product with fewer classes.

### 8.2 Transport by growth

Integration of equation (2.3) over class $i$, by finite volumes, gives for the growth term

$$
\frac{\mathrm{d}N_i}{\mathrm{d}t} \bigg\vert_\mathrm{growth} = F_{i-1/2} - F_{i+1/2}
\tag{8.2}
$$

where the flux $F_{i+1/2}$, the value of $G n$ at the edge $d_{i+1/2}$, is the number of
particles per second that grow across the edge $d_{i+1/2}$. The number density at the edge must
be reconstructed from the class numbers. With a class number $\tilde N_{i+1/2}$ interpolated to
the edge,

$$
F_{i+1/2} = G \kappa_{i+1/2} \tilde N_{i+1/2}
\tag{8.3}
$$

$$
\kappa_{i+1/2} = \frac{1}{\Delta d} \quad \text{(linear grid)}, \qquad
\kappa_{i+1/2} = \frac{1}{d_{i+1/2} \ln r} \quad \text{(geometric grid)}
\tag{8.4}
$$

The factor $\kappa$ (1/m) is the number of classes that a particle passes per metre of growth.
On the geometric grid it follows from $\mathrm{d}(\ln d) = \mathrm{d}d/d$ and the uniform class
width $\ln r$ in this coordinate.

Particles only grow, so class $i$ is upwind of the edge $d_{i+1/2}$. The simplest choice
$\tilde N_{i+1/2} = N_i$ is stable but smears the distribution. The model uses the limited
scheme of Koren (1993). With the differences $\Delta^- = N_i - N_{i-1}$ and
$\Delta^+ = N_{i+1} - N_i$ and their ratio $\theta = \Delta^+/\Delta^-$,

$$
\tilde N_{i+1/2} = N_i + \frac{1}{2} \max \left[ 0, \min \left( 2 \theta,
\frac{1 + 2 \theta}{3}, 2 \right) \right] \Delta^-
\tag{8.5}
$$

Where the distribution is smooth, the middle argument applies and
$\tilde N_{i+1/2} = (-N_{i-1} + 5 N_i + 2 N_{i+1})/6$, which is third-order accurate in space.
At an extremum $\theta$ is negative and the scheme reduces to $\tilde N_{i+1/2} = N_i$. The
other two arguments bound the slope next to steep fronts, so that the reconstruction does not
create new extrema. The case $\Delta^- = 0$ also gives $N_i$. The value $N_0$ below the first
class is zero. No particles enter through $d_{1/2}$ or leave through $d_{I+1/2}$, so
$F_{1/2} = F_{I+1/2} = 0$. Particles that reach the last class remain there, and the model warns
when that class holds more than $10^{-4}$ of the bed mass. The scheme is implemented in
`limited` and `Granulator.grow` in [model.py](../processlab/granulator/model.py).

### 8.3 Growth rate on the grid

On a grid a particle that moves from class $i$ to class $i + 1$ gains the mass $m_{i+1} - m_i$.
Multiplying equation (8.2) by $m_i$ and summing over all classes gives the rate at which
transport adds mass to the bed:

$$
\sum_i m_i \left( F_{i-1/2} - F_{i+1/2} \right) = \sum_{i=1}^{I-1} F_{i+1/2}
\left( m_{i+1} - m_i \right)
\tag{8.6}
$$

With the growth rate of equation (2.7) this would match the deposited solids only up to the
error of the grid. The model therefore determines $G$ from the condition that the right-hand
side equals $\dot M_\mathrm{dep}$. With equation (8.3),

$$
G = \frac{\dot M_\mathrm{dep}}{\sum_{i=1}^{I-1} \kappa_{i+1/2} \tilde N_{i+1/2}
\left( m_{i+1} - m_i \right)}
\tag{8.7}
$$

The solids balance then closes to roundoff on any grid. The total number of particles is
conserved as well, because each flux leaves one class and enters the next. On a fine grid
$m_{i+1} - m_i$ tends to $\rho_\mathrm{p} (\pi/2) d^2/\kappa$, the denominator tends to
$\rho_\mathrm{p} A/2$, and equation (8.7) tends to equation (2.7). For the initial bed of the
default case the two differ by 0.10 % with 200 classes, 0.013 % with 400 and 0.0016 % with 800.

Equation (8.7) guarantees conservation, not accuracy. A coarse grid still broadens the
distribution, which only a repeated calculation with more classes reveals.

### 8.4 Time integration of growth

Growth is integrated with Heun's method. If $\mathbf{f}(\mathbf{N})$ is the right-hand side of
equation (8.2) with equations (8.5) and (8.7),

$$
\mathbf{N}^\ast = \mathbf{N} + \Delta t \thinspace \mathbf{f}(\mathbf{N}), \qquad
\mathbf{N}^\mathrm{new} = \mathbf{N} + \frac{\Delta t}{2} \left[ \mathbf{f}(\mathbf{N}) +
\mathbf{f}(\mathbf{N}^\ast) \right]
\tag{8.8}
$$

The method is second-order accurate in time. Each stage adds the mass
$\Delta t \thinspace \dot M_\mathrm{dep}$ exactly, and so does their mean. The reported growth
rate is the mean of the two stages.

The scheme is explicit, and the step is limited so that growth crosses at most 0.4 classes at
any edge with a flux. The remaining time $t_\mathrm{end} - t$ to the next snapshot is divided
into equal parts that satisfy the limit:

$$
\Delta t = \frac{t_\mathrm{end} - t}{\left\lceil (t_\mathrm{end} - t) \thinspace G
\max_i \kappa_{i+1/2} / 0.4 \right\rceil}
\tag{8.9}
$$

The maximum is taken over the edges with $\tilde N_{i+1/2} \gt 0$, and the division is repeated
before every step. Without growth the whole remaining time is one step. The dust share in the
deposition rate used for this estimate is that of the previous step. In the default case the
limit corresponds to a step of 218 s at the start. This is done in `Granulator.advance`.

### 8.5 Integration of the drying balances

The balances (5.14) and (5.15) are stiff, since the film empties within a second and the bed
temperature changes within minutes. An explicit method would need steps well below a second. The
model uses the implicit Euler method instead. A growth step is divided into equal drying steps
$\Delta t_\mathrm{d}$ of at most 30 s. The unknowns are collected in the vector

$$
\mathbf{y} = \left( W_1, \dots, W_K, \thinspace H_1, \dots, H_K, \thinspace E,
\thinspace Q_\mathrm{g}, \thinspace Q_\mathrm{w} \right)
\tag{8.10}
$$

whose last three components accumulate over the growth step the evaporated water $E$, the heat
$Q_\mathrm{g}$ from the gas net of the enthalpy of the vapour, and the wall loss $Q_\mathrm{w}$.
Their time derivatives are

$$
\dot E = \sum_k \dot M_{\mathrm{v},k}, \qquad
\dot Q_\mathrm{g} = \sum_k \left[ \dot Q_k - \dot M_{\mathrm{v},k} \left( \Delta h_\mathrm{v} +
c_\mathrm{v} T_k \right) \right], \qquad
\dot Q_\mathrm{w} = \sum_k \frac{UA_\mathrm{w}}{K} \left( T_k - T_\mathrm{amb} \right)
\tag{8.11}
$$

With $\mathbf{g}$ for the right-hand sides, the new state is the solution of

$$
\mathbf{r}(\mathbf{y}^\mathrm{new}) = \mathbf{y}^\mathrm{new} - \mathbf{y}^\mathrm{old} -
\Delta t_\mathrm{d} \thinspace \mathbf{g}(t^\mathrm{new}, \mathbf{y}^\mathrm{new}) = 0
\tag{8.12}
$$

It is found by Newton's method. Each iteration solves the linear system

$$
\left( \mathbf{I} - \Delta t_\mathrm{d} \frac{\partial \mathbf{g}}{\partial \mathbf{y}}
\right) \delta \mathbf{y}
= - \mathbf{r}(\mathbf{y})
\tag{8.13}
$$

for the correction $\delta \mathbf{y}$. The Jacobian matrix is formed by finite differences.
Each unknown is perturbed by $10^{-7}$ of the larger of its magnitude and a scale, which is
$10^{-6}$ kg for water and 1 J for enthalpy and heat, and all perturbed states are evaluated in
one call. The iteration ends when every correction is below $10^{-10}$ of the same magnitude. If
this is not reached in 12 iterations, the step is divided into two halves, each solved in the
same way. The run stops with an error if a step still fails after 21 successive halvings.

The accumulated quantities are integrated by the same implicit step as the states. The exchange
terms of equation (5.13) cancel in the sum over the compartments. The sum of equation (8.12)
over all water components is therefore a balance of water without a discretization error, and
the same holds for the enthalpy. Both balances close to roundoff for any step once Newton's
method has converged, although the states themselves are only first-order accurate in time.

Three details complete the method. The gas state, the transfer coefficients, the spray shares
and the particle surface are evaluated once at the start of the growth step and kept constant,
while the solids mass in equation (5.17) grows linearly. A negative water mass is treated as
zero in equations (5.6) and (5.17). If one remains at the end, it is set to zero and the
difference is taken off the evaporated water, which keeps the water balance closed. These parts
are implemented in `implicit`, `Granulator.dry` and `Granulator.sweep`.

### 8.6 Discharge over a step

The outlet acts at the end of each growth step on the bed after growth and birth of nuclei. The
integral (6.3) is evaluated with 24 horizontal strips of equal height, whose areas are scaled to
add up to the area of the circle. Each strip belongs to the compartment at the height of its
centre. This gives the capacity $\dot M_\mathrm{o}$ and the shares $\omega_k$
(`Granulator.outlet`).

`Granulator.discharge` then withdraws the fraction $f = \dot M_\mathrm{draw} \Delta t/M$ of the
bed. With the product $M_P = \sum_i P(d_i) N_i m_i$ that the whole bed contains,

$$
f = \min \left( \frac{M - M_\mathrm{set}}{M_P}, \thinspace f_\mathrm{max}, \thinspace
\frac{\dot M_\mathrm{o} \Delta t}{M}, \thinspace 1 \right)
\tag{8.14}
$$

$$
f_\mathrm{max} = \frac{\dot M_\mathrm{max} \Delta t}{M_P} \quad \text{(classifying outlet)},
\qquad
f_\mathrm{max} = \frac{\dot M_\mathrm{max} \Delta t}{M} \quad \text{(screens and mill)}
\tag{8.15}
$$

Nothing is withdrawn when $M \le M_\mathrm{set}$. The product takes $f P(d_i) N_i$ particles
from class $i$. With screens and mill, $f P_\mathrm{u}(d_i) N_i$ oversize particles are also
removed, and their mass is returned with the distribution of the milled material. If the first
argument of equation (8.14) is the smallest, the bed mass is at its setpoint after the step.

### 8.7 Order of operations in a step

One growth step of a single bed consists of the following operations in this order
(`Granulator.substep`):

1. The gas state, the spray shares and the dust share $\chi$ are computed for the current bed,
   and water and enthalpy are advanced over the step (section 8.5).
2. The particle numbers are advanced by growth with the deposition rate (2.16) (section 8.4).
3. The nuclei $\dot M_\mathrm{nuc} \Delta t$ of equation (2.15) are added to their classes.
4. In continuous operation of a single vessel, product is withdrawn, and milled material is
   returned (section 8.6).

The two balances are thus coupled one after the other. Growth affects drying through the solids
mass, the surface, the Sauter diameter and the bed height. Drying affects the size distribution
only through the bed temperature. It enters the gas properties and through them the voidage and
the bed height, on which the dust share of a bottom spray and the flows through the outlet or
over the weirs depend. The wetting has no effect on growth, and a flooded bed still grows by
layering.

### 8.8 Coupling of the chambers

A row of chambers is advanced by `Train.advance` in
[train.py](../processlab/granulator/train.py). The time to the next snapshot is divided into
equal exchange steps $\Delta t_\mathrm{e}$ of at most 60 s. In each of them every chamber is
first advanced on its own, with as many growth steps as it needs. Then the solids are moved over
the weirs (`Train.exchange`).

The flows (7.2) and (7.4) cannot be evaluated with the levels at the start of the exchange.
With the default weirs and throughputs, the head that equation (7.2) needs at steady state is
between less than 1 mm and about 1 cm, and the solids above the crest are fewer than those that pass in 60 s. A gap
passes the difference in weight between two beds within seconds. The exchange is therefore
implicit: every weir passes the flow that belongs to the levels at the end of the exchange. Let
$m_j$ be the mass that weir $j$ passes in $\Delta t_\mathrm{e}$, negative for solids that go
back through a gap. The bed masses after the exchange are

$$
M_j' = M_j - m_j + m_{j-1}, \qquad M_1' = M_1 - m_1 + r \thinspace m_J
\tag{8.16}
$$

where $J$ is the last weir and $r$ is the share of its stream that the screens return to the
first chamber, taken from the preceding exchange (zero without screens). By equation (3.10)
the level is proportional to the mass at constant voidage, $h_j' = h_j M_j'/M_j$. The $J$
masses follow from one equation per weir. For an overflow weir it is equation (7.2) with the
level after the exchange:

$$
m_j = \frac{2}{3} C_\mathrm{w} \rho_\mathrm{p} (1 - \varepsilon_j) B \sqrt{2 g}
\thinspace \max \left( h_j' - z_\mathrm{w}, 0 \right)^{3/2} \Delta t_\mathrm{e}
\tag{8.17}
$$

For a gap, equation (7.4) is solved for the pressure difference, which removes the root and
its infinite slope at level beds:

$$
g \left( \frac{M_j'}{L_j B} - \frac{M_{j+1}'}{L_{j+1} B} \right) =
\frac{m_j \lvert m_j \rvert}
{2 \rho_0 \left( C_\mathrm{w} B s \Delta t_\mathrm{e} \right)^2}
\tag{8.18}
$$

Newton's method solves equations (8.17) and (8.18) for all $m_j$ together (`Train.transfers`),
starting from zero and halving a step that does not lower the largest residual. The Jacobian
is formed analytically. The scheme is a backward Euler step of the solids balances of the
chambers. It is stable for any step, and at a steady throughput $\dot M$ it returns
$m_j = \dot M \Delta t_\mathrm{e}$ only at the heads and weight differences that equations
(7.2) and (7.4) give for $\dot M$. The hold-up therefore depends on $C_\mathrm{w}$ and not on
$\Delta t_\mathrm{e}$. After 2 h of the design "Three chambers with underflow gaps, screens
and mill" the first bed is 0.308 m high with $C_\mathrm{w} = 0.6$ and 0.321 m with
$C_\mathrm{w} = 0.2$, and exchanges every 10 s change both values by less than 0.5 mm.

The streams are then withdrawn and received (`Train.transfer`). All streams are withdrawn
before any is received, so each has the composition of its chamber before the exchange. With
screens, most of the last stream returns, and the circulation through the row can exceed the
hold-up of a chamber within 60 s (about 1200 kg/h against 15 kg in the design above). A stream
with the composition of the old bed would then be wrong. If any $m_j$ exceeds one tenth of the
smallest bed mass, the exchange is divided into equal passes that stay below this share, and
equations (8.16) to (8.18) are solved again for each pass.

## 9. Assumptions and limits of validity

### 9.1 Physical assumptions

The model describes growth by layering on a bed that stays fluidized and nearly dry. Within this
range, the assumptions with the greatest influence on the results are the following.

**Growth.** All particles receive solids in proportion to their surface, wherever they are in
the bed. A real bed coats only the particles that pass the spray zone, and the number of passes
differs from particle to particle, which broadens the distribution. This effect is not modelled.
Core, layer and milled material have one density, and the layer has no separate porosity.
Agglomeration, attrition and breakage are absent.

**Fluidization.** The bed is homogeneous over the cross-section, and its level is steady.
Bubbles and the solids circulation appear only through the mixing time, which is an input.
Coarse and fine particles do not segregate. Fines stay in the bed even if the gas could carry
them out.

**Spray.** The spray has no radial extent, so the wetting next to the nozzle is averaged over
the cross-section and local overwetting is underestimated. Drops do not dry in flight, except
for the overspray that is entered, and every impact leads to deposition. The voidage of the jet
and the overspray are inputs, not results of the atomizing conditions.

**Drying.** The film has a constant thickness, and water is free water throughout. There is no
falling-rate period, no sorption and no resistance to diffusion in the layer. The transfer
correlation was made for packed beds. The saturation pressure is that over liquid water, also
where the solids would be below 0 °C.

**Outlet and weirs.** The solids behave as a liquid. The coefficient of the side opening is
supported by the abstract of one source, and that of the weirs by none. Real overflow weirs
favour fines and underflow gaps favour coarse particles. The distance between the spray and the
outlet plays no part, since only the height is resolved.

The model has not been compared with experiments. It is suited to comparing settings and to
studying trends. It should not be used to size equipment without a comparison with measurements.

### 9.2 Conditions that raise a warning

The model continues to run outside its range of validity and attaches warnings to the snapshot.
The conditions are checked with the state at the time of the snapshot.

| Condition | Meaning |
| --- | --- |
| $u \lt u_\mathrm{mf}$ | The bed is not fluidized |
| More than 1 % of the bed mass has $u_{\mathrm{t},i} \lt u$ | The gas could carry out part of the bed |
| $h$ above the vessel height | The expanded bed does not fit into the vessel |
| $h \gt z_\mathrm{n}$ with a spraying top nozzle | The nozzle is covered by the bed |
| Mean of $\varphi_k$ equal to 1 | The spray exceeds the drying capacity |
| Largest $\varphi_k$ equal to 1 | The spray zone is flooded and particles may stick together |
| $\psi_\mathrm{pass} \gt$ 2 % | Part of the spray passes through the bed |
| More than $10^{-4}$ of the bed mass in the last class | The size grid ends too low |
| Opening entirely above the bed surface | No solids can leave |
| Capacity of the opening below the required stream | The bed grows |
| $M \gt 1.05 M_\mathrm{set}$ | Too little material of product size |

The last three apply to continuous operation of a single vessel, and only the first that is met
is shown. The one on the capacity of the opening refers to the last withdrawal and not to the
state at the snapshot. The warning on the vessel height likewise takes precedence over that on
the nozzle, and the warning on the whole bed over that on the spray zone.

## 10. Verification

### 10.1 Balance errors

Every snapshot contains the relative errors of three balances, each formed from the initial
state and the amounts accumulated since. For the solids, with the masses $M_\mathrm{s}$ sprayed,
$M_\mathrm{seed}$ fed as external nuclei, $M_\mathrm{prod}$ discharged, $M_\mathrm{lost}$ lost
as dust and $M_\mathrm{mov}$ received over weirs less those passed on,

$$
e_\mathrm{s} = \frac{M + M_\mathrm{prod} + M_\mathrm{lost} - M_\mathrm{mov} -
\left( M_0 + M_\mathrm{s} + M_\mathrm{seed} \right)}
{M_0 + M_\mathrm{s} + M_\mathrm{seed}}
\tag{10.1}
$$

For the water, with the supply $W_\mathrm{in}$ of the spray, the evaporation $E$ from the bed,
the water $W_\mathrm{prod}$ in the product, the water $W_\mathrm{lost}$ of drops that did not
land and the net water $W_\mathrm{mov}$ received over weirs,

$$
e_\mathrm{w} = \frac{\sum_k W_k + E + W_\mathrm{prod} + W_\mathrm{lost} -
W_\mathrm{mov} - W_\mathrm{in}}
{\max \left( W_\mathrm{in}, \lvert W_\mathrm{mov} \rvert \right)}
\tag{10.2}
$$

For the enthalpy, with the sum $H_\mathrm{sup} = H_0 + H_\mathrm{in} + Q_\mathrm{g}$ of the
initial enthalpy, the enthalpy of the feeds and the net heat from the gas, and with the
enthalpies $H_\mathrm{prod}$ of the product and $H_\mathrm{mov}$ received over weirs,

$$
e_\mathrm{h} = \frac{\sum_k H_k + Q_\mathrm{w} + H_\mathrm{prod} - H_\mathrm{mov} -
H_\mathrm{sup}}
{\max \left( \lvert H_\mathrm{sup} \rvert, \lvert Q_\mathrm{g} \rvert \right)}
\tag{10.3}
$$

The denominators of equations (10.2) and (10.3) have lower limits of $10^{-12}$ kg and 1 J,
which prevent a division by zero. In a row of chambers, the largest error of any chamber is
reported, and an additional solids balance covers the row as a whole. All errors are at the
level of roundoff. This shows that nothing is lost in the arithmetic. It does not show that the
grid or the step is fine enough, nor that the closures are correct.

### 10.2 Limiting cases

The tests in [test_model.py](../tests/granulator/test_model.py) compare the solution with
results that are known independently of it.

| Subject | Check |
| --- | --- |
| Batch growth | Median size and layer thickness agree with equation (2.10), the particle number is constant, the width of a narrow distribution grows less than threefold |
| Growth rate | Equation (8.7) agrees with (2.7) within 0.1 % on 800 classes, transport conserves mass and number |
| Limiter | Edge values stay between the neighbouring class numbers, a linear distribution is reproduced exactly |
| Grids | Linear and geometric grid give the same sizes within 0.3 %, distributions are normalized |
| Steady drying | Evaporation equals the spray water, the exhaust humidity follows from the water balance, the exhaust leaves at the temperature of the uppermost solids |
| Wall loss | The bed is cooler and the enthalpy balance closes |
| Excess spray | The surface is fully wetted, the water loading rises and the water balance closes |
| Compartments | One compartment agrees with many at very fast mixing, slow mixing makes the spray zone cooler and wetter |
| Spray | Top and bottom sprays land next to their nozzle, a submerged nozzle wets nothing above itself, all shares sum to one |
| Impingement | The efficiency has the correct limits for small and large Stokes numbers |
| Side opening | A small deep opening agrees with equation (6.1), an opening above the bed passes nothing, a half-covered one less than half |
| Classifying outlet | The product rate at steady state equals the sprayed solids and the nuclei fed |
| Screens and mill | Milling to 600 µm settles, milling to 450 µm oscillates |
| Dust | Removed, layered and loose dust give the expected bed mass and particle number |
| Overflow weirs | The beds stand at their crests, and each weir passes what was fed upstream of it |
| Underflow gaps | The weights per area of neighbouring beds agree within 3 % |
| Screened row | Undersize and milled oversize return to the first chamber, all balances close |

The solver of the standalone page is a separate implementation in JavaScript. A
[further test](../tests/granulator/test_standalone.py) compares it with the Python model for all
designs.

## 11. Nomenclature

Temperatures are in °C unless marked as absolute. Case fields are named in the text where the
quantity first appears.

### 11.1 Latin symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $A$ | total particle surface of the bed | m² |
| $A_\mathrm{bed}$ | cross-section of the bed | m² |
| $A_\mathrm{o}$ | area of the outlet opening | m² |
| $a$ | surface of a particle, integration variable for the particle surface | m² |
| $a_\mathrm{pr}$ | projected particle area per volume of the jet | 1/m |
| $a_\eta$, $b_\eta$ | constants of the impingement efficiency | – |
| $B$ | width of the chambers | m |
| $C_\mathrm{N}$ | normalization constant of a size distribution | – |
| $C_\mathrm{o}$, $C_\mathrm{w}$ | discharge coefficients of the outlet and of the weirs | – |
| $c$ | mass of drops per gas volume | kg/m³ |
| $c_\mathrm{a}$, $c_\mathrm{v}$, $c_\mathrm{l}$, $c_\mathrm{s}$ | heat capacities of dry air, vapour, liquid water and dry solids | J/(kg K) |
| $c_\mathrm{g}$ | heat capacity of the humid gas per kg of dry air | J/(kg K) |
| $D_\mathrm{o}$, $R_\mathrm{o}$ | diameter and radius of the outlet opening | m |
| $D_\mathrm{v}$ | diffusivity of vapour in air | m²/s |
| $D_z$ | dispersion coefficient of the solids over the height | m²/s |
| $d$, $\bar d$ | particle diameter, mean of a size distribution | m |
| $d_i$, $d_{i+1/2}$ | representative diameter of class $i$, upper edge of class $i$ | m |
| $d_{32}$ | Sauter mean diameter | m |
| $d_\mathrm{cut}$, $d_\mathrm{u}$, $d_\mathrm{l}$ | cut size, size of the upper and of the lower screen | m |
| $d_\mathrm{drop}$ | drop diameter | m |
| $E$ | accumulated evaporation from the bed | kg |
| $e_\mathrm{s}$, $e_\mathrm{w}$, $e_\mathrm{h}$ | relative errors of the balances of solids, water and enthalpy | – |
| $F_{i+1/2}$ | number of particles growing across a class edge per time | 1/s |
| $\mathbf{f}$, $\mathbf{g}$ | right-hand sides of the growth equations and of the drying balances | 1/s; kg/s, W |
| $f$, $f_\mathrm{max}$ | fraction of the bed withdrawn in a step, its limit by conveying | – |
| $G$ | growth rate of the particle diameter | m/s |
| $g$ | acceleration of gravity | m/s² |
| $H_k$ | enthalpy of the wet solids in compartment $k$ | J |
| $\dot H_{\mathrm{in},k}$ | enthalpy flow of the feeds into compartment $k$ | W |
| $h$ | height of the expanded bed | m |
| $h_0$ | bed depth above a point at incipient fluidization | m |
| $\Delta h_\mathrm{v}$ | latent heat of evaporation at 0 °C | J/kg |
| $I$, $K$ | number of size classes, number of compartments | – |
| $\mathbf{I}$ | identity matrix | – |
| $k_\mathrm{g}$ | thermal conductivity of the gas | W/(m K) |
| $L_j$ | length of chamber $j$ | m |
| $M$ | dry solids mass of the bed | kg |
| $\Delta M$, $\Delta W$, $\Delta H$ | solids, water and enthalpy moved in a step, by the product or over a weir | kg, kg, J |
| $M_P$ | product contained in the bed | kg |
| $\dot M$ | mass flow, in section 4.1 of the drops along the jet | kg/s |
| $\dot M_\mathrm{a}$ | flow of dry air | kg/s |
| $\dot M_\mathrm{dep}$, $\dot M_\mathrm{int}$ | deposition rate of solids, part of it from integrated dust | kg/s |
| $\dot M_\mathrm{draw}$ | bed material withdrawn for classification | kg/s |
| $\dot M_\mathrm{max}$, $\dot M_\mathrm{o}$ | capacity of the conveying, capacity of the outlet opening | kg/s |
| $\dot M_\mathrm{of}$, $\dot M_\mathrm{uf}$ | solids flow over an overflow weir, through an underflow gap | kg/s |
| $\dot M_\mathrm{spr}$, $\dot M_\mathrm{s}$, $\dot M_\mathrm{w}$ | spray, its solids, its water | kg/s |
| $\dot M_{\mathrm{v},k}$ | evaporation rate in compartment $k$ | kg/s |
| $m$ | mass of a particle | kg |
| $N_i$, $\mathbf{N}$ | number of particles in class $i$, vector of all classes | – |
| $\tilde N_{i+1/2}$ | class number reconstructed at an edge | – |
| $n$ | number density over the diameter | 1/m |
| $\dot n$ | rate of change of the number density | 1/(m s) |
| $P$ | separation probability | – |
| $p$, $p_\mathrm{sat}$ | total pressure, saturation pressure of water | Pa |
| $\Delta p_\mathrm{bed}$, $\Delta p_j$ | pressure drop of the bed, pressure difference at a gap | Pa |
| $\dot Q_k$ | heat from the gas to compartment $k$ | W |
| $Q_\mathrm{g}$, $Q_\mathrm{w}$ | accumulated net heat from the gas, accumulated wall loss | J |
| $q_\mathrm{mill}$ | mass density of the milled material over the diameter | 1/m |
| $R_\mathrm{a}$ | gas constant of dry air | J/(kg K) |
| $RH_\mathrm{out}$ | relative humidity of the exhaust | – |
| $r$ | ratio of neighbouring edges of the geometric grid | – |
| $\mathbf{r}$ | residual of the implicit step | kg, J |
| $S$ | cross-section of the spray jet | m² |
| $s$, $s_{95}$ | distance along the spray, reach of the spray | m |
| $s_d$ | standard deviation of a size distribution | m |
| $s_\mathrm{gap}$ | height of an underflow gap | m |
| $s_\mathrm{lay}$ | thickness of the layer deposited on a particle | m |
| $T$ | temperature | °C |
| $t$, $\Delta t$ | time, length of a growth step | s |
| $\Delta t_\mathrm{d}$, $\Delta t_\mathrm{e}$ | length of a drying step, of an exchange step | s |
| $UA_\mathrm{w}$ | conductance of the wall for heat loss | W/K |
| $u$, $u_\mathrm{mf}$, $u_\mathrm{t}$ | superficial, minimum fluidization and terminal velocity | m/s |
| $u_\mathrm{drop}$, $u_\mathrm{rel}$ | drop velocity, its value relative to the gas | m/s |
| $v$ | drop velocity relative to the particles | m/s |
| $W_k$ | liquid water in compartment $k$ | kg |
| $w$ | mass fraction in a size interval | – |
| $w_\mathrm{s}$ | mass fraction of solids in the spray | – |
| $X$ | water loading of the bed, kg water per kg dry solids | kg/kg |
| $x_\mathrm{o}$, $x_\mathrm{r}$, $x_\mathrm{i}$ | share of overspray, of dust returned, of returned dust integrated | – |
| $Y$ | humidity, kg vapour per kg dry air | kg/kg |
| $\mathbf{y}$ | vector of unknowns of the drying balances | kg, J |
| $z$, $z_k$ | height above the distributor, upper edge of compartment $k$ | m |
| $z_\mathrm{n}$, $z_\mathrm{s}$ | height of the nozzle, height at which interception starts | m |
| $z_\mathrm{o}$, $z_\mathrm{w}$ | height of the centre of the opening, of a weir crest | m |

### 11.2 Greek symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $\alpha$ | heat transfer coefficient | W/(m² K) |
| $\beta$ | mass transfer coefficient | m/s |
| $\Gamma_k$ | water or enthalpy held by compartment $k$, in equation (5.13) | kg or J |
| $\Delta^-$, $\Delta^+$ | differences of class numbers below and above a class | – |
| $\Delta d$ | class width of the linear grid | m |
| $\delta$ | thickness of the liquid film | m |
| $\delta \mathbf{y}$ | Newton correction | kg, J |
| $\varepsilon$, $\varepsilon_\mathrm{jet}$ | voidage of the bed, of the spray jet | – |
| $\varepsilon_0$, $\varepsilon_\mathrm{mf}$ | voidage of the packed bed (0.4), at minimum fluidization | – |
| $\eta$ | impingement efficiency | – |
| $\Theta$ | absolute temperature | K |
| $\theta$ | ratio of successive differences in the limiter | – |
| $\kappa_{i+1/2}$ | classes crossed per metre of growth | 1/m |
| $\lambda$ | decay constant of the spray | 1/m |
| $\mu$ | dynamic viscosity of the gas | Pa s |
| $\rho_\mathrm{b}$ | bulk density of the bed at incipient fluidization | kg/m³ |
| $\rho_\mathrm{g}$, $\rho_\mathrm{p}$, $\rho_\mathrm{w}$ | density of the humid gas, of the particles, of water | kg/m³ |
| $\sigma$ | relative spread of a separation curve | – |
| $\tau$ | mixing time of the solids over the bed height | s |
| $\Phi$ | cumulative normal distribution | – |
| $\varphi_k$ | degree of wetting in compartment $k$ | – |
| $\chi$ | share of the sprayed solids that becomes dust | – |
| $\psi_k$, $\psi_\mathrm{pass}$ | share of the spray that lands in compartment $k$, that passes the bed | – |
| $\omega_k$ | share of the outlet flow from compartment $k$ | – |

### 11.3 Subscripts and superscripts

| Index | Meaning |
| --- | --- |
| 0 | initial state, with $z$, $Y$ and $T_\mathrm{g}$ the lower end of the bed, with $h$ and $\varepsilon$ incipient fluidization |
| a, v, l, w | dry air, vapour, liquid water, water (with $\dot M$ and $\rho$) or wall |
| amb | ambient |
| bed | mean or total of the bed |
| g | gas |
| $i$ | size class |
| in, out | entering, leaving |
| $j$ | chamber |
| $k$ | compartment, counted from the distributor |
| lam, turb | laminar and turbulent boundary layer |
| lost | lost with the exhaust |
| mf | minimum fluidization |
| mov | exchanged over weirs, net amount received |
| nuc, seed | nuclei, external feed of nuclei |
| over, rec | oversize, recycle |
| prod | product |
| s, p | solids, particle |
| sat | saturation |
| set | setpoint |
| spr | spray |
| sup | supplied |
| new, old | end and start of a time step |

### 11.4 Dimensionless groups

| Group | Definition | Characteristic length and velocity |
| --- | --- | --- |
| $Ar$ | $g d_{32}^3 \rho_\mathrm{g} (\rho_\mathrm{p} - \rho_\mathrm{g})/\mu^2$ | $d_{32}$, or $d_i$ for the terminal velocity |
| $d^\ast$ | $Ar_i^{1/3}$ | $d_i$ |
| $NTU_\alpha$ | $\alpha (A/K)/(\dot M_\mathrm{a} c_\mathrm{g})$ | – |
| $NTU_\beta$ | $\beta \rho_\mathrm{g} (A/K)/[\dot M_\mathrm{a} (1 + Y_\mathrm{in})]$ | – |
| $Nu$ | $\alpha d_{32}/k_\mathrm{g}$ | $d_{32}$ |
| $Pr$ | $c_\mathrm{a} \mu/k_\mathrm{g}$ | – |
| $Re$ | $\rho_\mathrm{g} u d_{32}/\mu$ | $d_{32}$, superficial velocity |
| $Re_\varepsilon$ | $Re/\varepsilon$ | $d_{32}$, interstitial velocity |
| $Re_\mathrm{mf}$ | $\rho_\mathrm{g} u_\mathrm{mf} d_{32}/\mu$ | $d_{32}$, minimum fluidization velocity |
| $Re_\mathrm{p}$ | $\rho_\mathrm{g} u_\mathrm{rel} d_{32}/\mu$ | $d_{32}$, drop velocity relative to the gas |
| $Re_\mathrm{t}$ | $\rho_\mathrm{g} u_{\mathrm{t},i} d_i/\mu$ | $d_i$, terminal velocity |
| $Sc$ | $\mu/(\rho_\mathrm{g} D_\mathrm{v})$ | – |
| $Sh$ | $\beta d_{32}/D_\mathrm{v}$ | $d_{32}$ |
| $St$ | $\rho_\mathrm{w} u_\mathrm{rel} d_\mathrm{drop}^2/(18 \mu d_{32})$ | $d_{32}$, drop velocity relative to the gas |

## 12. References

- S. Ergun, Fluid flow through packed columns, Chem. Eng. Prog. 48 (1952) 89–94.
- V. Gnielinski, Wärme- und Stoffübertragung in Festbetten, Chem.-Ing.-Tech. 52 (1980) 228–236.
  doi:[10.1002/cite.330520306](https://doi.org/10.1002/cite.330520306).
- V. D. Goroshko, R. B. Rozenbaum, O. M. Todes, Approximate relationships in the hydraulics of
  fluidized beds and constrained fall (in Russian), Izv. Vyssh. Uchebn. Zaved., Neft i Gaz, no.
  1 (1958) 125–131. The original was not seen, and relation (3.9) is not checked against it.
- G. Grünewald, A. Dinkova, M. Kind, Fluidized bed spray granulation – From process
  understanding to modeling of nucleation and dust integration, Proceedings of the European
  Congress of Chemical Engineering (ECCE-6), Copenhagen, 16–20 September 2007,
  [full text](https://skoge.folk.ntnu.no/prost/proceedings/ecce6_sep07/upload/2824.pdf).
- A. Haider, O. Levenspiel, Drag coefficient and terminal velocity of spherical and nonspherical
  particles, Powder Technol. 58 (1989) 63–70.
  doi:[10.1016/0032-5910(89)80008-7](https://doi.org/10.1016/0032-5910(89)80008-7).
- S. Heinrich, L. Mörl, Fluidized bed spray granulation – A new model for the description of
  particle wetting and of temperature and concentration distribution, Chem. Eng. Process. 38
  (1999) 635–663.
  doi:[10.1016/S0255-2701(99)00065-3](https://doi.org/10.1016/S0255-2701(99)00065-3). The model
  follows its structure; the equations were not checked against its text.
- S. Heinrich, M. Peglow, M. Ihlow, M. Henneberg, L. Mörl, Analysis of the start-up process in
  continuous fluidized bed spray granulation by population balance modelling, Chem. Eng. Sci. 57
  (2002) 4369–4390.
  doi:[10.1016/S0009-2509(02)00352-4](https://doi.org/10.1016/S0009-2509(02)00352-4). The model
  follows its structure; the equations were not checked against its text.
- H. M. Hulburt, S. Katz, Some problems in particle technology: A statistical mechanical
  formulation, Chem. Eng. Sci. 19 (1964) 555–574.
  doi:[10.1016/0009-2509(64)85047-8](https://doi.org/10.1016/0009-2509(64)85047-8).
- D. R. M. Jones, J. F. Davidson, The flow of particles from a fluidised bed through an orifice,
  Rheol. Acta 4 (1965) 180–192. doi:[10.1007/BF01969254](https://doi.org/10.1007/BF01969254).
  Only the abstract was consulted.
- B. Koren, A robust upwind discretization method for advection, diffusion and source terms, in:
  C. B. Vreugdenhil, B. Koren (Eds.), Numerical Methods for Advection–Diffusion Problems, Notes
  on Numerical Fluid Mechanics 45, Vieweg, Braunschweig (1993) 117–138,
  [full text](https://ir.cwi.nl/pub/2269).
- F. Löffler, Staubabscheiden, Thieme, Stuttgart (1988). ISBN 3-13-712201-5. The book was not
  consulted. The numbers of equation (4.7) for all five ranges are printed in Z. Li,
  Fortgeschrittene Methoden zur Beschreibung der Wirbelschicht-Sprühgranulation, dissertation,
  KIT Scientific Publishing, Karlsruhe (2013),
  doi:[10.5445/KSP/1000036117](https://doi.org/10.5445/KSP/1000036117). The roles of $a_\eta$
  and $b_\eta$ agree with Li from $Re_\mathrm{p} = 50$, and below 1 with the correlation of
  Schuch and Löffler (1978) as quoted in
  [lecture slides by M. Sommerfeld](http://www.prague-sum.com/download/2014/Sommerfeld_Lecture4.pdf).
  Between 1 and 50 they are not confirmed: Li's formula would exchange them.
- C. Mundo, M. Sommerfeld, C. Tropea, Droplet-wall collisions: Experimental studies of the
  deformation and breakup process, Int. J. Multiph. Flow 21 (1995) 151–173.
  doi:[10.1016/0301-9322(94)00069-V](https://doi.org/10.1016/0301-9322(94)00069-V).
- R. Radichkov, T. Müller, A. Kienle, S. Heinrich, M. Peglow, L. Mörl, A numerical bifurcation
  analysis of continuous fluidized bed spray granulation with external product classification,
  Chem. Eng. Process. 45 (2006) 826–837.
  doi:[10.1016/j.cep.2006.02.003](https://doi.org/10.1016/j.cep.2006.02.003).
- D. Ramkrishna, Population Balances: Theory and Applications to Particulate Systems in
  Engineering, Academic Press, San Diego (2000).
  doi:[10.1016/B978-0-12-576970-9.X5000-0](https://doi.org/10.1016/B978-0-12-576970-9.X5000-0).
- W. Sutherland, The viscosity of gases and molecular force, Philos. Mag. 36 (1893) 507–531.
  doi:[10.1080/14786449308620508](https://doi.org/10.1080/14786449308620508).
- C. Y. Wen, Y. H. Yu, A generalized method for predicting the minimum fluidization velocity,
  AIChE J. 12 (1966) 610–612.
  doi:[10.1002/aic.690120343](https://doi.org/10.1002/aic.690120343).

Further reading, not consulted for the equations of the model:

- L. Mörl, S. Heinrich, M. Peglow, Fluidized bed spray granulation, in: A. D. Salman, M. J.
  Hounslow, J. P. K. Seville (Eds.), Granulation, Handbook of Powder Technology 11, Elsevier,
  Amsterdam (2007) 21–188.
  doi:[10.1016/S0167-3785(07)80037-6](https://doi.org/10.1016/S0167-3785(07)80037-6).
- D. Kunii, O. Levenspiel, Fluidization Engineering, 2nd ed., Butterworth-Heinemann, Boston
  (1991). doi:[10.1016/C2009-0-24190-0](https://doi.org/10.1016/C2009-0-24190-0).
