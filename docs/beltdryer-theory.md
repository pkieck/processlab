# Theory guide: through-circulation belt dryer

This guide derives the equations of the belt dryer model and describes how they are solved. It
is written for an engineer who wants to understand the model or check it. The
[user guide](beltdryer.md) covers running the program and the case format. The model is
implemented in [model.py](../processlab/beltdryer/model.py), the transfer correlations in
[physics.py](../processlab/beltdryer/physics.py), the properties of humid air in
[gas.py](../processlab/gas.py), the inputs in [case.py](../processlab/beltdryer/case.py), the
heat and cost figures in [economics.py](../processlab/beltdryer/economics.py) and the
sensitivities in [adjoint.py](../processlab/beltdryer/adjoint.py).

All quantities are in SI units, except that temperatures are in °C. Where an absolute
temperature is needed, it is written out as $T+273.15$. Enthalpies are zero for dry air, dry
solids and liquid water at 0 °C. The water content of the solids is expressed as a **water
loading** $X$ in kg water per kg dry solids, that of the air as a humidity $Y$ in kg vapour per
kg dry air. Section 13 lists all symbols.

**Status of the sources.** The equations below are those in the code, and the references name
the work they are attributed to; the equations have not been checked against the text of those
works. The correlations were selected for demonstration, and the default kinetic
constants are illustrative, not measured. The critical loading, the exponent of the drying
curve, the diffusivity and the equilibrium loading must be fitted to drying tests of the product
before absolute results are used.

## Contents

1. [Process and scope](#1-process-and-scope)
2. [Frame of reference](#2-frame-of-reference)
3. [Properties of humid air](#3-properties-of-humid-air)
4. [Bed and particles](#4-bed-and-particles)
5. [Transfer between a particle and the air](#5-transfer-between-a-particle-and-the-air)
6. [Balances of a bed layer](#6-balances-of-a-bed-layer)
7. [Air flow through the bed](#7-air-flow-through-the-bed)
8. [Zones and air network](#8-zones-and-air-network)
9. [Energy balance and cost of the dryer](#9-energy-balance-and-cost-of-the-dryer)
10. [Numerical solution](#10-numerical-solution)
11. [Assumptions and limits of validity](#11-assumptions-and-limits-of-validity)
12. [Verification](#12-verification)
13. [Nomenclature](#13-nomenclature)
14. [References](#14-references)

## 1. Process and scope

In a through-circulation belt dryer, wet particles are spread as a layer on a perforated belt,
which carries them through a row of zones. In each zone, heated air is blown through the layer,
either upward from a plenum below the belt or downward from a hood above it. The air supplies
the heat of evaporation and carries the vapour away. Part of the exhaust may be returned to the
inlet of the same zone or led to another zone, and the rest is vented. Between two belts the
layer may be mixed.

The surface of the particles in a packed bed is large. The air therefore comes close to
equilibrium with wet solids within a short distance, and evaporation is concentrated in a region
that is thinner than the bed. This region moves through the bed in the direction of the air.
Behind it the solids are dry and hot, and ahead of it they are still wet and near the wet-bulb
temperature. The product leaving the belt is a mixture of layers with different histories.
Within each layer, small particles dry faster than large ones. The model resolves both effects.
For a steady operating state it calculates the water loading and temperature of every size class
at every height and position along the belt.

| Resolved | Not resolved |
| --- | --- |
| Water loading and temperature along the belt and over the bed height | Start-up, feed changes, belt stops |
| A particle size distribution, in which every class dries at its own rate | Segregation of sizes in the bed |
| Air temperature and humidity through the bed | Edge bypass, cracks, channels |
| Zones with their own air state, flow direction and exhaust connections | Ducts, dampers, fan curves, leakage |
| Shrinkage, settling of the bed, pressure drop, distribution of the air along a zone | Casing heat loss, fog formation |

The bed is divided into $J$ layers over its height and the solids into $I$ size classes. The
state variables are the water loading $X_{ij}$ (kg/kg dry) and the temperature $T_{ij}$ (°C) of
class $i$ in layer $j$. Both are functions of the position $x$ along the belt.

## 2. Frame of reference

### 2.1 General balances

Consider a volume element of the bed at the position $x$ along the belt and the height $z$,
where $z$ is counted in the direction of the air flow. The bed is uniform across the belt width.
Solids move with the belt velocity $u_\mathrm{B}$ (m/s) in the direction $x$, and dry air
crosses the bed with the flux $G$ (kg dry air/(m² s)) in the direction $z$. Let
$\rho_\mathrm{b}$ be the mass of dry solids per bed volume (kg/m³), $\psi$ the bed voidage,
$\rho_\mathrm{a}$ the mass of dry air per gas volume (kg/m³) and $\dot m_V$ the evaporation rate
per bed volume (kg/(m³ s)). The water balance of the solids is

$$
\frac{\partial (\rho_\mathrm{b} X)}{\partial t}
+ u_\mathrm{B} \frac{\partial (\rho_\mathrm{b} X)}{\partial x} = -\dot m_V
\qquad (2.1)
$$

and that of the air is

$$
\psi \frac{\partial (\rho_\mathrm{a} Y)}{\partial t}
+ \psi u_\mathrm{B} \frac{\partial (\rho_\mathrm{a} Y)}{\partial x}
+ \frac{\partial (G Y)}{\partial z} = \dot m_V .
\qquad (2.2)
$$

The first term of each equation is accumulation, the second is transport with the belt, and the
third term of Eq. (2.2) is transport with the air stream. Dispersion is neglected in both
phases, so solids and air are in plug flow. The energy balances have the same structure, with
the heat exchanged between the phases in addition to the enthalpy of the vapour.

### 2.2 Reduction to a travelling slice

In the steady state the time derivatives vanish. An observer who rides on the belt sees one
vertical slice of the bed, whose age is

$$
t = \frac{x}{u_\mathrm{B}} .
\qquad (2.3)
$$

With $\rho_\mathrm{b}$ constant in a rigid bed, Eq. (2.1) becomes
$\rho_\mathrm{b} \mathrm{d}X/\mathrm{d}t = -\dot m_V$. The steady two-dimensional problem in
length and height is thus an unsteady one-dimensional problem in height. In the remainder of
this guide, $t$ is the time a slice has travelled. For a bed that shrinks, the same balance is
written for a fixed mass of dry solids instead of a fixed volume (Section 4.3).

The first two terms of Eq. (2.2) describe the vapour stored in the voids. They are small if the
air passes the bed much faster than the state of the solids changes. The residence time of the
air is $\psi \rho_\mathrm{a} H/G$ with the bed height $H$ (m). In the first zone of the default
case it is about 0.06 s, while the solids spend 1600 s in the zone. The storage terms are
therefore dropped:

$$
G \frac{\partial Y}{\partial z} = \dot m_V .
\qquad (2.4)
$$

The air is quasi-steady. At every instant it passes the layers in turn and leaves. By the same
argument, the dry air balance gives $\partial G/\partial z = 0$. The dry air flux is constant
over the height, which is why it is used as the flow variable, but it may vary along the belt
(Section 7).

## 3. Properties of humid air

Humid air is treated as an ideal mixture of dry air and water vapour at the constant pressure
$p = 101325$ Pa. The pressure drop of the bed, some hundred pascals, does not enter the
properties. The model uses the following constants.

| Symbol | Meaning | Value |
| --- | --- | --- |
| $c_\mathrm{a}$ | heat capacity of dry air | 1005 J/(kg K) |
| $c_\mathrm{v}$ | heat capacity of water vapour | 1860 J/(kg K) |
| $c_\mathrm{l}$ | heat capacity of liquid water | 4180 J/(kg K) |
| $\Delta h_0$ | latent heat of water at 0 °C | $2.5 \times 10^6$ J/kg |
| $R_\mathrm{a}$ | gas constant of dry air | 287.05 J/(kg K) |
| $g$ | gravitational acceleration | 9.81 m/s² |
| $\mathrm{Pr}$ | Prandtl number | 0.7 |
| $\mathrm{Sc}$ | Schmidt number of vapour in air | 0.6 |

The ideal gas law, with the ratio 0.622 of the molar masses of water and dry air, gives the
density of humid air (kg/m³) as mass of air and vapour per volume:

$$
\rho(T_\mathrm{g}, Y) = \frac{p (1+Y)}{R_\mathrm{a} (T_\mathrm{g}+273.15) (1+Y/0.622)} .
\qquad (3.1)
$$

Its specific enthalpy per kilogram of dry air (J/kg) is the sum of the sensible heat of air and
vapour and the latent heat of the vapour:

$$
h(T_\mathrm{g}, Y) = (c_\mathrm{a} + c_\mathrm{v} Y) T_\mathrm{g} + \Delta h_0 Y .
\qquad (3.2)
$$

Vapour at the temperature $T$ has the enthalpy $\Delta h_0 + c_\mathrm{v} T$ and liquid water
$c_\mathrm{l} T$. The latent heat at $T$ is their difference,

$$
\Delta h_\mathrm{v}(T) = \Delta h_0 + (c_\mathrm{v} - c_\mathrm{l}) T .
\qquad (3.3)
$$

The saturation pressure of water (Pa) follows from the Antoine equation, with constants for a
pressure in mm Hg and the conversion factor 133.322 Pa/mm Hg:

$$
p_\mathrm{sat}(T) = 133.322 \cdot 10^{ 8.07131 - 1730.63/(233.426 + T)} .
\qquad (3.4)
$$

These constants are customarily used between 1 and 100 °C. The humidity of air in equilibrium
with a free water surface is

$$
Y_\mathrm{sat}(T) = 0.622 \frac{p_\mathrm{s}}{p - p_\mathrm{s}},
\qquad p_\mathrm{s} = \min (p_\mathrm{sat}(T), 0.999 p) .
\qquad (3.5)
$$

The bound at 0.999 atm keeps the humidity finite when dry solids become hotter than the boiling
point. The relative humidity follows from the partial pressure of the vapour:

$$
\varphi(T_\mathrm{g}, Y) = \frac{Y}{0.622+Y} \frac{p}{p_\mathrm{sat}(T_\mathrm{g})} .
\qquad (3.6)
$$

The dynamic viscosity (Pa s) is that of dry air by Sutherland's law (Sutherland 1893):

$$
\mu(T_\mathrm{g}) = 1.716 \times 10^{-5} \left( \frac{T_\mathrm{g}+273.15}{273} \right)^{3/2}
\frac{273+111}{T_\mathrm{g}+273.15+111} .
\qquad (3.7)
$$

The Prandtl and Schmidt numbers are constant. They relate the thermal conductivity $\lambda$
(W/(m K)) and the diffusivity $D_\mathrm{v}$ (m²/s) of vapour in air to the viscosity:

$$
\mathrm{Pr} = \frac{c_\mathrm{a} \mu}{\lambda}
\quad \Rightarrow \quad \lambda = \frac{c_\mathrm{a} \mu}{\mathrm{Pr}},
\qquad
\mathrm{Sc} = \frac{\mu}{\rho D_\mathrm{v}}
\quad \Rightarrow \quad \rho D_\mathrm{v} = \frac{\mu}{\mathrm{Sc}} .
\qquad (3.8)
$$

## 4. Bed and particles

### 4.1 Bed height

The dry solids rate $\dot M_\mathrm{s}$ (kg/s) follows from the wet feed rate
$\dot M_\mathrm{F}$ (kg/s) and the feed loading $X_0$ as
$\dot M_\mathrm{s} = \dot M_\mathrm{F}/(1+X_0)$. Let $\rho_\mathrm{p}$ (kg/m³) be the mass of
dry solids per volume of a particle at the feed loading. A bed with voidage $\psi$ then holds
the dry mass

$$
\rho_\mathrm{b} = \rho_\mathrm{p} (1-\psi)
\qquad (4.1)
$$

per volume. The dry solids passing a cross-section of the belt are
$\dot M_\mathrm{s} = \rho_\mathrm{b} H W u_\mathrm{B}$ with the belt width $W$ (m). The bed
height at the feed end is therefore

$$
H = \frac{\dot M_\mathrm{s}}{\rho_\mathrm{p} (1-\psi) W u_\mathrm{B}} .
\qquad (4.2)
$$

It is a result, not an input. In the default case a wet feed of 3000 kg/h with $X_0 = 1$ on a
belt 2 m wide moving at 0.15 m/min gives $H = 116$ mm. Cases with a bed height outside 5 to 1000
mm are rejected.

### 4.2 Size classes

The particle size distribution is a distribution of mass. Let $Q_3(d)$ be the mass share of
particles finer than the diameter $d$. The log-normal distribution has the median $d_{50}$ and
the geometric standard deviation $\sigma_\mathrm{g}$,

$$
Q_3(d) = \Phi_\mathrm{N} \left( \frac{\ln (d/d_{50})}{\ln \sigma_\mathrm{g}} \right),
\qquad (4.3)
$$

where $\Phi_\mathrm{N}$ is the cumulative standard normal distribution. The distribution of
Rosin, Rammler, Sperling and Bennett (RRSB; Rosin and Rammler 1933) has the characteristic size
$d'$, below which 63.2 % of the mass lies, and the exponent $n_\mathrm{R}$:

$$
Q_3(d) = 1 - \exp \left[ - \left( d/d' \right)^{n_\mathrm{R}} \right] .
\qquad (4.4)
$$

Both are cut at 0.5 % and 99.5 % passing. The range between is divided into $I$ intervals of
equal width in $\ln d$ with the edges $d_{i-1/2}$ and $d_{i+1/2}$. Each class is represented by
its geometric mean diameter and receives the mass share of its interval, normalized to a sum of
one:

$$
d_{i,0} = \sqrt{d_{i-1/2} d_{i+1/2}},
\qquad
w_i = \frac{Q_3(d_{i+1/2}) - Q_3(d_{i-1/2})}{0.99} .
\qquad (4.5)
$$

With a single class, all particles have the diameter $d_{50}$ or $d'$. Alternatively, a sieve
table gives pairs of diameter and mass share, and each row with a positive share is one class.

The classes are evenly mixed over the bed height, so every layer holds class $i$ with the same
share $w_i$. One layer has $1/J$ of the bed's solids. Per unit of belt area it contains the dry
mass $m_i$ (kg/m²) of class $i$,

$$
m_i = \rho_\mathrm{p} (1-\psi) \frac{H}{J} w_i .
\qquad (4.6)
$$

A sphere has the surface-to-volume ratio $6/d$, and the particle volume of the class is
$m_i/\rho_\mathrm{p}$. The surface of the class per belt area (m²/m²) at the feed loading is
therefore

$$
A_{i,0} = \frac{6 m_i}{\rho_\mathrm{p} d_{i,0}} .
\qquad (4.7)
$$

### 4.3 Shrinkage

Many products shrink as they lose water. The model assumes that the volume of a particle falls
linearly with its water loading. A particle that dries from the feed loading $X_0$ to zero loses
the share $s$ of its volume. The ratio of the current volume to that at the feed loading is

$$
\nu_i = 1 - s \left( 1 - \frac{X_i}{X_0} \right),
\qquad 0 \le \frac{X_i}{X_0} \le 1.5 .
\qquad (4.8)
$$

The ratio $X_i/X_0$ is limited to the stated range, so that particles which take up condensate
swell by a bounded amount. The number of particles and their dry mass do not change. For
geometrically similar shrinkage of a sphere,

$$
d_i = d_{i,0} \nu_i^{1/3},
\qquad
A_i = A_{i,0} \nu_i^{2/3} .
\qquad (4.9)
$$

The voidage is taken as constant. A layer then settles in proportion to the volume of its
particles, and its height is

$$
H_j = \frac{H}{J} \sum_i w_i \nu_{ij} .
\qquad (4.10)
$$

With the default $s = 0$ the particles are rigid and all these ratios are one.

## 5. Transfer between a particle and the air

### 5.1 Dimensionless groups

The transfer coefficients of a particle depend on the flow around it. The superficial velocity
$u$ (m/s) is the volume flow of humid air per area of the empty belt. It is related to the dry
air flux by the density of the humid air:

$$
u = \frac{G (1+Y)}{\rho} .
\qquad (5.1)
$$

The characteristic length is the particle diameter $d_i$. The Reynolds number formed with the
superficial velocity is

$$
\mathrm{Re}_i = \frac{\rho u d_i}{\mu} = \frac{G (1+Y) d_i}{\mu} .
\qquad (5.2)
$$

The mean velocity in the voids is higher by the factor $1/\psi$. The Reynolds number of the
transfer correlation uses this interstitial velocity:

$$
\mathrm{Re}_{\psi,i} = \frac{\mathrm{Re}_i}{\psi} .
\qquad (5.3)
$$

The heat transfer coefficient $\alpha_i$ (W/(m² K)) and the mass transfer coefficient $\beta_i$
(m/s) are expressed by the Nusselt and Sherwood numbers,

$$
\mathrm{Nu}_i = \frac{\alpha_i d_i}{\lambda},
\qquad
\mathrm{Sh}_i = \frac{\beta_i d_i}{D_\mathrm{v}} .
\qquad (5.4)
$$

All gas properties are evaluated at the temperature and humidity of the air entering the layer.

### 5.2 Correlation for the packed bed

Gnielinski (1980) calculates the transfer in a packed bed from that of a single sphere in the
interstitial flow. The single sphere combines the limit of pure conduction or diffusion,
$\mathrm{Nu} = 2$, with a laminar and a turbulent boundary layer contribution:

$$
\mathrm{Nu}_\mathrm{lam} = 0.664 \mathrm{Re}_\psi^{1/2} \mathrm{Pr}^{1/3},
\qquad (5.5)
$$

$$
\mathrm{Nu}_\mathrm{turb} = \frac{0.037 \mathrm{Re}_\psi^{0.8} \mathrm{Pr}}
{1 + 2.443 \mathrm{Re}_\psi^{-0.1} \left( \mathrm{Pr}^{2/3} - 1 \right)} .
\qquad (5.6)
$$

The arrangement of the spheres in the bed enters as a factor that depends on the voidage:

$$
\mathrm{Nu} = \left[ 1 + 1.5 (1-\psi) \right]
\left( 2 + \sqrt{\mathrm{Nu}_\mathrm{lam}^2 + \mathrm{Nu}_\mathrm{turb}^2} \right) .
\qquad (5.7)
$$

By the analogy of heat and mass transfer, the Sherwood number follows from the same equations
with $\mathrm{Sc}$ in place of $\mathrm{Pr}$. The correlation is implemented in
`packed_transfer` in physics.py. Every class has its own diameter and therefore its own
coefficients. The range of validity given by the source is not stated here, and the program does
not check it. For orientation, a particle of 4 mm in air of 140 °C with $Y = 0.008$ at 0.8 m/s
has $\mathrm{Re} = 116$, or 291 with the interstitial velocity, $\mathrm{Nu} = 24.0$,
$\mathrm{Sh} = 23.1$ and $\alpha = 201$ W/(m² K) in a bed with $\psi = 0.4$.

### 5.3 Heat flow

The heat flow from the air to class $i$ per belt area (W/m²) is
$\dot q_i = \alpha_i A_i (T_\mathrm{g} - T_i)$. With Eqs. (3.8) and (5.4) the product of
coefficient and surface becomes the heat conductance $U_i$ (W/(m² K), per belt area):

$$
U_i = \mathrm{Nu}_i \frac{c_\mathrm{a} \mu}{\mathrm{Pr}} \frac{A_i}{d_i} .
\qquad (5.8)
$$

The effect of the vapour stream on the heat transfer coefficient is not included.

### 5.4 Evaporation from a wet surface

At a wet surface, vapour leaves but no air enters. The net flow away from the surface carries
vapour with it in addition to diffusion. Film theory (see Bird, Stewart and Lightfoot 2002)
accounts for this Stefan flow. For a mass transfer coefficient $\beta$ valid at vanishing
transfer rate, the evaporation flux (kg/(m² s)) from a surface with the vapour mass fraction
$y_\mathrm{s}$ into air with the mass fraction $y$ is

$$
\dot n = \beta \rho \ln (1+B),
\qquad
B = \frac{y_\mathrm{s} - y}{1 - y_\mathrm{s}} .
\qquad (5.9)
$$

The mass fraction is $y = Y/(1+Y)$. Hence $1-y_\mathrm{s} = 1/(1+Y_\mathrm{sat})$, and
$y_\mathrm{s}-y = (Y_\mathrm{sat}-Y)/[(1+Y_\mathrm{sat})(1+Y)]$. The driving force expressed in
humidities is

$$
B = \frac{Y_\mathrm{sat}(T_i) - Y}{1+Y} .
\qquad (5.10)
$$

To obtain a rate that is linear in the humidity difference, the logarithm is written as the
product of $B$ and the correction factor $\ln(1+B)/B$, which tends to one for small rates:

$$
\dot n = \beta \rho \frac{\ln (1+B)}{B} \frac{Y_\mathrm{sat}(T_i) - Y}{1+Y} .
\qquad (5.11)
$$

Multiplying by the surface and replacing $\beta \rho$ by $\mathrm{Sh} \mu/(\mathrm{Sc} d)$ from
Eqs. (3.8) and (5.4) gives the vapour conductance $K_i$ of class $i$ per belt area (kg/(m² s)
per unit of humidity difference):

$$
K_i = \mathrm{Sh}_i \frac{\mu}{\mathrm{Sc}} \frac{A_i}{d_i} \frac{\ln (1+B_i)}{B_i}
\frac{1}{1+Y_\mathrm{in}} .
\qquad (5.12)
$$

The correction uses the humidity $Y_\mathrm{in}$ of the air entering the layer, so that $K_i$ is
constant within the layer. For $\lvert B_i \rvert \lt 10^{-6}$ the factor is set to one.

### 5.5 Drying curve

As long as the surface of a particle is wet, its evaporation is controlled by the gas film. This
is the constant-rate period. When the water loading falls below the critical loading
$X_\mathrm{cr}$, water no longer reaches the surface fast enough, and the rate falls. It becomes
zero at the equilibrium loading $X_\mathrm{eq}$, which the solids retain. Van Meel (1958)
described this behaviour by a normalized curve: the ratio $f$ of the actual rate to the rate of
a free water surface in the same air is taken as a function of the normalized loading $\eta$
alone. Here

$$
\eta_i = \min \left( \frac{\max (X_i - X_\mathrm{eq}, 0)}{X_\mathrm{cr} - X_\mathrm{eq}}, 1 \right) .
\qquad (5.13)
$$

The curve used is a power law with the exponent $n$. For $f = \eta^n$ and $n = 1$ the rate falls
linearly below the critical loading. The model uses this power law with a small modification
near equilibrium:

$$
f_\mathrm{c}(\eta) = \left[ \frac{(1+\delta) \eta^2}{\eta + \delta} \right]^n,
\qquad \delta = 0.02 .
\qquad (5.14)
$$

The expression in brackets can be written as $\eta - \delta \eta (1-\eta)/(\eta+\delta)$. It
equals $\eta$ at both ends, $\eta = 0$ and $\eta = 1$, and lies at most 0.015 below it in
between, at $\eta \approx 0.12$. Close to $\eta = 0$ it behaves as $51 \eta^2$ instead of
$\eta$. For $n \gt 0.5$ the slope of the curve is then continuous where drying stops, which the
time integration and the sensitivities need. At the smallest admissible exponent, $n = 0.5$, a
finite change of slope remains. At the critical loading the slope changes abruptly for every
$n$, as in the unmodified curve.

The equilibrium loading is one constant for all sizes and air states. The model has no sorption
isotherm. In hot, dry air an isotherm gives values near zero, so it would mainly shift the
loading at which the product levels off. The program limits $X_\mathrm{eq}$ to 90 % of
$X_\mathrm{cr}$, so that Eq. (5.13) always has a positive denominator. At or below equilibrium
$f = 0$, so solids there neither lose nor take up water.

### 5.6 Diffusion inside the particle

A normalized curve with one critical loading does not contain the particle size. In large
particles, however, water may be held back by diffusion from the core to the surface. The model
offers an upper bound for this case, based on a linear driving force (Glueckauf 1955). The
result can be obtained as follows.

Let water with the local loading $X(r)$ diffuse with the constant diffusivity $D$ (m²/s) in a
sphere of radius $R$. After an initial period the profile is approximately a parabola,
$X(r) = a_0 + a_2 r^2$. Its volume mean is $\bar X = a_0 + \tfrac{3}{5} a_2 R^2$, and its value
at the surface is $X_\mathrm{s} = a_0 + a_2 R^2$. The difference between them is
$X_\mathrm{s} - \bar X = \tfrac{2}{5} a_2 R^2$. The gradient at the surface is $2 a_2 R$, and a
sphere has the surface $3/R$ per volume. The balance of the sphere is therefore

$$
\frac{\mathrm{d} \bar X}{\mathrm{d} t} = \frac{3}{R} D \cdot 2 a_2 R
= \frac{15 D}{R^2} (X_\mathrm{s} - \bar X) = \frac{60 D}{d^2} (X_\mathrm{s} - \bar X) .
\qquad (5.15)
$$

The highest rate results when the surface is at equilibrium, $X_\mathrm{s} = X_\mathrm{eq}$. For
class $i$ with the dry mass $m_i$ it is

$$
\dot m_{\mathrm{D},i} = \frac{60 D}{d_i^2} \max (X_i - X_\mathrm{eq}, 0) m_i .
\qquad (5.16)
$$

For comparison, the slowest term of the exact series solution for a sphere with constant surface
loading decays with the constant $4 \pi^2 D/d^2 \approx 39.5 D/d^2$. The linear driving force is
thus about 1.5 times too fast at long times, while at very short times it is too slow. A
diffusivity fitted with this model is an effective value and belongs to Eq. (5.16).

The bound acts through the drying curve. The rate of the free water surface is estimated with
the air entering the layer, and the factor $f$ is limited to the ratio of the two rates:

$$
f_i = \min \left( f_\mathrm{c}(\eta_i),
\frac{\dot m_{\mathrm{D},i}}
{K_i \max \left[ Y_\mathrm{sat}(T_i) - Y_\mathrm{in}, 0.1 Y_\mathrm{sat}(T_i) \right]} \right) .
\qquad (5.17)
$$

The lower limit of $0.1 Y_\mathrm{sat}$ keeps the ratio finite in nearly saturated air. For
$D = 0$, the default, Eq. (5.17) is not applied and $f_i = f_\mathrm{c}(\eta_i)$.

### 5.7 Rate equation and effect of size

The evaporation of class $i$ per belt area (kg/(m² s)) is the rate of a free water surface times
the factor $f_i$:

$$
\dot m_i = K_i f_i \left[ Y_\mathrm{sat}(T_i) - \bar Y \right] .
\qquad (5.18)
$$

Here $\bar Y$ is the mean humidity of the air in the layer, derived in Section 6.1. Where it is
not below $Y_\mathrm{in}$, Eq. (5.17) ensures that $\dot m_i$ does not exceed
$\dot m_{\mathrm{D},i}$. The driving force uses the saturation humidity over free water, so
neither a lowering of the vapour pressure nor a heat of sorption is considered.

If cold solids meet humid air, the driving force in Eq. (5.18) is negative and vapour condenses.
The same factor $f_i$ applies. Wet solids take up condensate at the full rate of the gas film,
while solids at equilibrium take up none.

The size of a particle acts through several terms. Without the diffusion bound, the evaporation
per dry mass is proportional to $K_i/m_i \propto \mathrm{Sh}/d_i^2$, where one power of the
diameter stems from the surface per mass and one from the transfer coefficient. Since
$\mathrm{Sh}$ increases with the diameter, the drying time grows less than quadratically. For
particles of 1 to 8 mm drying from $X = 1$ to 0.1 in air of 120 °C at $G = 0.67$ kg/(m² s), the
model gives a drying time proportional to about $d^{1.6}$, which is three times as long for
twice the diameter. When the diffusion bound controls, the rate per dry mass is proportional to
$1/d_i^2$ and the drying time grows with the square of the diameter.

## 6. Balances of a bed layer

### 6.1 Humidity of the air

The control volume is one layer of the bed per unit of belt area. All classes of the layer are
surrounded by the same air, and each class has a uniform state over the height of the layer. Let
$\xi$ run from 0 at the air inlet of the layer to 1 at its outlet. The surface of each class is
spread evenly along $\xi$. The balance (2.4) then reads

$$
G \frac{\mathrm{d} Y}{\mathrm{d} \xi}
= \sum_i K_i f_i \left[ Y_\mathrm{sat}(T_i) - Y \right] .
\qquad (6.1)
$$

The sum vanishes at the humidity

$$
Y^\ast = \frac{\sum_i K_i f_i Y_\mathrm{sat}(T_i)}{\sum_i K_i f_i},
\qquad (6.2)
$$

at which evaporation from the warmer classes and condensation on the colder ones would balance.
With the number of transfer units

$$
N_Y = \frac{1}{G} \sum_i K_i f_i,
\qquad (6.3)
$$

Eq. (6.1) becomes $\mathrm{d}Y/\mathrm{d}\xi = N_Y (Y^\ast - Y)$. At a given instant its
coefficients are constant, and the solution is an exponential approach to $Y^\ast$:

$$
Y(\xi) = Y^\ast + (Y_\mathrm{in} - Y^\ast) \mathrm{e}^{-N_Y \xi} .
\qquad (6.4)
$$

The rate of each class is linear in $Y$. Its mean over the layer therefore follows from the mean
humidity,

$$
\bar Y = \int_0^1 Y \mathrm{d}\xi
= Y^\ast + (Y_\mathrm{in} - Y^\ast) \frac{1 - \mathrm{e}^{-N_Y}}{N_Y},
\qquad (6.5)
$$

which is the value used in Eq. (5.18). The humidity leaving the layer is obtained from the
balance

$$
Y_\mathrm{out} = Y_\mathrm{in} + \frac{1}{G} \sum_i \dot m_i .
\qquad (6.6)
$$

Inserting Eqs. (5.18) and (6.5) shows that this agrees with Eq. (6.4) at $\xi = 1$:
$\sum_i \dot m_i/G = N_Y (Y^\ast - \bar Y) = (Y^\ast - Y_\mathrm{in})(1 - \mathrm{e}^{-N_Y})$.
The water lost by the classes is thus exactly the water taken up by the air, for any thickness
of the layer. The outlet humidity also remains between $Y_\mathrm{in}$ and $Y^\ast$, even if the
layer holds many transfer units.

### 6.2 Temperature of the air

Heat transfer is treated in the same way. For the profile inside the layer, only the sensible
heat exchanged with the particles is considered, with the heat capacity of the entering air:

$$
G (c_\mathrm{a} + c_\mathrm{v} Y_\mathrm{in}) \frac{\mathrm{d} T_\mathrm{g}}{\mathrm{d} \xi}
= \sum_i U_i (T_i - T_\mathrm{g}) .
\qquad (6.7)
$$

With

$$
T_\mathrm{g}^\ast = \frac{\sum_i U_i T_i}{\sum_i U_i},
\qquad
N_T = \frac{\sum_i U_i}{G (c_\mathrm{a} + c_\mathrm{v} Y_\mathrm{in})}
\qquad (6.8)
$$

the mean air temperature of the layer and the heat flow to class $i$ (W/m²) are

$$
\bar T_\mathrm{g} = T_\mathrm{g}^\ast + (T_\mathrm{g,in} - T_\mathrm{g}^\ast)
\frac{1 - \mathrm{e}^{-N_T}}{N_T},
\qquad
\dot q_i = U_i (\bar T_\mathrm{g} - T_i) .
\qquad (6.9)
$$

Particles exchange heat with each other only through the air. Conduction at the contact points
and radiation are neglected.

The air leaving the layer is not calculated from the exponential profile but from the enthalpy
balance of the layer. The air gives off the heat $\dot q_i$ and receives vapour at the
temperature of the surface, with the enthalpy $\Delta h_0 + c_\mathrm{v} T_i$ per kilogram:

$$
h_\mathrm{out} = h(T_\mathrm{g,in}, Y_\mathrm{in}) + \frac{1}{G} \sum_i
\left[ \dot m_i (\Delta h_0 + c_\mathrm{v} T_i) - \dot q_i \right] .
\qquad (6.10)
$$

Solving Eq. (3.2) for the temperature gives

$$
T_\mathrm{g,out} = \frac{h_\mathrm{out} - \Delta h_0 Y_\mathrm{out}}
{c_\mathrm{a} + c_\mathrm{v} Y_\mathrm{out}} .
\qquad (6.11)
$$

This includes the heat that the vapour takes up when it mixes with the hotter air, which Eq.
(6.7) leaves out. The energy balance of the layer is closed regardless of this simplification.

### 6.3 Water and energy balances of the solids

The dry mass $m_i$ of a class in the layer is constant. Its water balance is

$$
m_i \frac{\mathrm{d} X_i}{\mathrm{d} t} = -\dot m_i .
\qquad (6.12)
$$

The temperature inside a particle is assumed to be uniform. The enthalpy of the class per belt
area is $m_i (c_\mathrm{s} + c_\mathrm{l} X_i) T_i$ with the heat capacity $c_\mathrm{s}$ (J/(kg
K)) of the dry solids. It rises by the heat received from the air and falls by the enthalpy of
the vapour that leaves:

$$
\frac{\mathrm{d}}{\mathrm{d} t} \left[ m_i (c_\mathrm{s} + c_\mathrm{l} X_i) T_i \right]
= \dot q_i - \dot m_i (\Delta h_0 + c_\mathrm{v} T_i) .
\qquad (6.13)
$$

Differentiating the product and inserting Eq. (6.12) gives $-\dot m_i c_\mathrm{l} T_i$ on the
left-hand side. Moved to the right, it combines with the enthalpy of the vapour to the latent
heat of Eq. (3.3), and the temperature equation is

$$
m_i (c_\mathrm{s} + c_\mathrm{l} X_i) \frac{\mathrm{d} T_i}{\mathrm{d} t}
= \dot q_i - \dot m_i \Delta h_\mathrm{v}(T_i) .
\qquad (6.14)
$$

Equations (6.12) and (6.14) for all classes, with the rates (5.18) and (6.9), are the
differential equations of the model. They are implemented in `Belt.exchange` in model.py. Adding
Eq. (6.13) over the classes and comparing it with Eq. (6.10) shows that the enthalpy lost by the
solids is the enthalpy gained by the air.

### 6.4 Wet-bulb temperature

A limiting case shows how the equations work together. Consider wet particles, $f = 1$, in so
much air that its state does not change in the layer. According to Eq. (6.14) their temperature
becomes steady when the heat from the air just covers the evaporation,

$$
U_i (T_\mathrm{g} - T_\mathrm{wb})
= K_i \left[ Y_\mathrm{sat}(T_\mathrm{wb}) - Y \right] \Delta h_\mathrm{v}(T_\mathrm{wb}) .
\qquad (6.15)
$$

This defines the wet-bulb temperature $T_\mathrm{wb}$. The surface of the particle cancels, and
only the ratio of the conductances remains. From Eqs. (5.8) and (5.12),

$$
\frac{U_i}{K_i} = c_\mathrm{a} \frac{\mathrm{Sc}}{\mathrm{Pr}} \frac{\mathrm{Nu}_i}{\mathrm{Sh}_i}
(1+Y) \frac{B_i}{\ln (1+B_i)} .
\qquad (6.16)
$$

The ratio $\mathrm{Sc}/\mathrm{Pr} = 0.86$ is the Lewis number of the model. For air of 140 °C,
0.8 m/s and particles of 4 mm, Eq. (6.15) gives $T_\mathrm{wb} = 39$ °C at $Y = 0.008$ and 48 °C
at $Y = 0.043$, the inlet humidity of the first zone in the default case. When a particle falls
below its critical loading, $\dot m_i$ decreases, the heat flow exceeds the heat of evaporation,
and its temperature rises towards that of the air.

### 6.5 Drying front

The number of transfer units shows how far the air penetrates a wet bed. In the default case,
the whole wet bed holds about 45 transfer units for vapour in air at 140 °C with $Y = 0.043$,
without the Stefan correction. The air therefore becomes saturated after a small part of the bed
height. The wet layers further downstream lie in saturated air. They stay at its adiabatic
saturation temperature, about 1 K above the wet-bulb temperature of Section 6.4, and hardly dry
until the front reaches them. At the end of the first zone of the default case, the three layers
next to the belt have reached 140 °C, whereas the upper six of the ten layers are still between
49 and 52 °C. The direction of the air is reversed in the second zone, which dries the bed from
the other side.

## 7. Air flow through the bed

### 7.1 Pressure drop of a layer

The pressure gradient in a packed bed has a viscous part, proportional to the velocity, and an
inertial part, proportional to its square. Ergun (1952) combined them with the constants 150 and
1.75:

$$
\frac{\Delta p}{H} = 150 \frac{\mu (1-\psi)^2}{\psi^3 d_{32}^2} u
+ 1.75 \frac{\rho (1-\psi)}{\psi^3 d_{32}} u^2 .
\qquad (7.1)
$$

For a size distribution the characteristic length is the Sauter diameter $d_{32}$, the diameter
of spheres with the same surface per volume as the mixture. The volume of class $i$ is
proportional to $w_i \nu_i$, since all classes have the same density at the feed loading. Hence

$$
d_{32} = \frac{\sum_i w_i \nu_i}{\sum_i w_i \nu_i / d_i} .
\qquad (7.2)
$$

The ratio of the inertial to the viscous part is $1.75 \mathrm{Re}/[150 (1-\psi)]$, with
$\mathrm{Re}$ formed with $d_{32}$. For 4 mm particles under the conditions of Section 5.2 it is
2.3, so both parts matter.

Substituting the dry air flux for the velocity by Eq. (5.1) gives the pressure drop of layer $j$
as a quadratic function of $G$ (Pa, with $G$ in kg/(m² s)):

$$
\Delta p_j = a_j G + b_j G^2,
\qquad (7.3)
$$

$$
a_j = 150 \frac{\mu (1-\psi)^2}{\psi^3 d_{32,j}^2} \frac{1+Y}{\rho} H_j,
\qquad
b_j = 1.75 \frac{1-\psi}{\psi^3 d_{32,j}} \frac{(1+Y)^2}{\rho} H_j .
\qquad (7.4)
$$

The properties are those at the arithmetic mean of the air states entering and leaving the
layer. The layer height $H_j$ and the Sauter diameter follow the shrinking particles by Eqs.
(4.10) and (7.2). The coefficients are calculated in `Belt.resistance` in model.py.

### 7.2 Belt and total pressure difference

The perforated belt adds a loss, expressed in velocity heads of the air crossing it by the loss
coefficient $\zeta$, 200 by default:

$$
\Delta p_\mathrm{B} = \zeta \frac{\rho u^2}{2} = \frac{\zeta}{2} \frac{(1+Y)^2}{\rho} G^2 .
\qquad (7.5)
$$

Upward air crosses the belt before the bed, with its inlet state. Downward air crosses it after
the bed, with the state in which it leaves the last layer. The pressure difference between
plenum and hood is the sum over bed and belt:

$$
\Delta p = \sum_j \left( a_j G + b_j G^2 \right) + \Delta p_\mathrm{B} = a G + b G^2 ,
\qquad (7.6)
$$

where $a = \sum_j a_j$, and $b$ is the sum of all $b_j$ plus the coefficient of the belt.

### 7.3 Distribution along a zone

The plenum below the belt and the hood above it are each assumed to be at uniform pressure.
Every position along the zone then has the same pressure difference $\Delta p$, but the
resistance changes with the state of the bed. The air favours places with low resistance.
Solving Eq. (7.6) for the positive root gives the local flux

$$
G(x) = \frac{2 \Delta p}{a(x) + \sqrt{a(x)^2 + 4 b(x) \Delta p}} .
\qquad (7.7)
$$

The pressure difference is determined by the air flow of the zone. The input $u_{\mathrm{set}}$
(m/s) is the mean superficial velocity at the inlet state of the air. With the zone length $L$
(m) it fixes the mean dry air flux,

$$
\frac{1}{L} \int_0^L G \mathrm{d}x = G_\mathrm{set}
= u_\mathrm{set} \frac{\rho(T_\mathrm{g,in}, Y_\mathrm{in})}{1 + Y_\mathrm{in}} .
\qquad (7.8)
$$

Three effects shift the air along a zone. First, cold air is denser and less viscous than hot
air. Both lower the coefficients in Eq. (7.4), so the wet feed end, where most of the bed is
near the wet-bulb temperature, passes more air than the hot dry end. Second, a bed that has
settled resists less. If all classes have shrunk to the relative volume $\nu$, the height is
proportional to $\nu$ and the diameter to $\nu^{1/3}$. The coefficients of Eq. (7.4) then change
with $\nu^{1/3}$ and $\nu^{2/3}$: the lower height outweighs the smaller particles. Third, the
belt has nearly the same resistance everywhere. A high belt loss therefore evens out the flow.

### 7.4 Fan power and lifting of the bed

The ideal power (W) that moves the air through bed and belt of a zone is the pressure difference
times the volume flow at inlet conditions:

$$
P_\mathrm{B} = \Delta p u_\mathrm{set} L W .
\qquad (7.9)
$$

Upward air exerts a force on the bed. The bed would be lifted if its pressure drop exceeded its
weight per area,

$$
\sum_j \left( a_j G + b_j G^2 \right) \gt g \rho_\mathrm{p} (1-\psi) H (1 + \bar X),
\qquad (7.10)
$$

where $\bar X$ is the mean loading of the bed at that position. The model checks this at every
reported station and raises a warning. It does not describe a lifted bed.

## 8. Zones and air network

### 8.1 Balance of a zone

A zone $k$ has a length $L_k$, an air inlet temperature $T_{\mathrm{in},k}$, an air velocity and
a flow direction. All air entering the zone has the same state. The dry air flow (kg/s) of the
zone is $\dot M_{\mathrm{a},k} = \bar G_k L_k W$ with the mean flux $\bar G_k$.

Let $\bar X$ be the water loading of the bed averaged over classes and layers, and
$\bar h_\mathrm{s}$ (J/kg dry) its mean enthalpy,

$$
\bar X = \frac{1}{J} \sum_{i,j} w_i X_{ij},
\qquad
\bar h_\mathrm{s} = \frac{1}{J} \sum_{i,j} w_i (c_\mathrm{s} + c_\mathrm{l} X_{ij}) T_{ij} .
\qquad (8.1)
$$

The evaporation of the zone (kg/s) is the water lost by the solids between its inlet and its
outlet:

$$
E_k = \dot M_\mathrm{s} (\bar X_{\mathrm{in},k} - \bar X_{\mathrm{out},k}) .
\qquad (8.2)
$$

The exhaust is assumed to be fully mixed. The water and enthalpy balances of the zone give its
state,

$$
Y_{\mathrm{ex},k} = Y_k + \frac{E_k}{\dot M_{\mathrm{a},k}},
\qquad (8.3)
$$

$$
h_{\mathrm{ex},k} = h(T_{\mathrm{in},k}, Y_k)
+ \frac{\dot M_\mathrm{s}}{\dot M_{\mathrm{a},k}}
(\bar h_{\mathrm{s,in},k} - \bar h_{\mathrm{s,out},k}),
\qquad (8.4)
$$

where $Y_k$ is the inlet humidity of the zone. The exhaust is thus calculated from what the
solids lost, not by integrating the local exhaust along the zone.

### 8.2 Transfer between belts

A zone may be marked as following a transfer between two belts. The bed is then mixed over its
height on entry, class by class. Since every layer holds the same dry mass of a class,
conservation of water and enthalpy gives the mixed state

$$
X_i^{\mathrm{mix}} = \frac{1}{J} \sum_j X_{ij},
\qquad
T_i^{\mathrm{mix}} = \frac{\sum_j (c_\mathrm{s} + c_\mathrm{l} X_{ij}) T_{ij}}
{\sum_j (c_\mathrm{s} + c_\mathrm{l} X_{ij})} .
\qquad (8.5)
$$

Without a transfer, the solids enter a zone in the state in which they left the one before.

### 8.3 Mixing of the supply air

The inlet air of zone $k$ is mixed from three sources: the share $r_k$ of recirculated air from
its own exhaust, shares taken from the exhaust of other zones, and fresh air for the rest. The
shares refer to the dry inlet air of the receiving zone. They are collected in the matrix
$\mathbf{S}$, whose element $S_{kl}$ is the share of the inlet air of zone $k$ that comes from
the exhaust of zone $l$, with $S_{kk} = r_k$. A heater then brings the mixture to
$T_{\mathrm{in},k}$ without changing its humidity. The water balance of the mixing point is

$$
Y_k = \left( 1 - \sum_l S_{kl} \right) Y_\mathrm{amb}
+ \sum_l S_{kl} \left( Y_l + \frac{E_l}{\dot M_{\mathrm{a},l}} \right) .
\qquad (8.6)
$$

With the vectors $\mathbf{Y}$ of the inlet humidities and $\mathbf{e}$ of the humidity increases
$E_l/\dot M_{\mathrm{a},l}$, the equations of all zones form the linear system

$$
(\mathbf{I} - \mathbf{S}) \mathbf{Y}
= (\mathbf{1} - \mathbf{S} \mathbf{1}) Y_\mathrm{amb} + \mathbf{S} \mathbf{e},
\qquad (8.7)
$$

where $\mathbf{I}$ is the identity matrix and $\mathbf{1}$ a vector of ones. For a single zone
with recirculation it reduces to

$$
Y_1 = Y_\mathrm{amb} + \frac{r_1}{1-r_1} \frac{E_1}{\dot M_{\mathrm{a},1}} .
\qquad (8.8)
$$

The inlet humidity rises steeply as $r_1$ approaches one, because the water can leave only with
the vented air.

### 8.4 Feasible connections

The connections must satisfy two conditions. First, no more air can be drawn from an exhaust
than the zone gives off:

$$
\sum_k S_{kl} \dot M_{\mathrm{a},k} \le \dot M_{\mathrm{a},l} .
\qquad (8.9)
$$

What is not drawn is vented. Second, no group of zones may circulate air among themselves
without fresh air. The evaporated water could not leave such a loop, and the matrix
$\mathbf{I} - \mathbf{S}$ is singular. The program rejects a case if the condition number of
this matrix exceeds $10^8$ or if Eq. (8.9) is violated by more than a relative rounding margin
of $10^{-6}$.

### 8.5 Heater duty

The heater raises the enthalpy of the mixed supply air to that of the inlet state. Its duty (W)
is

$$
\dot Q_k = \dot M_{\mathrm{a},k} \left[ h(T_{\mathrm{in},k}, Y_k)
- \left( 1 - \sum_l S_{kl} \right) h_\mathrm{amb}
- \sum_l S_{kl} h_{\mathrm{ex},l} \right]
\qquad (8.10)
$$

with $h_\mathrm{amb} = h(T_\mathrm{amb}, Y_\mathrm{amb})$. If the mixture is hotter than the set
temperature, the duty is negative. The model reports this with a warning. It does not cool or
bypass the air.

Recirculation and cascades save heat because less warm air is vented and less fresh air must be
heated. They cost driving force: the inlet air is more humid, drying is slower, and the exhaust
comes closer to saturation.

## 9. Energy balance and cost of the dryer

### 9.1 Specific energy

The specific energy consumption is the heat supplied by all heaters per kilogram of water
evaporated,

$$
q_\mathrm{W} = \frac{\sum_k \dot Q_k}{\sum_k E_k} .
\qquad (9.1)
$$

It normally exceeds the latent heat, since the vented air and the product carry sensible heat
away. Losses of the casing and leakage are not included, so real dryers need more. Negative
duties are included in this sum as they are.

### 9.2 Heat input and heat losses

For the overall balance, it is convenient to count heat relative to the ambient temperature
$T_\mathrm{amb}$. If the feed enters at a different temperature $T_\mathrm{F}$, it brings the
heat

$$
\dot Q_\mathrm{F} = \dot M_\mathrm{s} (c_\mathrm{s} + c_\mathrm{l} X_0) (T_\mathrm{F} - T_\mathrm{amb}),
\qquad (9.2)
$$

and the heat input of the dryer is $\dot Q_\mathrm{in} = \sum_k \dot Q_k + \dot Q_\mathrm{F}$.

The vented streams $\dot M_{\mathrm{v},k}$ (kg dry air/s) of all zones are combined. They carry
the vapour flow $\dot M_\mathrm{vap} = \sum_k \dot M_{\mathrm{v},k} Y_{\mathrm{ex},k}$ and have
the heat capacity flow $\dot C_\mathrm{v}$ (W/K)

$$
\dot C_\mathrm{v} = c_\mathrm{a} \sum_k \dot M_{\mathrm{v},k}
+ c_\mathrm{v} \dot M_\mathrm{vap} .
\qquad (9.3)
$$

Their sensible heat relative to 0 °C is
$\dot Q_\mathrm{s} = \sum_k \dot M_{\mathrm{v},k} (c_\mathrm{a} + c_\mathrm{v} Y_{\mathrm{ex},k}) T_{\mathrm{ex},k}$.
The dryer has added the water
$\dot M_\mathrm{W} = \dot M_\mathrm{vap} - \dot M_\mathrm{fr} Y_\mathrm{amb}$ to the fresh air
flow $\dot M_\mathrm{fr}$ (kg dry air/s). The enthalpy balance of the whole dryer, with the
fresh air equal to the vented air and
$\dot M_\mathrm{W} = \dot M_\mathrm{s} (X_0 - \bar X_\mathrm{P})$, can then be written as

$$
\dot Q_\mathrm{in} = \underbrace{\dot Q_\mathrm{s} - \dot C_\mathrm{v} T_\mathrm{amb}
+ \dot M_\mathrm{W} \Delta h_\mathrm{v}(T_\mathrm{amb})}_{\mathrm{exhaust}, \dot Q_\mathrm{ex}}
+ \underbrace{\dot M_\mathrm{s} (c_\mathrm{s} + c_\mathrm{l} \bar X_\mathrm{P})
(T_\mathrm{P} - T_\mathrm{amb})}_{\mathrm{product}, \dot Q_\mathrm{P}} .
\qquad (9.4)
$$

Here $\bar X_\mathrm{P}$ and $T_\mathrm{P}$ are the mean loading and temperature of the product.

### 9.3 Heat recovery

The model estimates the heat that a condenser could recover from the vented air. The air is
cooled to $T_\mathrm{c}$, the larger of the condenser temperature and $T_\mathrm{amb}$. Water
condenses until the air is saturated at this temperature, but at most the amount that the dryer
added:

$$
\dot M_\mathrm{c} = \min \left[ \max \left( \dot M_\mathrm{vap}
- Y_\mathrm{sat}(T_\mathrm{c}) \sum_k \dot M_{\mathrm{v},k}, 0 \right),
\max (\dot M_\mathrm{W}, 0) \right] .
\qquad (9.5)
$$

The share $\varepsilon_\mathrm{r}$ of the ideal recovery gives the recoverable heat

$$
\dot Q_\mathrm{rec} = \varepsilon_\mathrm{r} \left[
\max (\dot Q_\mathrm{s} - \dot C_\mathrm{v} T_\mathrm{c}, 0)
+ \dot M_\mathrm{c} \Delta h_\mathrm{v}(T_\mathrm{c}) \right] .
\qquad (9.6)
$$

The rest, $\dot Q_\mathrm{ex} - \dot Q_\mathrm{rec} + \dot Q_\mathrm{P}$, is reported as
unrecoverable. The recovery is an estimate only. It is not fed back to the heaters and not
deducted from the cost.

### 9.4 Fan power, purchased energy and cost

Ducts and filters cause an additional pressure loss $\Delta p_\mathrm{D}$, which acts on the
volume flow of the fresh air. With the fan efficiency $\varepsilon_\mathrm{f}$, the electrical
power is

$$
P_\mathrm{el} = \frac{1}{\varepsilon_\mathrm{f}} \left[ \sum_k P_{\mathrm{B},k}
+ \dot M_\mathrm{fr} \frac{1+Y_\mathrm{amb}}{\rho(T_\mathrm{amb}, Y_\mathrm{amb})}
\Delta p_\mathrm{D} \right] .
\qquad (9.7)
$$

The heat to be bought includes the preheating of the feed. Zones with a negative duty receive no
credit. With the heater efficiency $\varepsilon_\mathrm{h}$ the purchased power (W) is

$$
P_\mathrm{h} = \frac{1}{\varepsilon_\mathrm{h}} \left[ \sum_k \max (\dot Q_k, 0)
+ \max (\dot Q_\mathrm{F}, 0) \right] .
\qquad (9.8)
$$

The process cost (€/h) follows with the prices $\pi_\mathrm{h}$ and $\pi_\mathrm{el}$ (€/kWh)
and the other hourly cost $\dot C_\mathrm{o}$ (€/h):

$$
\dot C = \frac{P_\mathrm{h} \pi_\mathrm{h} + P_\mathrm{el} \pi_\mathrm{el}}{1000}
+ \dot C_\mathrm{o} .
\qquad (9.9)
$$

The cost per kilogram of product is $\dot C$ divided by the hourly product
$3600 \dot M_\mathrm{s} (1 + \bar X_\mathrm{P})$. These figures are calculated in `economics` in
economics.py and do not act on the drying.

## 10. Numerical solution

### 10.1 Structure of the problem

The unknowns are the states of the solids over height and length, the inlet humidities $Y_k$ of
the zones and the flux profiles $G(x)$. If the last two were known, the solids could be
calculated in a single pass along the belt. The solution is therefore organized in two levels.
The inner level integrates the bed through one zone for a given inlet humidity and flux profile.
The outer level corrects both until they agree with the network of Section 8 and the pressure
balance of Section 7.

### 10.2 Integration of the layers

The layers of Section 6 are finite volumes over the bed height, 10 by default. The balances of a
layer hold for any thickness, but its solids have one state per class. A drying front is
therefore spread over at least one layer, and the layer number controls the resolution of the
front.

Air carries information only downstream. The layers can be integrated one after the other in the
order in which the air meets them, starting at the belt for upward air and at the top for
downward air. Each layer is a system of $2I$ ordinary differential equations, Eqs. (6.12) and
(6.14), over the residence time $L_k/u_\mathrm{B}$ of the zone. The system is stiff, because the
temperature of a fine particle responds within seconds while the loading changes over minutes to
hours. It is solved with the implicit backward differentiation formulas of variable order and
step size in SciPy (Shampine and Reichelt 1997; Virtanen et al. 2020), with a relative tolerance
of $10^{-4}$ and an absolute tolerance of $10^{-6}$ in the units of the variables (kg/kg and
°C).

The air entering a layer varies with time. It is the air leaving the layer before it, which is
recorded at sample times. Results are reported at stations. The number of reporting intervals,
90 by default, is distributed over the zones in proportion to their length, with at least one
per zone, and each interval contains four sampling steps. Between the samples, temperature,
humidity and flux are interpolated by monotone piecewise cubic polynomials (PCHIP; Fritsch and
Butland 1984), which do not overshoot at a steep front. This procedure is implemented in
`Belt.march` in model.py.

### 10.3 Flux profile

At the sample points of a zone, the marching yields the coefficients $a$ and $b$ of Eq. (7.6).
The mean of Eq. (7.7) over the zone, evaluated by the trapezoid rule, is a monotonic function of
$\Delta p$. The pressure difference that satisfies Eq. (7.8) is bracketed by repeated halving
and doubling and then found with Brent's method (Brent 1973) to a relative tolerance of
$10^{-12}$. The function `distribute` in model.py returns it with the flux profile. Because $a$
and $b$ depend on the state of the bed, which in turn depends on the flux, the profile is
updated after each march and the zone is marched again.

### 10.4 Decomposition of the air network

Solids carry information down the belt, and so does exhaust led to a later zone. Neither closes
a loop. Exhaust led back to an earlier zone makes that zone depend on the later one and thereby
ties all zones from the earlier to the later one into a block. Overlapping blocks are merged.
The blocks are solved one after another along the belt, and the exhaust of completed blocks is
known input for later ones. Without backward connections every zone is a block of its own.

### 10.5 Iteration within a block

The loop is torn at the evaporation $E_k$, which depends only weakly on the inlet humidity as
long as the air is far from saturation at the inlet. With the evaporation known, the humidities
of the block follow from the linear system (8.7) for any set of connections. The remaining
dependence is included to first order by the slope $\gamma_k = \partial E_k/\partial Y_k$
(kg/s):

$$
E_k(Y_k^{\mathrm{new}}) \approx E_k + \gamma_k (Y_k^{\mathrm{new}} - Y_k) .
\qquad (10.1)
$$

Inserting this into Eq. (8.6) gives the system for the new inlet humidities,

$$
Y_k^{\mathrm{new}} - \sum_l S_{kl} \left( 1 + \frac{\gamma_l}{\dot M_{\mathrm{a},l}} \right)
Y_l^{\mathrm{new}}
= Y_{0,k} + \sum_l S_{kl} \frac{E_l - \gamma_l Y_l}{\dot M_{\mathrm{a},l}} .
\qquad (10.2)
$$

The sums cover the zones of the block. The term $Y_{0,k}$ contains the contributions of the
fresh air and of the exhaust of completed blocks. One sweep of the iteration in `Belt.solve` in
model.py consists of these steps:

1. March the zones of the block in belt order with the current humidities and flux profiles. The
   first sweep starts with the ambient humidity and a uniform flux. A zone is not marched again
   if no zone before it in the block was marched in this sweep and if, since its own last march,
   its humidity has changed by no more than $10^{-7}$ kg/kg and its flux by no more than
   $2.5 \times 10^{-4}$ of the mean.
2. Calculate $E_k$ from Eq. (8.2) and estimate $\gamma_k$ by the secant through the last two
   sweeps. More humid inlet air reduces evaporation by at most the added vapour, so that
   $-\dot M_{\mathrm{a},k} \lt \gamma_k \lt 0$. A secant outside this range reflects a change of
   the flux profile or of the arriving solids. It is discarded, as is one from a humidity change
   below $10^{-6}$ kg/kg, and the earlier value is kept. The initial value is zero.
3. Solve Eq. (10.2) for the new humidities and determine new flux profiles as in Section 10.3.
4. Stop if every humidity moves by less than $10^{-5}$ kg/kg plus $10^{-4}$ of its value and
   every local flux by less than 0.5 % of the zone mean. Otherwise repeat with the new values.

If a block does not converge in 30 sweeps, the run ends with an error. The three zones of the
default case need 12 zone marches in total and the counter-current cascade among the example
designs 24.

### 10.6 Sensitivities by the adjoint method

A result $\Pi$, such as the product loading or the heater duty, depends on several dozen inputs
$\theta$. Its derivatives could be found by repeating the simulation for each input. The adjoint
method obtains all derivatives of a result from one solution and one linear problem of similar
size (Giles and Pierce 2000). It is implemented in `Adjoint` and `differentiate` in adjoint.py.

**Discrete forward model.** Adaptive steps change with the inputs and make the result slightly
irregular. The sensitivities therefore use a fixed grid, whose steps $\Delta t$ are the sampling
steps of Section 10.2. The state $\mathbf y_{r,j}$ at position $r$ in layer $j$, counted in the
direction of the air, contains the water loading $X_i$ and the enthalpy
$e_i = (c_\mathrm{s} + c_\mathrm{l} X_i) T_i$ (J/kg dry) of all classes. Water and enthalpy are
the conserved quantities, so the mixing in Eq. (8.5) is linear in them. The implicit Euler
method, which is of first order, gives

$$
\mathbf{y}_{r,j} = \mathbf{y}_{r-1,j}
+ \Delta t \mathbf{f}(\mathbf{y}_{r,j}, \mathbf{g}_{r,j-1}, G_r),
\qquad
\mathbf{g}_{r,j} = \mathbf{g}(\mathbf{y}_{r,j}, \mathbf{g}_{r,j-1}, G_r),
\qquad (10.3)
$$

where $\mathbf{f}$ contains the rates of Section 6 and $\mathbf{g}$ the temperature and humidity
of the air leaving the cell. A cell needs only the previous position and the layer upstream. All
cells with the same $r+j$ can be solved together by Newton's method, until the correction is
below $2 \times 10^{-11}$ in scaled variables. The outer iteration is that of Section 10.5 with
tolerances of $10^{-11}$ kg/kg and $10^{-10}$ relative for the humidities and $10^{-10}$ for the
flux, and at most 80 sweeps.

**Adjoint equations.** Let the vector $\mathbf{v}$ collect the inlet humidities and the local
fluxes of all zones. For given $\mathbf{v}$ the marching proceeds from cell to cell in a single
pass, and the converged solution is a fixed point $\mathbf{v} = \mathbf{F}(\mathbf{v}, \theta)$.
The derivative of a result $\Pi(\mathbf{v}, \theta)$ is

$$
\frac{\mathrm{d} \Pi}{\mathrm{d} \theta} = \frac{\partial \Pi}{\partial \theta}
+ \hat{\mathbf{v}}^\mathsf{T} \frac{\partial \mathbf{F}}{\partial \theta},
\qquad
\hat{\mathbf{v}} = \left( \frac{\partial \Pi}{\partial \mathbf{v}} \right)^\mathsf{T}
+ \left( \frac{\partial \mathbf{F}}{\partial \mathbf{v}} \right)^\mathsf{T} \hat{\mathbf{v}} .
\qquad (10.4)
$$

The second equation is solved by repeated substitution. The products with the transposed
matrices are formed without setting up the matrices, by running through the cells in reverse
order. Let a hat denote the derivative of the result with respect to a quantity. Each cell
receives the adjoint state of the solids from the next position and that of the air from the
layer downstream and passes on

$$
\hat{\mathbf{y}}_{r,j} = \left( \mathbf{I} - \Delta t \frac{\partial \mathbf{f}}{\partial \mathbf{y}}
\right)^{-\mathsf{T}} \left[ \hat{\mathbf{y}}_{r+1,j}
+ \left( \frac{\partial \mathbf{g}}{\partial \mathbf{y}} \right)^\mathsf{T} \hat{\mathbf{g}}_{r,j}
+ \left( \frac{\partial \Delta p_j}{\partial \mathbf{y}} \right)^\mathsf{T} \hat R_r \right],
\qquad (10.5)
$$

$$
\hat{\mathbf{g}}_{r,j-1} = \Delta t
\left( \frac{\partial \mathbf{f}}{\partial \mathbf{g}} \right)^\mathsf{T} \hat{\mathbf{y}}_{r,j}
+ \left( \frac{\partial \mathbf{g}_{r,j}}{\partial \mathbf{g}_{r,j-1}} \right)^\mathsf{T}
\hat{\mathbf{g}}_{r,j}
+ \left( \frac{\partial \Delta p_j}{\partial \mathbf{g}} \right)^\mathsf{T} \hat R_r .
\qquad (10.6)
$$

Here $\hat R_r$ is the derivative of the result with respect to the pressure drop at position
$r$ at constant flux. The loss of the belt is counted with the layer next to it. The recurrence
begins at the product end and at the exhaust side and proceeds against the belt and the air. At
a belt transfer the adjoint states are averaged over the layers, which is the transpose of Eq.
(8.5).

The pressure balance is treated analytically. If the resistance at position $r$ changes by
$\delta R_r$ (Pa) at constant flux, Eq. (7.6) gives
$(a_r + 2 b_r G_r) \delta G_r = \delta(\Delta p) - \delta R_r$. The change of the pressure
difference is eliminated with the condition that the mean flux equals $G_\mathrm{set}$. With the
weights $\omega_r$ of the trapezoid rule for the mean and $D_r = a_r + 2 b_r G_r$,

$$
\hat G_\mathrm{set} = \frac{\partial \Pi/\partial \Delta p + \sum_r \hat G_r/D_r}
{\sum_r \omega_r/D_r},
\qquad
\hat R_r = \frac{\omega_r \hat G_\mathrm{set} - \hat G_r}{D_r} .
\qquad (10.7)
$$

The local matrices in Eqs. (10.5) and (10.6) are obtained from central differences with a
relative step of $10^{-6}$. They are independent of the result considered and are factorized
once. The iteration ends when the change of the adjoint variables, divided by one plus their
magnitude, is below $10^{-8}$. It fails after 100 sweeps. The default case needs 13. Cases whose
matrices would occupy more than 384 MiB are refused.

**Derivatives and influence maps.** Finally, the partial derivatives with respect to each input
in Eq. (10.4) are formed by central differences of the local balances at a fixed solution,
without solving the dryer again. Inputs that do not enter the balances of the cells, such as
prices or shares of recirculated air, act only through the algebraic relations of Sections 8 and 9.

The adjoint of the enthalpy also shows where additional heat acts. A heat flow $P_1 = 1000$ W is
delivered to one layer over a reporting interval. The layer carries the share $1/J$ of the
solids flow, so the enthalpy of its solids rises by $P_1 J/\dot M_\mathrm{s}$ (J/kg dry), where
$J$ is the number of layers. The change of the result per kW is

$$
M_j = \frac{P_1 J}{\dot M_\mathrm{s}} \frac{1}{4} \sum_{r=1}^{4} \sum_i \hat e_{i,r,j}
+ M_\mathrm{net},
\qquad (10.8)
$$

where the sum over $r$ covers the four steps of the interval and $M_\mathrm{net}$ is the direct
effect on the exhaust enthalpy and thus on the heaters. The added heat itself is not counted as
heater duty.

The derivatives are exact for the discrete model (10.3) up to rounding and the finite
differences. They are not the derivatives of the adaptive solution of Section 10.2, which
differs by the discretization error. The product loading of the default case is 0.0122, 0.0121
and 0.0121 on the fixed grid with 30, 90 and 180 stations, against 0.0121 from the adaptive
solution at each of these station numbers. Its slope with respect to the air temperature of the
first zone is $-1.84$, $-1.73$ and $-1.70 \times 10^{-4}$ kg/kg per °C. Where the curve of
Section 5.5 or the bound of Section 5.6 changes its slope, a derivative is valid on one side
only.

## 11. Assumptions and limits of validity

The model rests on the following assumptions. Each entry states what follows from it.

**Steady state and plug flow.** Start-up, feed changes and belt stops cannot be calculated.
Solids and air are not dispersed along their paths, and the bed is uniform across the belt.

**Even bed.** Real beds have cracks, channels and gaps at the edges, through which air passes
with little contact. Shrinking beds in particular pull away from the edges. The model contains
shrinkage of the particles and settling at constant voidage, but none of these defects. It
therefore tends to overestimate drying and the utilization of the air where they occur. Size
classes do not segregate.

**One drying curve.** One critical loading, one exponent and one equilibrium loading apply to
all sizes, temperatures and humidities. In reality the critical loading depends on the drying
rate and the particle size. The curve should be measured under conditions close to those in the
dryer. For products dried close to equilibrium, $X_\mathrm{eq}$ should be the value measured in
the air of the last zone.

**Uniform temperature in a particle.** This requires a small Biot number, here
$\mathrm{Bi} = \alpha d/(6 \lambda_\mathrm{s})$ with the conductivity $\lambda_\mathrm{s}$ (W/(m
K)) of the particle and its volume per surface as the characteristic length. The usual criterion
is $\mathrm{Bi} \lt 0.1$. For 4 mm particles under the conditions of Section 5.2 it is met only
if $\lambda_\mathrm{s}$ exceeds 1.3 W/(m K). The model has no conductivity of the solids and
does not check this. In the constant-rate period the error is small, as particles at the
wet-bulb temperature have no need for heat in their interior. During the final heating, the core
of large particles can lag behind the calculated temperature.

**Properties.** The Prandtl and Schmidt numbers, the heat capacities and the total pressure are
constant. Conductivity and viscosity are those of dry air. The heat transfer coefficient is not
corrected for the vapour stream.

**No fog.** Heat and vapour transfer are calculated separately, and droplets do not form in the
air. Above a cold bed the calculated humidity can exceed saturation by a few percent. The model
warns if the relative humidity of the air leaving the bed exceeds 105 % at any station.

**Mixed exhaust.** The exhaust of a zone is mixed completely before it is split. In a real
dryer, the exhaust from the wet end of a zone is cooler and more humid than that from the dry
end, which the ducting can exploit. Fans follow their set flow. Fan curves, dampers and leakage
between zones are not represented.

**No heat losses.** The casing is adiabatic.

The table lists the inputs with a direct influence on the kinetics and the air flow. Values for
the first six must come from tests or measurements of the product, and for the last from the
belt.

| Symbol | Case key | Meaning | Default | Accepted range |
| --- | --- | --- | --- | --- |
| $X_\mathrm{cr}$ | `critical_moisture` | critical loading, kg/kg | 0.5 | 0.001 to 20 |
| $n$ | `exponent` | exponent of the drying curve | 1 | 0.5 to 5 |
| $X_\mathrm{eq}$ | `equilibrium_moisture` | equilibrium loading, kg/kg | 0.01 | 0 to 1 |
| $D$ | `diffusivity` | diffusivity in the particle, m²/s; 0 removes the bound | 0 | 0 to $10^{-4}$ |
| $s$ | `shrinkage` | share of volume lost on drying to zero | 0 | 0 to 0.8 |
| $\psi$ | `voidage` | bed voidage | 0.4 | 0.2 to 0.9 |
| $\zeta$ | `belt_loss` | loss coefficient of the belt | 200 | 0 to $10^5$ |

The accepted ranges only exclude meaningless input. They are not ranges of validity.

## 12. Verification

### 12.1 Conserved quantities

The water and energy balances hold by construction and provide a check of the program. For a
single layer with random states, the tests require that the water lost by the solids equals that
gained by the air to a relative error of $10^{-12}$, and the enthalpy to $10^{-10}$. The water
balance of the whole dryer closes to rounding. The heat balance (9.4) also involves the inlet
humidities and closes as far as the network iteration has converged. The tests require a
relative error below $10^{-5}$ for the normal solution and below $10^{-9}$ for the tighter
solution of Section 10.6. Mixing the bed at a belt transfer conserves water and enthalpy.

An independent check of the sampling is possible with the local exhaust. The humidity increase
of the air at the stations is multiplied by the local flux and integrated along a zone by the
trapezoid rule. Compared with Eq. (8.2), the difference is below 3 % of the dryer's evaporation
in all example designs and decreases with the number of stations.

### 12.2 Limiting cases and trends

The tests compare the model with cases whose behaviour is known:

- The correlation (5.7) tends to $2 [1 + 1.5 (1-\psi)]$ for vanishing flow.
- Wet solids in a thin bed with plenty of air settle near the wet-bulb temperature.
- Fine classes dry first, and the diffusion bound holds back the coarse classes.
- Without a belt loss, reversing the air mirrors the profile over the bed height.
- Drying ends at the equilibrium loading and does not pass it.
- The initial pressure drop agrees with Eq. (7.1) for the whole bed to within 10 %.
- All positions of a zone have the same pressure difference, their mean flux is the set value,
  and a high belt loss evens out the flow.
- A shrinking bed settles by the volume that its particles lose.
- A recirculation loop and a cascade of three zones satisfy Eq. (8.6), and impossible
  connections are refused.
- Costs and heat flows agree with a calculation by hand.

The sensitivities are compared with central differences of complete simulations on the fixed
grid, in which several inputs are changed at once. They agree to a relative error of
$5 \times 10^{-5}$. The influence map is checked by adding a known heat flow to the bed. The
JavaScript version of the model is compared with the Python version at every station of all
example designs.

These tests show that the equations are solved correctly. They do not validate the model against
measurements. No such comparison is part of the project.

### 12.3 Resolution

The resolution should be checked for each application. In the default case, 5, 10, 20 and 40
layers give a product loading of 0.0130, 0.0121, 0.0118 and 0.0117 kg/kg, while the specific
energy changes by less than 0.1 %. Results close to the end of drying are the most sensitive,
because they depend on the last wet layer.

## 13. Nomenclature

### Latin symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $A_i$ | surface of class $i$ in a layer per belt area | m²/m² |
| $a$, $a_j$ | linear flow resistance, of bed and belt or of layer $j$ | Pa/(kg/(m² s)) |
| $a_0$, $a_2$ | coefficients of the loading profile in a sphere | kg/kg, kg/(kg m²) |
| $B$ | driving force of the Stefan flow | – |
| $b$, $b_j$ | quadratic flow resistance, of bed and belt or of layer $j$ | Pa/(kg/(m² s))² |
| $\dot C$, $\dot C_\mathrm{o}$ | process cost, other cost | €/h |
| $\dot C_\mathrm{v}$ | heat capacity flow of the vented air | W/K |
| $c_\mathrm{a}$, $c_\mathrm{v}$, $c_\mathrm{l}$, $c_\mathrm{s}$ | heat capacity of dry air, vapour, liquid water, dry solids | J/(kg K) |
| $D$ | diffusivity of water in the particle | m²/s |
| $D_r$ | slope of the pressure drop with the flux at position $r$ | Pa/(kg/(m² s)) |
| $D_\mathrm{v}$ | diffusivity of vapour in air | m²/s |
| $d_i$, $d_{i,0}$ | particle diameter of class $i$, at the feed loading | m |
| $d_{32}$ | Sauter diameter | m |
| $d_{50}$, $d'$ | median of the log-normal, characteristic size of the RRSB distribution | m |
| $E_k$ | evaporation of zone $k$ | kg/s |
| $\mathbf{e}$ | humidity increase of the air in each zone | kg/kg |
| $e_i$ | enthalpy of the wet solids per dry mass | J/kg |
| $\mathbf{F}$ | fixed-point map of the outer iteration | – |
| $\mathbf{f}$ | rates of change of the cell state | per s |
| $f_i$, $f_\mathrm{c}$ | rate relative to a free water surface, drying curve | – |
| $G$ | dry air flux through the bed | kg/(m² s) |
| $\mathbf{g}$ | temperature and humidity of the air leaving a cell | °C, kg/kg |
| $g$ | gravitational acceleration | m/s² |
| $H$, $H_j$ | bed height at the feed end, height of layer $j$ | m |
| $h$ | enthalpy of humid air per dry air | J/kg |
| $\bar h_\mathrm{s}$ | mean enthalpy of the solids per dry mass | J/kg |
| $I$, $J$ | number of size classes, of layers | – |
| $\mathbf{I}$ | identity matrix | – |
| $K_i$ | vapour conductance of class $i$ per belt area | kg/(m² s) |
| $L$, $L_k$ | zone length | m |
| $M_j$, $M_\mathrm{net}$ | heat influence of layer $j$, its part through the heaters | unit of the result/kW |
| $\dot M_\mathrm{a}$, $\dot M_\mathrm{fr}$, $\dot M_\mathrm{v}$ | dry air flow of a zone, fresh air, vented air | kg/s |
| $\dot M_\mathrm{c}$ | condensed water at ideal recovery | kg/s |
| $\dot M_\mathrm{F}$, $\dot M_\mathrm{s}$ | wet feed, dry solids flow | kg/s |
| $\dot M_\mathrm{vap}$, $\dot M_\mathrm{W}$ | vapour in the vented air, water added by the dryer | kg/s |
| $m_i$ | dry mass of class $i$ in a layer per belt area | kg/m² |
| $\dot m_i$, $\dot m_{\mathrm{D},i}$ | evaporation of class $i$ per belt area, its diffusion bound | kg/(m² s) |
| $\dot m_V$ | evaporation per bed volume | kg/(m³ s) |
| $n$, $n_\mathrm{R}$ | exponent of the drying curve, of the RRSB distribution | – |
| $\dot n$ | evaporation flux at a surface | kg/(m² s) |
| $P_\mathrm{B}$, $P_\mathrm{el}$, $P_\mathrm{h}$ | ideal fan power of a zone, electrical power, purchased heater power | W |
| $P_1$ | heat flow of 1 kW in the influence map | W |
| $p$, $p_\mathrm{sat}$, $p_\mathrm{s}$ | total pressure, saturation pressure, its bounded value | Pa |
| $\Delta p$ | pressure difference between plenum and hood | Pa |
| $Q_3$ | mass share of finer particles | – |
| $\dot Q_k$ | heater duty of zone $k$ | W |
| $\dot Q_\mathrm{F}$, $\dot Q_\mathrm{in}$ | heat brought by the feed, total heat input | W |
| $\dot Q_\mathrm{ex}$, $\dot Q_\mathrm{P}$, $\dot Q_\mathrm{rec}$ | heat in the exhaust, in the product, recoverable heat | W |
| $\dot Q_\mathrm{s}$ | sensible heat of the vented air relative to 0 °C | W |
| $\dot q_i$ | heat flow from the air to class $i$ per belt area | W/m² |
| $q_\mathrm{W}$ | specific energy per water evaporated | J/kg |
| $R$ | particle radius | m |
| $R_\mathrm{a}$ | gas constant of dry air | J/(kg K) |
| $R_r$ | pressure drop at position $r$ at constant flux | Pa |
| $r$ | radial coordinate; as an index, position on the fixed grid | m; – |
| $r_k$ | recirculated share of the inlet air | – |
| $\mathbf{S}$, $S_{kl}$ | shares of the inlet air of zone $k$ from the exhaust of zone $l$ | – |
| $s$ | share of particle volume lost on drying to zero loading | – |
| $T$, $T_\mathrm{g}$ | temperature of the solids, of the air | °C |
| $T_\mathrm{c}$, $T_\mathrm{wb}$ | outlet temperature of the heat recovery, wet-bulb temperature | °C |
| $t$ | time since the feed end | s |
| $U_i$ | heat conductance of class $i$ per belt area | W/(m² K) |
| $u$, $u_\mathrm{set}$ | superficial air velocity, its set mean at inlet conditions | m/s |
| $u_\mathrm{B}$ | belt velocity | m/s |
| $\mathbf{v}$ | inlet humidities and local fluxes of all zones | kg/kg, kg/(m² s) |
| $W$ | belt width | m |
| $w_i$ | mass share of class $i$ | – |
| $X$, $X_0$ | water loading, loading of the feed | kg/kg dry |
| $X_\mathrm{cr}$, $X_\mathrm{eq}$ | critical loading, equilibrium loading | kg/kg dry |
| $x$ | position along the belt | m |
| $Y$, $Y_\mathrm{sat}$ | humidity of the air, at saturation | kg/kg dry air |
| $Y_{0,k}$ | contribution of fresh air and completed blocks to the inlet humidity | kg/kg dry air |
| $\mathbf{y}$ | state of a cell, loadings and enthalpies | kg/kg, J/kg |
| $y$ | vapour mass fraction | kg/kg |
| $z$ | height in the direction of the air | m |

### Greek symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $\alpha$ | heat transfer coefficient | W/(m² K) |
| $\beta$ | mass transfer coefficient | m/s |
| $\gamma_k$ | change of the evaporation with the inlet humidity | kg/s |
| $\Delta h_0$, $\Delta h_\mathrm{v}$ | latent heat of water at 0 °C, at a temperature $T$ | J/kg |
| $\Delta t$ | time step of the fixed grid | s |
| $\delta$ | rounding parameter of the drying curve, 0.02 | – |
| $\varepsilon_\mathrm{f}$, $\varepsilon_\mathrm{h}$, $\varepsilon_\mathrm{r}$ | efficiency of fans, heaters, heat recovery | – |
| $\zeta$ | loss coefficient of the belt | – |
| $\eta$ | normalized loading | – |
| $\theta$ | an input of the model | its own unit |
| $\lambda$, $\lambda_\mathrm{s}$ | thermal conductivity of air, of the particle | W/(m K) |
| $\mu$ | dynamic viscosity of air | Pa s |
| $\nu_i$ | particle volume relative to that at the feed loading | – |
| $\xi$ | relative position in a layer in the direction of the air | – |
| $\Pi$ | a result of the model | its own unit |
| $\pi_\mathrm{h}$, $\pi_\mathrm{el}$ | price of heater energy, of electricity | €/kWh |
| $\rho$, $\rho_\mathrm{a}$ | density of humid air, dry air per gas volume | kg/m³ |
| $\rho_\mathrm{b}$, $\rho_\mathrm{p}$ | dry solids per bed volume, per particle volume at the feed loading | kg/m³ |
| $\sigma_\mathrm{g}$ | geometric standard deviation | – |
| $\Phi_\mathrm{N}$ | cumulative standard normal distribution | – |
| $\varphi$ | relative humidity | – |
| $\psi$ | bed voidage | – |
| $\omega_r$ | weight of position $r$ in the mean over a zone | – |

### Subscripts and marks

| Symbol | Meaning |
| --- | --- |
| $\mathrm{amb}$ | fresh air |
| $\mathrm{B}$, $\mathrm{D}$ | belt (for power, bed and belt), ducts (for evaporation, diffusion) |
| $\mathrm{ex}$ | mixed exhaust of a zone |
| $\mathrm{F}$, $\mathrm{P}$ | feed, product |
| $\mathrm{g}$ | air (gas) |
| $\mathrm{in}$, $\mathrm{out}$ | entering, leaving the layer or zone |
| $\mathrm{lam}$, $\mathrm{turb}$ | laminar, turbulent contribution |
| $\mathrm{set}$ | set value |
| $i$, $j$, $k$ and $l$, $r$ | size class, layer, zones, position on the fixed grid |
| bar | mean over a layer (air) or over the bed (solids) |
| dot | flow or rate |
| hat | derivative of the result with respect to the quantity (adjoint) |
| $\ast$ | state of the air in balance with all classes of a layer |

### Dimensionless groups

| Symbol | Name | Definition |
| --- | --- | --- |
| $\mathrm{Bi}$ | Biot number | $\alpha d/(6 \lambda_\mathrm{s})$ |
| $N_Y$, $N_T$ | transfer units of a layer for vapour, for heat | Eqs. (6.3), (6.8) |
| $\mathrm{Nu}$ | Nusselt number | $\alpha d/\lambda$ |
| $\mathrm{Pr}$ | Prandtl number | $c_\mathrm{a} \mu/\lambda$ |
| $\mathrm{Re}$ | Reynolds number with the superficial velocity | $\rho u d/\mu$ |
| $\mathrm{Re}_\psi$ | Reynolds number with the interstitial velocity | $\rho u d/(\mu \psi)$ |
| $\mathrm{Sc}$ | Schmidt number | $\mu/(\rho D_\mathrm{v})$ |
| $\mathrm{Sh}$ | Sherwood number | $\beta d/D_\mathrm{v}$ |

## 14. References

- R. B. Bird, W. E. Stewart, E. N. Lightfoot, Transport Phenomena, 2nd ed., Wiley, New York
  (2002). ISBN 0-471-41077-2.
- R. P. Brent, Algorithms for Minimization without Derivatives, Prentice-Hall, Englewood Cliffs
  (1973).
- S. Ergun, Fluid flow through packed columns, Chem. Eng. Prog. 48 (1952) 89–94.
- F. N. Fritsch, J. Butland, A method for constructing local monotone piecewise cubic
  interpolants, SIAM J. Sci. Stat. Comput. 5 (1984) 300–304.
  doi:[10.1137/0905021](https://doi.org/10.1137/0905021).
- M. B. Giles, N. A. Pierce, An introduction to the adjoint approach to design, Flow Turbul.
  Combust. 65 (2000) 393–415.
  doi:[10.1023/A:1011430410075](https://doi.org/10.1023/A:1011430410075).
- E. Glueckauf, Theory of chromatography. Part 10. Formulae for diffusion into spheres and their
  application to chromatography, Trans. Faraday Soc. 51 (1955) 1540–1551.
  doi:[10.1039/TF9555101540](https://doi.org/10.1039/TF9555101540).
- V. Gnielinski, Wärme- und Stoffübertragung in Festbetten, Chem.-Ing.-Tech. 52 (1980) 228–236.
  doi:[10.1002/cite.330520306](https://doi.org/10.1002/cite.330520306).
- P. Rosin, E. Rammler, The laws governing the fineness of powdered coal, J. Inst. Fuel 7 (1933)
  29–36.
- L. F. Shampine, M. W. Reichelt, The MATLAB ODE suite, SIAM J. Sci. Comput. 18 (1997) 1–22.
  doi:[10.1137/S1064827594276424](https://doi.org/10.1137/S1064827594276424).
- W. Sutherland, The viscosity of gases and molecular force, Philos. Mag. 36 (1893) 507–531.
  doi:[10.1080/14786449308620508](https://doi.org/10.1080/14786449308620508).
- D. A. van Meel, Adiabatic convection batch drying with recirculation of air, Chem. Eng. Sci. 9
  (1958) 36–44.
  doi:[10.1016/0009-2509(58)87005-0](https://doi.org/10.1016/0009-2509(58)87005-0).
- P. Virtanen, R. Gommers, T. E. Oliphant, et al., SciPy 1.0: fundamental algorithms for
  scientific computing in Python, Nat. Methods 17 (2020) 261–272.
  doi:[10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2).
