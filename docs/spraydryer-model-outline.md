# Spray dryer model

Build a transient Eulerian model of a spray dryer that closes the chamber-wide mass and energy balances and predicts pressure drop. Follow the spray from injection through evaporation to dry powder using one set of dispersed-phase fields.

## Scope and outputs

Solve on a radial–axial cross-section `(r, z)`. Both phases have radial, axial and azimuthal velocities. All fields are independent of azimuth. This formulation captures centrifugal migration under swirl but cannot resolve asymmetric spray patterns or non-axisymmetric instabilities.

Report time histories of inlet and outlet flows, pressure drop, evaporation rate, outlet gas humidity and temperature, powder recovery and residual moisture. Save spatial fields of velocity, pressure, temperature, particle concentration and diameter. Reconstruct representative particle paths from the transient dispersed velocity field.

For each reporting interval, compare the change in chamber inventory with integrated net inflow and external sources. Check dry air, total water (liquid plus vapour), dry solids and energy separately. Include wall heat flow and any deposited material in the accounting. Internal transfers must cancel when the two phases are summed.

## Geometry and mesh

Keep the HTML editor, mesh generator and solver separate. The solver should accept a mesh and named patches without depending on the editor.

- **Editor.** Draw and move vertices in metres, close the chamber contour, name boundary segments and round-trip the coordinates and patch assignments through JSON. A piecewise-linear profile covers cylindrical sections, cones and contractions.
- **Boundaries.** Distinguish the axis, gas inlets, atomizer, walls and outlets. Assign gas and particle conditions independently. Allow inlet swirl for either phase. Support internal contours later for pipes and atomizer assemblies.
- **Mesh.** Use cell-centred finite volumes on an unstructured mesh, predominantly quadrilaterals with triangles where needed. Refine near the atomizer, air inlets and walls.

For a planar polygon of area `A` and centroid radius `r_c`, the revolved volume is `V = 2π r_c A`. For a straight edge of length `L` and midpoint radius `r_f`, the revolved face area is `S = 2π r_f L`. Use these weights for storage and fluxes. At the axis the face area vanishes. Enforce regularity there and avoid direct division by zero.

The earlier HTML prototype was described as supporting one contour, editable vertices, patch names and JSON import/export. It is absent from this project directory. Browser testing, geometry validation, internal obstacles and automatic meshing remain outstanding.

## Conservation equations

For each conserved density `q` in a fixed cell, discretize the integral balance

```text
d(V q)/dt + Σ_faces (S_f F_f) = V s_q
```

Here `F_f` is the outward normal flux per unit area, including relevant diffusive terms, and `s_q` is the volumetric source. Use a single shared flux with opposite signs in adjacent cells.

| Balance | Gas | Dispersed phase |
| --- | --- | --- |
| Mass and composition | Total gas mass and water vapour | Liquid water and dry solids |
| Number | — | Particle number per chamber volume |
| Momentum | Radial, axial and angular momentum | Independent radial, axial and angular momentum |
| Thermal state | Gas energy | Particle enthalpy |

Transport specific angular momentum `r u_θ` weighted by the corresponding phase mass density. Include centrifugal acceleration `u_θ²/r` in each radial balance and account for cylindrical pressure and stress terms consistently. Include gravity. Couple gas pressure and velocity iteratively.

## Droplet shrinkage and interphase exchange

Initially assume spherical particles, additive constituent volumes and unrestricted shrinkage. Let `N` be particle number per chamber volume, `C_l` and `C_s` the liquid and dry-solid masses per chamber volume, and `ρ_l` and `ρ_s` the intrinsic material densities. For a populated cell or size class, derive the volume-equivalent diameter from

```text
d = [6 (C_l/ρ_l + C_s/ρ_s) / (π N)]^(1/3)
```

Skip particle property evaluation in empty cells. Recompute diameter during evaporation and use it in drag, heat transfer and mass transfer. At zero liquid content, stop evaporation and continue transporting the remaining dry solids. Report the moisture basis explicitly, for example `C_l/C_s` on a dry basis where solids are present.

- Evaluate drag from the full three-component gas–particle slip. Apply equal and opposite forces.
- For an evaporation rate `E ≥ 0` per chamber volume, apply `−E` to liquid and `+E` to both total gas mass and its vapour component. Evaporation leaves dry mass and particle count unchanged for solids-bearing droplets.
- Transfer momentum with the evaporated mass. Couple convective heat transfer, vapour enthalpy and latent heat using a common energy reference so latent heat is counted once.

Later extensions may introduce multiple size classes, a critical moisture threshold for crust formation, limited shrinkage, porosity and internal moisture diffusion.

## Time integration and stiffness

1. Start from the accepted gas and particle fields. Choose the time step for transport accuracy and the macroscopic transient of interest.
2. Advance advection, diffusion and momentum implicitly with backward Euler. Use a PIMPLE-type pressure–velocity iteration for the gas.
3. Solve stiff exchange locally in each cell with backward Euler and Newton iterations using an analytic or automatically differentiated Jacobian. Couple both velocities for drag, both temperatures for heat exchange, and liquid mass, vapour, temperature and diameter for evaporation.
4. Recover temperatures, diameter and moisture from the updated state. Check non-negative inventories and discrete mass, momentum and energy exchange.
5. Check pressure and transport residuals and chamber balances. If splitting errors are significant, iterate transport and exchange over the same time interval from the saved old state. Reduce the step if convergence fails. Verify time-step sensitivity independently.

## Proposed implementation order

| Stage | Deliverable | Verification |
| --- | --- | --- |
| 1 | Geometry reader, patch validation and mesh metrics | Round-trip a cylinder and cone through JSON. Compare volumes and boundary areas with analytic values. |
| 2 | Transient gas flow and pressure coupling | Check mass balance and pressure drop against fully developed laminar pipe flow, then test prescribed swirl. |
| 3 | Inert particle transport and drag | Conserve number and solids. Compare uniform slip decay with the constant linear-drag solution. |
| 4 | Heat exchange, evaporation and shrinkage | In a closed cell, conserve total water and energy and recover the expected dry diameter. |
| 5 | Coupled dryer case | Track outlet moisture and pressure drop under mesh and time-step refinement. Check integrated balances through startup. |
| 6 | Material and wall models | Compare predictions with available drying, deposition and outlet measurements. |

## Decisions still open

- Programming language, numerical framework and mesh generator.
- Gas equation of state, compressibility treatment, thermal properties and turbulence closure.
- Single representative size or multiple classes, and the injected size distribution.
- Drag, heat-transfer and evaporation correlations, including material-specific drying and shrinkage kinetics.
- Wall heat loss, particle rebound, sticking and deposition.
- Reference case, inlet and feed data, pressure averaging convention and numerical acceptance tolerances.
