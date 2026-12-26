"""Transient low-Mach axisymmetric Navier–Stokes on a body-fitted FV mesh.

The gas is an ideal gas at ambient pressure. Faces carry mass fluxes, so the
pressure equation keeps constant coefficients while the density varies.
"""

from dataclasses import dataclass
from math import pi
from typing import cast

import torch

from .case import Case
from .linear import BandSolver
from .mesh import Mesh
from .physics import GRAVITY, density, tangent, viscosity
from .transport import Stencil, divergence, operator, solve
from .turbulence import KEpsilon, TurbulenceFields


def avg(a: torch.Tensor) -> torch.Tensor:
    """Mean of neighbouring entries along the first dimension.

    Parameters
    ----------
    a : torch.Tensor
        Values with at least two rows.

    Returns
    -------
    torch.Tensor
        One row fewer than the input.
    """
    return 0.5 * (a[1:] + a[:-1])


class Geometry:
    """Distances and weights of the mesh used by the flow operators.

    Parameters
    ----------
    m : Mesh
        The mesh.
    """

    def __init__(self, m: Mesh) -> None:
        self.m = m
        self.r = m.mid_radius[:, None] * m.centers
        self.slope = (m.radius.diff() / m.z.diff())[:, None] * m.x
        self.side = 2 * pi * m.mid_radius[:, None] * m.x * m.z.diff()[:, None]
        self.dz = m.z.diff()[:, None]
        self.dr = self.r.diff(dim=1)
        self.zdist = torch.cat((self.dz[:1] / 2, avg(self.dz), self.dz[-1:] / 2))
        self.rdist = torch.cat(
            (self.r[:, :1], self.dr, m.mid_radius[:, None] - self.r[:, -1:]), 1
        )
        self.skew = self.r.diff(dim=0)
        self.wz = self.dz[:-1] / (self.dz[:-1] + self.dz[1:])
        self.wr = m.x.diff()[:-1] / (m.x.diff()[:-1] + m.x.diff()[1:])
        self.cell_slope = 0.5 * (self.slope[:, :-1] + self.slope[:, 1:])
        self.width = m.mid_radius[:, None] * m.x.diff()

    def diffusion(self, coefficient: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Two-point scalar conductances with zero external diffusive flux.

        Parameters
        ----------
        coefficient : torch.Tensor
            Cell values of the diffusion coefficient.

        Returns
        -------
        z : torch.Tensor
            Conductances of the axial faces.
        r : torch.Tensor
            Conductances of the radial faces.
        """
        z = torch.zeros_like(self.m.caps)
        r = torch.zeros_like(self.side)
        z[1:-1] = torch.lerp(coefficient[:-1], coefficient[1:], self.wz)
        r[:, 1:-1] = torch.lerp(coefficient[:, :-1], coefficient[:, 1:], self.wr)
        return z * self.m.caps / self.zdist, r * self.side * (
            1 + self.slope.square()
        ) / self.rdist

    def flux(self, uz: torch.Tensor, ur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Interpolate physical cell vectors onto oriented face area vectors.

        Parameters
        ----------
        uz : torch.Tensor
            Axial component in each cell.
        ur : torch.Tensor
            Radial component in each cell.

        Returns
        -------
        z : torch.Tensor
            Fluxes of the axial faces.
        r : torch.Tensor
            Fluxes of the radial faces.
        """
        z = torch.zeros_like(self.m.caps)
        r = torch.zeros_like(self.side)
        z[1:-1] = torch.lerp(uz[:-1], uz[1:], self.wz)
        z[-1] = uz[-1]
        z *= self.m.caps
        normal = torch.lerp(ur[:, :-1], ur[:, 1:], self.wr)
        normal -= self.slope[:, 1:-1] * torch.lerp(uz[:, :-1], uz[:, 1:], self.wr)
        r[:, 1:-1] = self.side[:, 1:-1] * normal
        return z, r

    def gradient_flux(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrated pressure gradients on caps and sloping sides.

        At constant fractional radius the axial pressure difference contains
        a radial displacement. Subtract it, then use the transpose correction
        on side faces so the pressure operator stays symmetric.

        Parameters
        ----------
        p : torch.Tensor
            Cell pressure or potential.

        Returns
        -------
        z : torch.Tensor
            Gradient fluxes of the axial faces.
        r : torch.Tensor
            Gradient fluxes of the radial faces.
        """
        g = self
        z = torch.zeros_like(g.m.caps)
        r = torch.zeros_like(g.side)
        gr = p.diff(dim=1) / g.dr
        center = torch.zeros_like(p)
        center[:, :-1] += 0.5 * gr
        center[:, 1:] += 0.5 * gr
        z[1:-1] = p.diff(dim=0) - g.skew * avg(center)
        z[-1] = -p[-1]
        z *= g.m.caps / g.zdist
        shift = g.skew * z[1:-1] * 0.5
        adjoint = torch.zeros_like(p)
        adjoint[1:] += shift
        adjoint[:-1] += shift
        r[:, 1:-1] = g.side[:, 1:-1] * gr - 0.5 * (adjoint[:, 1:] + adjoint[:, :-1]) / g.dr
        return z, r


class Projection:
    """Pressure Poisson solve with a fixed inlet mass flux and zero gauge outlet.

    Parameters
    ----------
    g : Geometry
        Mesh geometry.
    """

    def __init__(self, g: Geometry) -> None:
        self.g = g
        # The linear stencil has three rows and five columns. Probe the
        # residue classes to assemble the lower band without an N² array.
        nz, nr = g.r.shape
        i, j = torch.arange(nz)[:, None], torch.arange(nr)
        width = nr + 2
        band = g.r.new_zeros(nz, nr, width + 1)
        for a in range(3):
            for b in range(5):
                p = ((i % 3 == a) & (j % 5 == b)).to(g.r)
                z, r = g.gradient_flux(p)
                row = (a - i + 1) % 3 - 1
                column = j + (b - j + 2) % 5 - 2
                offset = row * nr + column - j
                lower = (offset <= 0) & (i + row >= 0) & (column >= 0) & (column < nr)
                y, x = lower.nonzero(as_tuple=True)
                band[y, x, width + offset[y, x]] = -divergence(z, r)[y, x]
        self.poisson = BandSolver(band.view(nz * nr, width + 1))

    def project(
        self,
        mz: torch.Tensor,
        mr: torch.Tensor,
        inlet: torch.Tensor,
        dt: float | torch.Tensor,
        previous: tuple[torch.Tensor, torch.Tensor] | None = None,
        source: float | torch.Tensor = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project cell momentum densities onto face mass fluxes.

        source (kg/s) is the net outflow each cell must have.

        Parameters
        ----------
        mz : torch.Tensor
            Axial momentum density of each cell, or its increment.
        mr : torch.Tensor
            Radial momentum density of each cell, or its increment.
        inlet : torch.Tensor
            Inlet mass flow of each ring, kg/s.
        dt : float or torch.Tensor
            Time step, s.
        previous : tuple of torch.Tensor, optional
            Face mass fluxes to add the momentum increments to.
        source : float or torch.Tensor, optional
            Net outflow required of each cell, kg/s.

        Returns
        -------
        z : torch.Tensor
            Axial face mass fluxes, kg/s.
        r : torch.Tensor
            Radial face mass fluxes, kg/s.
        pressure : torch.Tensor
            Pressure correction, Pa.
        correction : torch.Tensor
            Cell pressure gradient times dt, axial and radial in the last dimension.
        """
        g = self.g
        z, r = g.flux(mz, mr)
        if previous is not None:
            z += previous[0]
            r += previous[1]
        z[0] = inlet
        rhs = source - divergence(z, r)
        # Potential is dt * p. The same correction is shared by
        # adjacent cells, including when a face switches flow direction.
        phi = self.poisson.solve(rhs)
        gz, gr = self.g.gradient_flux(phi)
        z -= gz
        r -= gr
        axial = gz / g.m.caps
        axial[0] = axial[1]
        radial = phi.diff(dim=1) / g.dr
        dr = torch.zeros_like(phi)
        dr[:, 1:] += 0.5 * radial
        dr[:, :-1] += 0.5 * radial
        dr[:, -1] += 0.5 * radial[:, -1]
        correction = torch.stack((avg(axial), dr), -1)
        return z, r, phi / dt, correction


@dataclass(eq=False)
class Momentum:
    """Gas fields for the momentum balance on one mesh."""

    g: Geometry
    u: torch.Tensor
    rho: torch.Tensor
    mass: torch.Tensor
    mu: torch.Tensor
    inlet: torch.Tensor
    inlet_rho: torch.Tensor
    inlet_mu: torch.Tensor
    bc: torch.Tensor
    reference: torch.Tensor
    z: torch.Tensor
    radial: torch.Tensor
    turb: TurbulenceFields | None

    def __post_init__(self) -> None:
        """Compute the face viscosities for these fields."""
        self.r = self.g.r
        self._update_diffusion()

    def _update_diffusion(self) -> None:
        """One shared viscosity per face, frozen over the momentum substeps."""
        g = self.g
        # Dynamic viscosities (Pa s), molecular plus eddy.
        nu = self.mu
        inlet, wall = self.inlet_mu, nu[:, -1]
        if self.turb is not None:
            wall = self.turb.wall_viscosity(wall / self.rho[:, -1]) * self.rho[:, -1]
            inlet = inlet + self.inlet_rho * self.turb.inlet_nut
            nu = nu + self.rho * self.turb.nut
        self.nu = nu
        z = torch.lerp(nu[:-1], nu[1:], g.wz)
        z = torch.cat((inlet[None], z, nu[-1:]))
        self.side_nu = torch.lerp(nu[:, :-1], nu[:, 1:], g.wr)
        r = torch.cat((nu[:, :1], self.side_nu, wall[:, None]), dim=1)
        self.dz = z * g.m.caps / g.zdist
        self.dz[-1] = 0  # open outflow, zero normal viscous traction
        self.dr = r * g.side * (1 + g.slope.square()) / g.rdist
        self.dnu_r = r.diff(dim=1) / g.width
        self.dnu_z = z.diff(dim=0) / g.dz - g.cell_slope * self.dnu_r

    @property
    def uz(self) -> torch.Tensor:
        """Axial gas velocity.

        Returns
        -------
        torch.Tensor
            Cell values, m/s.
        """
        return self.u[..., 0]

    @property
    def ur(self) -> torch.Tensor:
        """Radial gas velocity.

        Returns
        -------
        torch.Tensor
            Cell values, m/s.
        """
        return self.u[..., 1]

    @property
    def ut(self) -> torch.Tensor:
        """Tangential gas velocity.

        Returns
        -------
        torch.Tensor
            Cell values, m/s.
        """
        return self.u[..., 2] / self.r

    def volume_flux(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Face volume flows (m³/s) of the gas.

        Returns
        -------
        z : torch.Tensor
            Axial face volume flows.
        r : torch.Tensor
            Radial face volume flows.
        """
        g, rho = self.g, self.rho
        z = torch.cat((self.inlet_rho[None], torch.lerp(rho[:-1], rho[1:], g.wz), rho[-1:]))
        r = torch.lerp(rho[:, :-1], rho[:, 1:], g.wr)
        r = torch.cat((rho[:, :1], r, rho[:, -1:]), 1)
        return self.z / z, self.radial / r

    def _sources(self) -> torch.Tensor:
        """Explicit momentum sources of one substep.

        Returns
        -------
        torch.Tensor
            Axial, radial and angular momentum sources of each cell.
        """
        g = self.g
        # Cylindrical vector Laplacian and centrifugal acceleration.
        source = torch.zeros_like(self.u)
        source[..., 0] = GRAVITY * (self.mass - self.reference * g.m.volume)
        source[..., 1] = self.mass * self.ut.square() / self.r
        if self.turb is None:
            source[..., 1] -= g.m.volume * self.nu * self.ur / self.r.square()
        # Deferred cross derivatives on the body-fitted grid. The implicit
        # part contains the diagonal terms of the transformed Laplacian.
        radial = self.u.diff(dim=1) / g.dr[..., None]
        axial = self.u.diff(dim=0) / g.zdist[1:-1, :, None]
        gr = torch.zeros_like(self.u)
        gr[:, 1:] += 0.5 * radial
        gr[:, :-1] += 0.5 * radial
        gr[:, -1] -= 0.5 * self.u[:, -1] / g.rdist[:, -1, None]
        gs = torch.zeros_like(self.u)
        gs[1:] += 0.5 * axial
        gs[:-1] += 0.5 * axial
        # With variable viscosity the symmetric stress also contributes
        # (grad u)^T grad nu in the meridional momentum equations.
        shear = self.dnu_z * gr[..., 0] + self.dnu_r * gr[..., 1]
        axial_stress = self.dnu_z * gs[..., 0] + self.dnu_r * gs[..., 1]
        source[..., 0] += g.m.volume * (axial_stress - g.cell_slope * shear)
        source[..., 1] += g.m.volume * shear
        zcorr = -(self.dz[1:-1] * g.skew)[..., None] * avg(gr)
        rcorr = (
            -(self.side_nu * g.side[:, 1:-1] * g.slope[:, 1:-1])[..., None]
            * 0.5
            * (gs[:, 1:] + gs[:, :-1])
        )
        # Angular diffusion is div(nu (grad L - 2 L/r e_r)), L = r u_theta.
        if self.turb is None:
            rcorr[..., 2] -= (
                2 * pi * self.side_nu * g.dz * (self.u[:, 1:, 2] + self.u[:, :-1, 2])
            )
        source[:-1] += zcorr
        source[1:] -= zcorr
        source[:, :-1] += rcorr
        source[:, 1:] -= rcorr
        source[0] += (self.inlet + self.dz[0])[:, None] * self.bc
        return source


class Flow(Momentum):
    """Cell velocities and angular momentum, with conservative face mass fluxes.

    Parameters
    ----------
    m : Mesh
        The mesh.
    c : Case
        Case with inlets and the turbulence choice.
    """

    turb: KEpsilon | None

    def __init__(self, m: Mesh, c: Case) -> None:
        self.g = g = Geometry(m)
        self.r = g.r
        self.projection = Projection(g)
        # Prescribe only inlet values. Integrate the inlet parabola over each ring.
        weights = m.x.square().diff() * ((1 - m.x[:-1] ** 2) + (1 - m.x[1:] ** 2))
        self.rate = torch.empty_like(weights)
        temperature = torch.empty_like(weights)
        humidity = torch.empty_like(weights)
        swirl = torch.empty_like(weights)
        for inlet in c.inlets:
            band = m.inlet_rings[inlet.name]
            temperature[band] = inlet.air_temp
            humidity[band] = inlet.humidity
            self.rate[band] = inlet.air * weights[band] / weights[band].sum()
            rim: float | torch.Tensor = inlet.swirl
            if inlet.swirl_angle is not None:
                rho = density(inlet.air_temp, inlet.humidity)
                bulk = inlet.air * (1 + inlet.humidity) / (rho * m.patches[inlet.name].sum())
                rim = bulk * tangent(inlet.swirl_angle)
            swirl[band] = rim * m.centers[band] / inlet.outer
        # rate is dry air, inlet is all gas (kg/s per ring).
        self.inlet = self.rate * (1 + humidity)
        self.inlet_rho = density(temperature, humidity)
        # Buoyancy is measured against the mixed inlet gas.
        self.reference = self.inlet.sum() / (self.inlet / self.inlet_rho).sum()
        self.rho = self.inlet_rho.expand_as(self.r).clone()
        self.mass = self.rho * m.volume
        self.excess = torch.zeros_like(self.mass)
        speed = self.inlet / (self.inlet_rho * m.caps[0])
        self.bc = torch.stack(
            (speed, torch.zeros_like(speed), m.radius[0] * m.centers * swirl), -1
        )

        # Impulsive start: only the inlet flux is known. Project from rest,
        # discarding the startup impulse rather than reporting it as static pressure.
        self.u = self.r.new_zeros((*self.r.shape, 3))
        self.z, self.radial, _, correction = self.projection.project(
            self.uz, self.ur, self.inlet, 1.0
        )
        self.reconstruct()
        self.grad = torch.zeros_like(correction)
        self.pressure = torch.zeros_like(m.volume)
        self.drop = 0.0
        self.inlet_mu = viscosity(temperature)
        self.mu = viscosity(temperature.expand_as(self.r))
        self.turb = KEpsilon(self, c, swirl) if c.turbulence == "k-epsilon" else None
        self._update_diffusion()

    def set_gas(self, mass: torch.Tensor, excess: torch.Tensor) -> None:
        """Take the cell gas masses (kg) and the mass each must shed (kg/s).

        Parameters
        ----------
        mass : torch.Tensor
            Gas mass of each cell, kg.
        excess : torch.Tensor
            Mass rate each cell must shed, kg/s.
        """
        self.mass, self.excess = mass, excess
        self.rho = mass / self.g.m.volume
        self.reconstruct()

    def capacity(self, dt: float | torch.Tensor) -> torch.Tensor:
        """Cell masses after a step of the current fluxes, for advective transport.

        Parameters
        ----------
        dt : float or torch.Tensor
            Time step, s.

        Returns
        -------
        torch.Tensor
            Gas mass of each cell, kg.
        """
        return self.mass - dt * divergence(self.z, self.radial)

    def reconstruct(self) -> None:
        """Cell velocities from the face mass fluxes and the cell densities."""
        g = self.g
        mz = avg(self.z / g.m.caps)
        mr = torch.zeros_like(g.side)
        mr[:, 1:-1] = self.radial[:, 1:-1] / g.side[:, 1:-1] + g.slope[:, 1:-1] * torch.lerp(
            mz[:, :-1], mz[:, 1:], g.wr
        )
        self.u[..., 0] = mz / self.rho
        self.u[..., 1] = 0.5 * (mr[:, 1:] + mr[:, :-1]) / self.rho

    def step(self, dt: float | torch.Tensor, reaction: torch.Tensor | None = None) -> None:
        """Advance turbulence and momentum by one time step, in substeps if needed.

        Parameters
        ----------
        dt : float or torch.Tensor
            Time step, s.
        reaction : torch.Tensor, optional
            Velocity change of the gas from drag over this step.

        Raises
        ------
        ArithmeticError
            If the projection fails or too many substeps are needed.
        """
        if self.turb is not None:
            self.turb.advance(self, dt)
        self._update_diffusion()
        # Resolve the rotation of the innermost rings and explicit curvature
        # terms even when the requested reporting step is much larger.
        force = 0.0 if reaction is None else reaction / dt
        # Typed as floats. Under automatic differentiation dt, rate and remaining
        # may be scalar tensors.
        remaining = cast(float, dt)
        for _ in range(64):
            rates = self.ut.abs() / self.r
            if self.turb is None:
                rates += self.nu / (self.rho * self.r.square())
            peak = rates.max()
            # The substep is part of the graph under automatic differentiation.
            rate = cast(float, peak if peak.requires_grad else peak.item())
            h = min(remaining, 0.8 / max(rate, 1e-12))
            self._advance(h, force)
            if not torch.isfinite(self.u).all() or self.continuity > 1e-9:
                raise ArithmeticError("Flow projection failed. Check mesh and time step.")
            remaining = remaining - h
            if remaining <= 1e-12 * dt:
                return
        raise ArithmeticError(
            "Excessive rotation or diffusion near the axis. Reduce the time step."
        )

    def _momentum_matrices(self, dt: float | torch.Tensor) -> list[Stencil]:
        """One shared matrix, or one each for axial, radial and angular momentum.

        Parameters
        ----------
        dt : float or torch.Tensor
            Substep, s.

        Returns
        -------
        list of Stencil
            One or three implicit matrices.
        """
        volume = self.capacity(dt)
        args = dt, self.z, self.radial, self.dz, self.dr
        axial = operator(volume, *args)
        if self.turb is None:
            return [axial]

        # With large eddy viscosity, explicit curvature terms would require
        # substeps of order r²/nu. Include them in the two affected stencils.
        radial = operator(volume + dt * self.g.m.volume * self.nu / self.r.square(), *args)
        angular = operator(volume, *args)
        # Face torque is proportional to r² d(L/r²)/dr. Use r_left*r_right
        # for r² so rigid rotation has zero shear, even on nonuniform rings.
        w = angular.weights
        area_nu = dt * self.side_nu * self.g.side[:, 1:-1]
        outward = area_nu / self.r[:, :-1]
        inward = area_nu / self.r[:, 1:]
        w[:, :-1, 0] += outward
        w[:, 1:, 3] += outward
        w[:, 1:, 0] -= inward
        w[:, :-1, 4] -= inward
        return [axial, radial, angular]

    def _advance(self, dt: float | torch.Tensor, force: float | torch.Tensor) -> None:
        """Advance momentum and pressure by one substep.

        Parameters
        ----------
        dt : float or torch.Tensor
            Substep, s.
        force : float or torch.Tensor
            Acceleration of the gas from drag.
        """
        g = self.g
        volume = g.m.volume
        rho = self.rho[..., None]
        rhs = self.mass[..., None] * (self.u + dt * force) + dt * self._sources()
        matrices = self._momentum_matrices(dt)
        # Two pressure–velocity iterations at fixed advecting flux. Reuse
        # the same momentum matrices and old-time state in both solves.
        predicted = self.u.clone()
        predicted[..., :2] -= dt * self.grad / rho
        for _ in range(2):
            b = rhs.clone()
            b[..., :2] -= dt * volume[..., None] * self.grad
            predicted = solve(matrices, b, predicted)
            star = predicted.clone()
            # Remove the cell pressure correction before interpolating.
            # Apply direct face pressure differences in the projection.
            star[..., :2] += dt * self.grad / rho
            z, radial, self.pressure, delta = self.projection.project(
                self.rho * (star[..., 0] - self.uz),
                self.rho * (star[..., 1] - self.ur),
                self.inlet,
                dt,
                (self.z, self.radial),
                self.excess,
            )
            self.grad = delta / dt
        self.z, self.radial = z, radial
        self.u = star
        self.reconstruct()
        inlet_p = self.pressure[0] - 0.5 * g.dz[0] * self.grad[0, :, 0]
        self.drop = ((inlet_p * g.m.caps[0]).sum() / g.m.caps[0].sum()).item()

    @property
    def continuity(self) -> float:
        """Largest cell mass imbalance relative to the total inlet flow.

        Returns
        -------
        float
            Relative imbalance.
        """
        net = divergence(self.z, self.radial) - self.excess
        return (net.abs().max() / self.inlet.sum()).item()
