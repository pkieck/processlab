"""Axisymmetric k-epsilon closure and Eulerian particle dispersion."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .case import Case
from .transport import Stencil, operator, solve

if TYPE_CHECKING:
    from .flow import Flow, Momentum

C_MU, C1, C2 = 0.09, 1.44, 1.92
KAPPA = 0.41
FLOOR = 1e-12


def strain_squared(flow: "Momentum") -> torch.Tensor:
    """Twice S:S in cylindrical coordinates, including swirl and hoop strain.

    Parameters
    ----------
    flow : Momentum
        Flow with its cell velocities and inlet values.

    Returns
    -------
    torch.Tensor
        Squared strain rate of each cell, 1/s².
    """
    g = flow.g
    u = torch.stack((flow.uz, flow.ur, flow.ut), -1)
    side = u.new_zeros((*g.side.shape, 3))
    side[:, 1:-1] = torch.lerp(u[:, :-1], u[:, 1:], g.wr[:, None])
    side[:, 0, 0] = flow.uz[:, 0]
    dr = side.diff(dim=1) / g.width[..., None]
    # Subtract the actual radial shift between centers. At cone corners
    # neighboring cell slopes differ, even for rigid-body rotation.
    axial = u.new_zeros((*g.m.caps.shape, 3))
    axial[1:-1] = (u.diff(dim=0) - g.skew[..., None] * 0.5 * (dr[1:] + dr[:-1])) / g.zdist[
        1:-1, :, None
    ]
    inlet = flow.bc.clone()
    inlet[:, 2] /= g.m.radius[0] * g.m.centers
    axial[0] = (u[0] - inlet) / g.zdist[0] - g.cell_slope[0, :, None] * dr[0]
    dz = 0.5 * (axial[1:] + axial[:-1])
    zr, rr, tr = dr.unbind(-1)
    zz, rz, tz = dz.unbind(-1)
    normal = zz.square() + rr.square() + (flow.ur / g.r).square()
    return 2 * normal + (zr + rz).square() + (tr - flow.ut / g.r).square() + tz.square()


@dataclass(eq=False)
class TurbulenceFields:
    """Cell turbulence and wall values used by momentum and particle transport."""

    k: torch.Tensor
    epsilon: torch.Tensor
    nut: torch.Tensor
    inlet_nut: torch.Tensor
    y: torch.Tensor
    u_tau: torch.Tensor
    y_plus: torch.Tensor
    log_layer: torch.Tensor

    def wall_viscosity(self, nu: torch.Tensor) -> torch.Tensor:
        """Effective kinematic viscosity at the wall from the wall function.

        Parameters
        ----------
        nu : torch.Tensor
            Molecular kinematic viscosity of the outer cells, m²/s.

        Returns
        -------
        torch.Tensor
            Viscosity for the wall faces, m²/s.
        """
        factor = KAPPA * self.y_plus / (9.8 * self.y_plus.clamp_min(1)).log()
        return torch.where(self.log_layer, nu * factor, nu)

    def drop_diffusivity(self, tau: torch.Tensor, schmidt: float) -> torch.Tensor:
        """Turbulent diffusivity of the drops.

        Parameters
        ----------
        tau : torch.Tensor
            Response time of the drops, s.
        schmidt : float
            Schmidt number.

        Returns
        -------
        torch.Tensor
            Diffusivity of each cell, m²/s.
        """
        # A reduced response model. Inertial drops sample less of the eddy motion.
        eddy_time = 0.15 * self.k / self.epsilon
        return self.nut / (schmidt * (1 + tau / eddy_time))


class KEpsilon(TurbulenceFields):
    """State of the k-epsilon closure and its wall function.

    Parameters
    ----------
    flow : Flow
        Flow that carries the turbulence.
    case : Case
        Case with the inlet intensity and length scale.
    swirl : torch.Tensor
        Tangential inlet velocity of each ring, m/s.
    """

    def __init__(self, flow: "Flow", case: Case, swirl: torch.Tensor) -> None:
        g = flow.g
        speed2 = flow.bc[:, 0].square() + swirl.square()
        k, eps = torch.empty_like(speed2), torch.empty_like(speed2)
        for inlet in case.inlets:
            band = g.m.inlet_rings[inlet.name]
            k[band] = 1.5 * (inlet.intensity / 100) ** 2 * speed2[band]
            eps[band] = C_MU**0.75 * k[band].pow(1.5) / inlet.length_scale
        self.inlet_k = k.clamp_min(FLOOR)
        self.inlet_eps = eps.clamp_min(FLOOR)
        self.inlet_nut = C_MU * self.inlet_k.square() / self.inlet_eps
        self.k = self.inlet_k.expand_as(g.r).clone()
        self.epsilon = self.inlet_eps.expand_as(g.r).clone()
        self.y = g.rdist[:, -1] / (1 + g.slope[:, -1].square()).sqrt()
        self._update_wall(flow.mu[:, -1] / flow.rho[:, -1])

    def _update_wall(self, nu: torch.Tensor) -> None:
        """Set the wall-function values of the outer cells and the eddy viscosity.

        Parameters
        ----------
        nu : torch.Tensor
            Kinematic viscosity of the outer cells, m²/s.
        """
        # Smooth-wall equilibrium estimate in the first cell off the wall.
        self.u_tau = C_MU**0.25 * self.k[:, -1].sqrt()
        self.y_plus = self.u_tau * self.y / nu
        self.log_layer = self.y_plus > 11.5
        self.epsilon[:, -1] = torch.where(
            self.log_layer,
            self.u_tau**3 / (KAPPA * self.y),
            2 * nu * self.k[:, -1] / self.y.square(),
        ).clamp_min(FLOOR)
        self.nut = C_MU * self.k.square() / self.epsilon

    def advance(self, flow: "Flow", dt: float | torch.Tensor) -> None:
        """Step k and epsilon implicitly and update the wall values.

        Parameters
        ----------
        flow : Flow
            Flow with the current face fluxes.
        dt : float or torch.Tensor
            Time step, s.

        Raises
        ------
        ArithmeticError
            If the eddy viscosity is not finite.
        """
        g = flow.g
        # k and epsilon are per unit mass. Faces carry mass fluxes.
        mass, capacity = flow.mass, flow.capacity(dt)
        nu = flow.mu / flow.rho
        production = self.nut * strain_squared(flow)
        # Match production to the wall shear in the logarithmic layer.
        speed = torch.hypot(flow.uz[:, -1], flow.ur[:, -1])
        speed = torch.hypot(speed, flow.ut[:, -1])
        stress = self.wall_viscosity(nu[:, -1]) * speed / self.y
        production[:, -1] = torch.where(
            self.log_layer, stress * self.u_tau / (KAPPA * self.y), production[:, -1]
        )
        production = torch.minimum(production, 10 * self.epsilon)
        rate = self.epsilon / self.k

        def system(
            old: torch.Tensor,
            inlet: torch.Tensor,
            source: torch.Tensor,
            sink: torch.Tensor,
            sigma: float,
            fixed_wall: bool = False,
        ) -> tuple[Stencil, torch.Tensor]:
            # Implicit destruction and diffusion, lagged production and face flux.
            diffusion = g.diffusion(flow.mu + flow.rho * self.nut / sigma)
            matrix = operator(capacity + dt * mass * sink, dt, flow.z, flow.radial, *diffusion)
            rhs = mass * (old + dt * source)
            rhs[0] += dt * flow.inlet * inlet
            reservoir = (flow.inlet * inlet).sum() / flow.inlet.sum()
            rhs[-1] -= dt * flow.z[-1].clamp_max(0) * reservoir
            if fixed_wall:
                # The adjacent cell sees the lagged wall-function value.
                matrix.weights[:, -1, 1:] = 0
                matrix.weights[:, -1, 0] = mass[:, -1]
                rhs[:, -1] = mass[:, -1] * old[:, -1]
            return matrix, rhs

        # Both equations use lagged coefficients, so they are independent.
        k = system(self.k, self.inlet_k, production, rate, 1.0)
        epsilon = system(
            self.epsilon,
            self.inlet_eps,
            C1 * rate * production,
            C2 * rate,
            1.3,
            fixed_wall=True,
        )
        matrices, rhs = (k[0], epsilon[0]), (k[1], epsilon[1])
        old = torch.stack((self.k, self.epsilon), -1)
        new = solve(matrices, torch.stack(rhs, -1), old).clamp_min(FLOOR)
        self.k, self.epsilon = (a.contiguous() for a in new.unbind(-1))
        self._update_wall(nu[:, -1])
        if not torch.isfinite(self.nut).all():
            raise ArithmeticError(
                "Non-finite eddy viscosity. Check inlet turbulence and time step."
            )
