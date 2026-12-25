"""Finite-volume operators. Positive face flow points down or toward the wall."""

from collections.abc import Sequence
from typing import Any

import torch

from . import _sweep  # type: ignore[attr-defined]  # compiled module without stubs


class Stencil:
    """Five coefficients per cell. All components share one transport matrix.

    Parameters
    ----------
    weights : torch.Tensor
        Coefficients of shape [axial, radial, 5]: the diagonal, then the couplings to the
        previous row, next row, previous ring and next ring.
    """

    def __init__(self, weights: torch.Tensor) -> None:
        self.weights = weights

    def solve(self, rhs: torch.Tensor, guess: torch.Tensor | None = None) -> torch.Tensor:
        """Solve all components with this matrix.

        Parameters
        ----------
        rhs : torch.Tensor
            Right-hand side of shape [axial, radial, component].
        guess : torch.Tensor, optional
            Starting field for the iteration.

        Returns
        -------
        torch.Tensor
            Solution in the shape of rhs.
        """
        return solve([self], rhs, guess)


def solve(
    matrices: Sequence[Stencil], rhs: torch.Tensor, guess: torch.Tensor | None = None
) -> torch.Tensor:
    """Solve all components with one shared matrix, or each with its own.

    A nearby field as the guess saves sweeps. It does not affect the tolerance.

    Parameters
    ----------
    matrices : sequence of Stencil
        One shared stencil, or one per component.
    rhs : torch.Tensor
        Right-hand side of shape [axial, radial, component].
    guess : torch.Tensor, optional
        Starting field for the iteration.

    Returns
    -------
    torch.Tensor
        Solution in the shape of rhs.
    """
    weights = [m.weights for m in matrices]
    if rhs.requires_grad or any(w.requires_grad for w in weights):
        guess = None if guess is None else guess.detach()
        return _Solve.apply(guess, rhs, *weights)
    return _solve(weights, rhs, guess)


def _solve(
    weights: Sequence[torch.Tensor], rhs: torch.Tensor, guess: torch.Tensor | None = None
) -> torch.Tensor:
    """Run the compiled sweeps without automatic differentiation.

    Parameters
    ----------
    weights : sequence of torch.Tensor
        Stencil coefficients of each matrix.
    rhs : torch.Tensor
        Right-hand side.
    guess : torch.Tensor, optional
        Starting field. Zero if omitted.

    Returns
    -------
    torch.Tensor
        Solution in the shape of rhs.

    Raises
    ------
    ArithmeticError
        If the sweeps do not converge.
    """
    rhs = rhs.contiguous()
    x = torch.zeros_like(rhs) if guess is None else guess.contiguous().clone()
    # Check each component against its own RHS norm, including trace species.
    if _sweep.solve([w.contiguous() for w in weights], rhs, x, 4096, 1e-14) < 0:
        raise ArithmeticError("Transport did not converge. Reduce the time step.")
    return x


def transposed(weights: torch.Tensor) -> torch.Tensor:
    """Stencil of the transposed matrix: each neighbour's coupling back to the cell.

    Parameters
    ----------
    weights : torch.Tensor
        Stencil coefficients of shape [axial, radial, 5].

    Returns
    -------
    torch.Tensor
        Coefficients of the transposed matrix.
    """
    t = torch.zeros_like(weights)
    t[..., 0] = weights[..., 0]
    t[1:, :, 1] = weights[:-1, :, 2]
    t[:-1, :, 2] = weights[1:, :, 1]
    t[:, 1:, 3] = weights[:, :-1, 4]
    t[:, :-1, 4] = weights[:, 1:, 3]
    return t


class _Solve(torch.autograd.Function):
    """The same solve for automatic differentiation.

    With A x = b, a gradient g of x gives the gradient y of b from the
    transposed system A' y = g, and -y x' for the matrix.
    """

    @staticmethod
    def forward(
        ctx: Any, guess: torch.Tensor | None, rhs: torch.Tensor, *weights: torch.Tensor
    ) -> torch.Tensor:
        """Solve and save what the backward pass needs.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        guess : torch.Tensor or None
            Starting field.
        rhs : torch.Tensor
            Right-hand side.
        *weights : torch.Tensor
            Stencil coefficients of each matrix.

        Returns
        -------
        torch.Tensor
            Solution.
        """
        x = _solve(weights, rhs, guess)
        ctx.save_for_backward(x, *weights)
        return x

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Solve the transposed system for the gradients.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        grad : torch.Tensor
            Gradient with respect to the solution.

        Returns
        -------
        tuple
            None for the guess, the gradient of rhs, and one gradient per matrix.
        """
        x, *weights = ctx.saved_tensors
        y = _solve([transposed(w) for w in weights], grad)
        # Row sums over the fields that share a matrix.
        # The neighbour's value beside each cell. Rolled-in edges meet zero weights.
        shifts = ((1, 0), (-1, 0), (0, 1), (0, -1))
        beside = [y * torch.roll(x, shift, (0, 1)) for shift in shifts]
        products = torch.stack([-y * x, *beside], -2)  # [axial, radial, coefficient, field]
        slopes = [products.sum(-1)] if len(weights) == 1 else list(products.unbind(-1))
        # The matrix never reads the couplings across the boundary.
        for slope in slopes:
            slope[0, :, 1] = slope[-1, :, 2] = 0
            slope[:, 0, 3] = slope[:, -1, 4] = 0
        return None, y, *slopes


def divergence(z: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Net outgoing volume per second in each cell, before dividing by volume.

    Parameters
    ----------
    z : torch.Tensor
        Axial face flows, positive downwards.
    r : torch.Tensor
        Radial face flows, positive towards the wall.

    Returns
    -------
    torch.Tensor
        Net outflow of each cell, in the units of the face flows.
    """
    return z.diff(dim=0) + r.diff(dim=1)


def outgoing(z: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Total outward flow across all four faces of each cell.

    Parameters
    ----------
    z : torch.Tensor
        Axial face flows, positive downwards.
    r : torch.Tensor
        Radial face flows, positive towards the wall.

    Returns
    -------
    torch.Tensor
        Outflow of each cell, in the units of the face flows.
    """
    return (
        z[1:].clamp_min(0)
        - z[:-1].clamp_max(0)
        + r[:, 1:].clamp_min(0)
        - r[:, :-1].clamp_max(0)
    )


def operator(
    volume: torch.Tensor,
    dt: float | torch.Tensor,
    z: torch.Tensor,
    r: torch.Tensor,
    dz: torch.Tensor | None = None,
    dr: torch.Tensor | None = None,
) -> Stencil:
    """Backward Euler upwind, with optional face diffusion.

    Solves for intensive fields. The RHS contains old cell inventories and
    integrated sources. Prescribed inflow values enter through those sources.

    Parameters
    ----------
    volume : torch.Tensor
        Capacity of each cell, the diagonal inertia term (volume or mass).
    dt : float or torch.Tensor
        Time step, s.
    z : torch.Tensor
        Axial face flows.
    r : torch.Tensor
        Radial face flows.
    dz : torch.Tensor, optional
        Diffusive conductances of the axial faces. Give both dz and dr, or neither.
    dr : torch.Tensor, optional
        Diffusive conductances of the radial faces.

    Returns
    -------
    Stencil
        The implicit matrix.
    """
    if any(a is not None and a.requires_grad for a in (volume, z, r, dz, dr)):
        return Stencil(_assemble(volume, dt, z, r, dz, dr))
    weights = volume.new_empty((*volume.shape, 5))
    _sweep.assemble(volume, dt, z, r, dz, dr, weights)
    return Stencil(weights)


def _assemble(
    volume: torch.Tensor,
    dt: float | torch.Tensor,
    z: torch.Tensor,
    r: torch.Tensor,
    dz: torch.Tensor | None,
    dr: torch.Tensor | None,
) -> torch.Tensor:
    """Assemble the coefficients of _sweep.assemble as differentiable tensor operations.

    Parameters
    ----------
    volume : torch.Tensor
        Capacity of each cell.
    dt : float or torch.Tensor
        Time step, s.
    z : torch.Tensor
        Axial face flows.
    r : torch.Tensor
        Radial face flows.
    dz : torch.Tensor or None
        Diffusive conductances of the axial faces.
    dr : torch.Tensor or None
        Diffusive conductances of the radial faces.

    Returns
    -------
    torch.Tensor
        Stencil coefficients of shape [axial, radial, 5].
    """
    if dz is None:
        dz, dr = torch.zeros_like(z), torch.zeros_like(r)
    assert dr is not None  # given together with dz
    spread = dz[:-1] + dz[1:] + dr[:, :-1] + dr[:, 1:]
    pad = torch.nn.functional.pad
    # No coupling across the boundary faces.
    return torch.stack(
        (
            volume + dt * (outgoing(z, r) + spread),
            dt * pad((z.clamp_min(0) + dz)[1:-1], (0, 0, 1, 0)),
            dt * pad(((-z).clamp_min(0) + dz)[1:-1], (0, 0, 0, 1)),
            dt * pad((r.clamp_min(0) + dr)[:, 1:-1], (1, 0)),
            dt * pad(((-r).clamp_min(0) + dr)[:, 1:-1], (0, 1)),
        ),
        -1,
    )


def transport(
    inventory: torch.Tensor,
    volume: torch.Tensor,
    dt: float | torch.Tensor,
    z: torch.Tensor,
    r: torch.Tensor,
    source: torch.Tensor | None = None,
    backflow: torch.Tensor | None = None,
    diffusion: Sequence[torch.Tensor] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transport all components with the same signed flux. Return net discharge.

    Parameters
    ----------
    inventory : torch.Tensor
        Cell contents of shape [axial, radial, component]. With a source or backflow the
        input is copied, not changed.
    volume : torch.Tensor
        Capacity of each cell at the end of the step.
    dt : float or torch.Tensor
        Time step, s.
    z : torch.Tensor
        Axial face flows.
    r : torch.Tensor
        Radial face flows.
    source : torch.Tensor, optional
        Rate added to the first row.
    backflow : torch.Tensor, optional
        Intensive values of the flow that enters through the outlet.
    diffusion : sequence of torch.Tensor, optional
        Axial and radial diffusive conductances.

    Returns
    -------
    inventory : torch.Tensor
        Cell contents after the step.
    discharge : torch.Tensor
        Net amount that left through the outlet in this step, per ring.
    """
    rhs = inventory.clone() if source is not None or backflow is not None else inventory
    if source is not None:
        rhs[0] += dt * source
    incoming: float | torch.Tensor = 0
    if backflow is not None:
        incoming = -dt * z[-1, :, None].clamp_max(0) * backflow
        rhs[-1] += incoming
    old = inventory / volume[..., None]
    density = operator(volume, dt, z, r, *diffusion).solve(rhs, old)
    discharge = dt * z[-1, :, None].clamp_min(0) * density[-1] - incoming
    return density * volume[..., None], discharge
