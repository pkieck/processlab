"""Banded Cholesky factorization for the symmetric pressure Poisson system."""

from typing import Any

import torch

from . import _sweep  # type: ignore[attr-defined]  # compiled module without stubs


class BandSolver:
    """Factor once per mesh and reuse the triangular solves for every step.

    Parameters
    ----------
    band : torch.Tensor
        Lower band of the symmetric matrix, one row per unknown.

    Raises
    ------
    ArithmeticError
        If the factorization fails.
    """

    def __init__(self, band: torch.Tensor) -> None:
        # Row k holds the lower triangle from column k - bandwidth to k.
        self.factor = band.contiguous()
        try:
            _sweep.band_factor(self.factor)
        except ValueError as exc:
            raise ArithmeticError(f"{exc}. Check the mesh.") from exc

    def solve(self, rhs: torch.Tensor) -> torch.Tensor:
        """Solve the factored system for one right-hand side.

        Parameters
        ----------
        rhs : torch.Tensor
            Right-hand side of any shape with one value per unknown.

        Returns
        -------
        torch.Tensor
            Solution in the shape of rhs.
        """
        if rhs.requires_grad:
            return _Solve.apply(rhs, self)
        x = rhs.flatten().clone()
        _sweep.band_solve(self.factor, x)
        return x.view(rhs.shape)


class _Solve(torch.autograd.Function):
    """The same solve for automatic differentiation. The matrix is symmetric and fixed."""

    @staticmethod
    def forward(ctx: Any, rhs: torch.Tensor, solver: BandSolver) -> torch.Tensor:
        """Solve and keep the solver for the backward pass.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        rhs : torch.Tensor
            Right-hand side.
        solver : BandSolver
            Factored matrix.

        Returns
        -------
        torch.Tensor
            Solution.
        """
        ctx.solver = solver
        return solver.solve(rhs.detach())

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Solve the same system for the gradient.

        Parameters
        ----------
        ctx : Any
            Autograd context.
        grad : torch.Tensor
            Gradient with respect to the solution.

        Returns
        -------
        tuple
            Gradient with respect to rhs, and None for the solver.
        """
        return ctx.solver.solve(grad), None
