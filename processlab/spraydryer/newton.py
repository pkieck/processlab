"""Sparse Jacobian and pseudo-transient Newton iteration for the spray dryer."""

from collections.abc import Callable, Iterator, Sequence
from math import isfinite
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
import torch
from scipy.sparse import coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import splu

from .case import Case
from .mesh import FP, Mesh
from .model import Dryer
from .residual import Residual

REACH = 2  # cells between an unknown and the furthest balance that reads it


class Newton(Residual):
    """Solve the steady balances on a single mesh.

    Parameters
    ----------
    mesh : Mesh
        Computational grid.
    case : Case
        Operating conditions and model settings.
    """

    def __init__(self, mesh: Mesh, case: Case) -> None:
        super().__init__(mesh, case)
        self.x: torch.Tensor = None  # type: ignore[assignment]  # set by iterate()
        self.iterations = 0
        self.residual_norm = float("inf")
        self._factor: Any = None  # SuperLU of the scaled Jacobian at the solution

    def _probes(self, shape: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Balances far enough apart to share one backward pass, and where each one reads.

        Parameters
        ----------
        shape : sequence of int
            Shape of the state.

        Returns
        -------
        cells : torch.Tensor
            Flat index of the probed cell within reach of each cell, or -1.
        masks : torch.Tensor
            One mask of probed cells per pass.
        """
        nz, nr, _ = shape
        width = 2 * REACH + 1
        i, j = torch.arange(nz)[:, None], torch.arange(nr)[None, :]
        cells, masks = [], []
        for a in range(width):
            for b in range(width):
                # The probed cell within reach of each cell, if there is one.
                row = i + (a - i + REACH) % width - REACH
                column = j + (b - j + REACH) % width - REACH
                valid = (row >= 0) & (row < nz) & (column >= 0) & (column < nr)
                cells.append(torch.where(valid, row * nr + column, -1))
                masks.append((i % width == a) & (j % width == b))
        return torch.stack(cells), torch.stack(masks).to(FP)

    def jacobian(self, x: torch.Tensor, v: dict[str, torch.Tensor] | None = None) -> csc_matrix:
        """Sparse derivative of all balances with respect to all unknowns.

        Parameters
        ----------
        x : torch.Tensor
            State.
        v : dict of str to torch.Tensor, optional
            Input values. Defaults to inputs.

        Returns
        -------
        scipy.sparse.csc_matrix
            Jacobian over the flattened state.

        Raises
        ------
        ArithmeticError
            If a derivative is not finite.
        """
        x = x.detach().requires_grad_()
        residual = self.residual(x, v)
        n = x.shape[-1]
        cells, masks = self._probes(x.shape)
        unknown = torch.arange(x.numel()).view(x.shape)
        rows, columns, values = [], [], []
        for equation in range(n):
            probes = torch.zeros((len(masks), *x.shape), dtype=FP)
            probes[..., equation] = masks
            (grads,) = torch.autograd.grad(
                residual, x, probes, retain_graph=True, is_grads_batched=True
            )
            keep = (grads != 0) & (cells[..., None] >= 0)
            which = keep.nonzero(as_tuple=True)
            rows.append(cells[which[:3]] * n + equation)
            columns.append(unknown[which[1:]])
            values.append(grads[which])
        size = x.numel()
        if not all(torch.isfinite(a).all() for a in values):
            raise ArithmeticError("Non-finite derivative of the steady balances.")
        return coo_matrix(
            (torch.cat(values).numpy(), (torch.cat(rows).numpy(), torch.cat(columns).numpy())),
            shape=(size, size),
        ).tocsc()

    def _norm(self, e: SimpleNamespace) -> float:
        """Largest scaled residual.

        Parameters
        ----------
        e : types.SimpleNamespace
            Evaluation of a state.

        Returns
        -------
        float
            Largest absolute residual over its balance scale.
        """
        return (e.residual.detach() / e.b.scales[1]).abs().max().item()

    def _relax(
        self, x: torch.Tensor, step: torch.Tensor, unknown: torch.Tensor
    ) -> torch.Tensor:
        """Under-relax: cap the change of each unknown in each cell for one iteration.

        Drop properties and turbulence respond stiffly and with kinks, so a
        full Newton step can overshoot far outside their physical range.
        Amounts that cannot be negative stop at zero.

        Parameters
        ----------
        x : torch.Tensor
            State.
        step : torch.Tensor
            Proposed change of the state.
        unknown : torch.Tensor
            Size of each unknown.

        Returns
        -------
        torch.Tensor
            Limited change.
        """
        cap = torch.full_like(unknown, float("inf"))
        cap[4:6] = 0.25 * unknown[4:6]
        if self.turbulent:
            cap[6:8] = 2.0
        if self.spray:
            n = self.first
            cap[n + 1 : n + 3] = 0.25 * unknown[n + 1 : n + 3]
            cap[n + 3 :] = unknown[n + 3 :]
        step = torch.maximum(torch.minimum(step, cap), -cap)
        positive = [4]
        if self.spray:
            positive += [self.first, self.first + 1]
        step[..., positive] = torch.maximum(step[..., positive], -x[..., positive])
        return step

    def iterate(
        self,
        start: torch.Tensor | Dryer | None = None,
        tolerance: float = 1e-9,
        limit: int = 400,
        cfl: float = 1.0,
        exact: float = 1e-3,
        log: Callable[[str], None] | None = None,
        patience: int | None = None,
    ) -> Iterator[Self]:
        """Pseudo-transient Newton iteration from start to the steady state.

        Each iteration is one implicit step of all balances together, with a
        local time step of cfl cell flushing times. A step is kept if it
        solves that implicit step better than standing still, and cfl then
        grows. Large cfl gives plain Newton steps. start is a state, a
        transient Dryer to continue from, or None for the impulsive start.
        log receives one line per iteration. Yields after each iteration,
        with the state so far in x, iterations, residual_norm and cfl.

        Parameters
        ----------
        start : torch.Tensor or Dryer, optional
            Starting state, or a transient run to take it from.
        tolerance : float, optional
            Scaled residual at which the iteration stops.
        limit : int, optional
            Largest number of iterations.
        cfl : float, optional
            Initial pseudo-time step in cell flushing times.
        exact : float, optional
            Residual below which the Jacobian uses the full derivative.
        log : callable, optional
            Receives one line of text per iteration.
        patience : int, optional
            Iterations allowed without halving the best residual.

        Yields
        ------
        Steady
            This solver.

        Raises
        ------
        ArithmeticError
            If no steady state is found.
        """
        x = start if torch.is_tensor(start) else self.start(start)
        x = x.clone()
        state = self.evaluate(x)
        norm = self._norm(state)
        if not norm < float("inf"):
            raise ArithmeticError("The starting state has non-finite balances.")
        unknown, balance = state.b.scales
        repeat = x.numel() // len(balance)
        rows = diags(np.tile(1 / balance.numpy(), repeat))
        columns = diags(np.tile(unknown.numpy(), repeat))
        self._factor = None
        history = []
        for iteration in range(limit + 1):
            self.x, self.iterations, self.residual_norm, self.cfl = x, iteration, norm, cfl
            yield self
            if log is not None:
                log(f"{iteration:4d}  residual {norm:.3e}  cfl {cfl:.3g}")
            if norm < tolerance:
                break
            history.append(norm)
            # Give up early if the last iterations did not halve the best residual.
            stuck = (
                patience
                and len(history) > patience
                and min(history[-patience:]) > 0.5 * min(history[:-patience])
            )
            if stuck:
                raise ArithmeticError(f"The steady iteration stopped improving at {norm:.1e}.")
            if iteration == limit:
                raise ArithmeticError(
                    f"No steady state after {limit} iterations (residual {norm:.2e}). "
                    "The flow may be unsteady. Try k-epsilon or a transient start."
                )
            # Start with the loading held in the mixing of drop properties,
            # and finish with the full derivative for quadratic convergence.
            self.lagged = self.spray and norm > exact
            jacobian = self.jacobian(x)
            self.lagged = False
            old = state.residual.detach() / balance
            size = old.square().mean().sqrt().item()
            while True:
                if cfl < 1e-8:
                    raise ArithmeticError(
                        f"The steady iteration stalled at residual {norm:.1e}. The flow may be "
                        "unsteady. Try a coarser mesh or the transient solver."
                    )
                plain = cfl > 1e9
                inertia: Any = 0.0 if plain else state.flush / cfl
                quality = float("nan")
                try:
                    matrix = jacobian
                    if not plain:
                        matrix = matrix + diags(inertia.flatten().numpy())
                    step = splu((rows @ matrix @ columns).tocsc()).solve(-old.flatten().numpy())
                    step = torch.from_numpy(step).view(x.shape) * unknown
                    step = self._relax(x, step, unknown)
                    trial = self.evaluate(x + step)
                    new = self._norm(trial)
                    # Residual of the implicit pseudo-time step that was attempted.
                    left = (trial.residual.detach() + inertia * step) / balance
                    quality = left.square().mean().sqrt().item() / size
                except (ArithmeticError, RuntimeError) as exc:
                    if log is not None:
                        log(f"      cfl {cfl:.3g} failed: {exc}")
                if quality < 0.9 or (plain and new < tolerance):
                    break
                if log is not None and isfinite(quality):
                    worst = left.abs().flatten(0, 1).max(0).values.argmax().item()
                    where = divmod(left[..., worst].abs().argmax().item(), x.shape[1])
                    log(
                        f"      cfl {cfl:.3g} rejected: {quality:.3g}, "
                        f"{self.names[worst]} at {where}"
                    )
                cfl = min(cfl, 1e9) / 3
            x, state, norm = x + step, trial, new
            cfl *= 3.0 if quality < 0.1 else 1.5 if quality < 0.5 else 1.0

    def solve(self, **options: Any) -> Self:
        """Run iterate() to the end. Raises ArithmeticError if no steady state is found.

        Parameters
        ----------
        **options : Any
            Arguments of iterate().

        Returns
        -------
        Steady
            This solver.
        """
        for _ in self.iterate(**options):
            pass
        return self

    # Results
