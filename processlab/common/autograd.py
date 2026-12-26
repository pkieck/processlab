"""Reverse-mode differentiation shared by the PyTorch solvers."""

from collections.abc import Callable, Sequence

import torch

from .adjoint import fixed_point_adjoint


def pullback(
    outputs: torch.Tensor | Sequence[torch.Tensor],
    inputs: Sequence[torch.Tensor],
    weights: Sequence[torch.Tensor] | torch.Tensor | None = None,
    *,
    retain_graph: bool = False,
) -> list[torch.Tensor]:
    """Apply a transposed Jacobian to output weights.

    Parameters
    ----------
    outputs : torch.Tensor or sequence of torch.Tensor
        Values to differentiate.
    inputs : sequence of torch.Tensor
        Values to differentiate with respect to.
    weights : torch.Tensor or sequence of torch.Tensor, optional
        Weight for each output element. A scalar output defaults to weight one.
    retain_graph : bool, optional
        Keep the graph available for another backward pass.

    Returns
    -------
    list of torch.Tensor
        Weighted derivative in output units per input unit for each input.
        Disconnected inputs receive zeros.
    """
    return list(
        torch.autograd.grad(
            outputs,
            inputs,
            weights,
            retain_graph=retain_graph,
            allow_unused=True,
            materialize_grads=True,
        )
    )


def fixed_point_gradient(
    output: torch.Tensor,
    state: Sequence[torch.Tensor],
    inputs: Sequence[torch.Tensor],
    step: tuple[Sequence[torch.Tensor], Sequence[torch.Tensor]],
    *,
    tolerance: float,
    limit: int,
    failure: str,
    log: Callable[[str], None] | None = None,
) -> tuple[torch.Tensor, int]:
    """Differentiate a scalar output at the fixed point of a recorded step.

    Parameters
    ----------
    output : torch.Tensor
        Scalar result evaluated at the settled state.
    state : sequence of torch.Tensor
        Settled state tensors used to evaluate the output.
    inputs : sequence of torch.Tensor
        Scalar inputs used by the output and the recorded step.
    step : tuple of sequences of torch.Tensor
        State before and after the recorded step, in the same order as state.
    tolerance : float
        Target estimated relative error of the input gradient.
    limit : int
        Maximum number of backward sweeps.
    failure : str
        Error message if the sweeps do not converge.
    log : callable, optional
        Receives a line every hundred sweeps.

    Returns
    -------
    gradient : torch.Tensor
        Derivative in output units per input unit, in input order.
    count : int
        Number of backward sweeps.

    Raises
    ------
    ArithmeticError
        If the gradient is non-finite or the sweeps fail to converge.
    """
    start, end = step
    n = len(state)
    sources = [*start, *inputs]
    # The output and step may share tensors derived from the inputs.
    direct = pullback(output, [*state, *inputs], retain_graph=True)
    state_seed, input_seed = direct[:n], torch.stack(direct[n:])

    def sweep(
        current: tuple[list[torch.Tensor], torch.Tensor],
    ) -> tuple[tuple[list[torch.Tensor], torch.Tensor], torch.Tensor, float]:
        weights, last = current
        # For s = F(s, p), update w = J_s + F_s^T w and dJ/dp = J_p + F_p^T w.
        back = pullback(end, sources, weights, retain_graph=True)
        gradient = input_seed + torch.stack(back[n:])
        weights = [a + b for a, b in zip(state_seed, back[:n], strict=True)]
        change = ((gradient - last).abs() / gradient.abs().clamp_min(1e-300)).max().item()
        if not change < float("inf"):
            raise ArithmeticError("Non-finite gradient of the time step.")
        return (weights, gradient), gradient, change

    def converged(changes: list[float]) -> bool:
        window = 50
        if len(changes) <= window:
            return False
        # Estimate the remaining tail from the rate at which the changes shrink.
        change = changes[-1]
        factor = (change / max(changes[-1 - window], 1e-300)) ** (1 / window)
        return change == 0 or (factor < 1 and change * factor / (1 - factor) < tolerance)

    gradient, _, count = fixed_point_adjoint(
        (state_seed, input_seed), sweep, converged, limit=limit, failure=failure, log=log
    )
    return gradient, count


def residual_gradient(
    output: torch.Tensor,
    state: torch.Tensor,
    inputs: Sequence[torch.Tensor],
    residual: Callable[[], torch.Tensor],
    solve_transpose: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Differentiate a scalar output subject to a solved residual equation.

    Parameters
    ----------
    output : torch.Tensor
        Scalar result at the solution.
    state : torch.Tensor
        State used to evaluate the output.
    inputs : sequence of torch.Tensor
        Inputs used to evaluate the output and residual.
    residual : callable
        Evaluates the residual at the solution with the given inputs.
    solve_transpose : callable
        Solves the transposed residual Jacobian against a supplied state seed.

    Returns
    -------
    adjoint : torch.Tensor
        Weight of each residual entry.
    gradient : list of torch.Tensor
        Derivative in output units per input unit, in input order.
    """
    if not output.requires_grad:
        return torch.zeros_like(state), [torch.zeros_like(value) for value in inputs]
    seed, *direct = pullback(output, [state, *inputs])
    adjoint = solve_transpose(seed.detach())
    # For R(s, p) = 0, the indirect contribution is -R_p^T w.
    implicit = pullback(residual(), inputs, adjoint) if inputs else []
    return adjoint, [a - b for a, b in zip(direct, implicit, strict=True)]
