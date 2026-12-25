"""Gradients of the steady state of the transient model, by automatic differentiation.

    python -m processlab.spraydryer.adjoint case.json --gradient moisture

The model is the transient Dryer, unchanged. It marches until its state stops
changing. One more time step is then recorded for reverse differentiation.
At the steady state s that step maps s onto itself, s = F(s, inputs), so the
weights w of the state in an output J follow from w = dJ/ds + (dF/ds)' w.
Each pass of that iteration is one backward sweep through the recorded step.
The gradient is dJ/dinputs + (dF/dinputs)' w, for all inputs at once.
"""

import argparse
import json
from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Self

import torch

from .case import Atomizer, Case, GasInlet, Wall
from .mesh import FP, build_mesh
from .model import Dryer
from .physics import CA, CL, CS, CV

INPUTS = {
    GasInlet: (
        "air",
        "air_temp",
        "humidity",
        "swirl",
        "swirl_angle",
        "intensity",
        "length_scale",
    ),
    Atomizer: (
        "feed",
        "solids",
        "feed_temp",
        "diameter",
        "speed",
        "angle",
        "inner_angle",
        "critical_moisture",
        "monolayer_moisture",
        "gab_c",
        "gab_k",
    ),
    Wall: ("heat_transfer", "ambient"),
}
# State tensors by (index of the owning object, attribute name).
type Tensors = dict[tuple[int, str], torch.Tensor]


class Adjoint:
    """March a case to its steady state, then differentiate its outputs.

    inputs maps '<patch name>.<field>' to the scalar tensors the model was
    built from.

    Parameters
    ----------
    case : Case
        The case. It is copied, not changed.
    """

    def __init__(self, case: Case) -> None:
        mesh = build_mesh(case)
        case = deepcopy(case)
        # The diagnostic drop trajectories do not act on the flow.
        case.trajectory_step = 10**9
        self.inputs = {}
        for patch in case.patches:
            for key in INPUTS.get(type(patch), ()):
                value = getattr(patch, key)
                if value is None or (
                    key == "swirl"
                    and isinstance(patch, GasInlet)
                    and patch.swirl_angle is not None
                ):
                    continue
                value = torch.tensor(float(value), dtype=FP, requires_grad=True)
                self.inputs[f"{patch.name}.{key}"] = value
                setattr(patch, key, value)
        self.case = case
        self.dryer = Dryer(mesh, case)
        self.change = float("inf")
        self.steps = self.sweeps = 0
        # Set by the first step and by the first gradient.
        self._state: list[tuple[int, str]] | None = None
        self._tape: tuple[Tensors, Tensors] | None = None

    # The state: every tensor that a time step replaces or changes.

    def _owners(self) -> list[Any]:
        """Objects whose tensor attributes make up the state.

        Returns
        -------
        list
            The dryer, its flow and the turbulence model if there is one.
        """
        flow = self.dryer.flow
        return [a for a in (self.dryer, flow, flow.turb) if a is not None]

    def _tensors(self) -> Tensors:
        """Floating-point tensors of the state.

        Returns
        -------
        dict
            Tensors by (owner index, attribute name).
        """
        return {
            (n, key): value
            for n, owner in enumerate(self._owners())
            for key, value in vars(owner).items()
            if torch.is_tensor(value) and value.is_floating_point()
        }

    def _set(self, values: Tensors) -> None:
        """Put state tensors back on their owners.

        Parameters
        ----------
        values : dict
            Tensors by (owner index, attribute name).
        """
        owners = self._owners()
        for (n, key), value in values.items():
            setattr(owners[n], key, value)

    def _step(self) -> float:
        """One time step without differentiation. Returns the largest relative change.

        Returns
        -------
        float
            Largest change of the state relative to its size.
        """
        before = {k: (v, v._version, v.detach().clone()) for k, v in self._tensors().items()}
        with torch.no_grad():
            self.dryer.step(self.case.dt)
        after = self._tensors()
        if self._state is None:
            self._state = [
                k
                for k, (v, version, _) in before.items()
                if after[k] is not v or v._version != version
            ]
        change = 0.0
        assert self._state is not None  # set above
        for k in self._state:
            old, new = before[k][2], after[k].detach()
            # Relative to the largest value of each component of a vector field.
            size = old.abs().flatten(0, 1).max(0).values if old.dim() == 3 else old.abs().max()
            change = max(change, ((new - old).abs() / (size + 1e-300)).max().item())
        return change

    def solve(
        self,
        tolerance: float = 1e-10,
        limit: int = 20000,
        log: Callable[[str], None] | None = None,
    ) -> Self:
        """March until no part of the state changes by more than tolerance in a step.

        Parameters
        ----------
        tolerance : float, optional
            Largest relative change per step at the steady state.
        limit : int, optional
            Largest number of steps.
        log : callable, optional
            Receives a line of text every hundred steps.

        Returns
        -------
        Adjoint
            This object.

        Raises
        ------
        ArithmeticError
            If no steady state is found within the limit.
        """
        for step in range(limit + 1):
            if step == limit:
                raise ArithmeticError(
                    f"No steady state after {limit} steps (change {self.change:.2e} per step). "
                    "The flow may be unsteady."
                )
            self.change = self._step()
            if log is not None and step % 100 == 0:
                log(f"{step:6d}  change {self.change:.3e}")
            if self.change < tolerance:
                break
        self.steps += step + 1
        self._tape = None
        return self

    # Results

    def outputs(self) -> dict[str, torch.Tensor]:
        """Scalar results as tensors that depend on the state and the inputs.

        Returns
        -------
        dict of str to torch.Tensor
            Results by name.
        """
        d = self.dryer
        flow, m = d.flow, d.m
        dry, vapour, heat = (d.out + d.backflow).unbind(-1)
        inlet_p = flow.pressure[0] - 0.5 * flow.g.dz[0] * flow.grad[0, :, 0]
        out = {
            "pressure": (inlet_p * m.caps[0]).sum() / m.caps[0].sum(),
            "gas_out": d.out[:2].sum(),
            "temperature": heat / (CA * dry + CV * vapour),
            "humidity": vapour / dry,
            "evaporation": d.out[1] - d.gas_in[:, 1].sum(),
        }
        if self.case.atomizer.feed > 0:
            solid, liquid, _, heat = d.powder[:4].unbind(-1)
            out.update(
                powder_out=solid + liquid,
                recovery=solid / d.inflow[2],
                moisture=liquid / solid,
                powder_temperature=heat / (CS * solid + CL * liquid),
            )
        out.update(d.economics())
        return out

    def report(self) -> dict[str, Any]:
        """Give the outputs as numbers, with the step count and the last change.

        Returns
        -------
        dict
            Scalars by name.
        """
        with torch.no_grad():
            report = {k: v.item() for k, v in self.outputs().items()}
        report.update(steps=self.steps, change=self.change)
        return report

    # Differentiation

    def _record(self) -> None:
        """Take one step from copies of the state, keeping the graph of the step."""
        assert self._state is not None  # solve() has taken a step
        start = {
            k: v.detach().clone().requires_grad_()
            for k, v in self._tensors().items()
            if k in self._state
        }
        # In-place updates need tensors that are not leaves of the graph.
        self._set({k: v.clone() for k, v in start.items()})
        with torch.enable_grad():
            self.dryer.step(self.case.dt)
        tensors = self._tensors()
        end = {k: tensors[k] for k in start}
        self._tape = start, end
        self._set({k: v.detach() for k, v in end.items()})

    def gradient(
        self,
        output: str | Callable[[dict[str, torch.Tensor]], torch.Tensor],
        wrt: Iterable[str] | None = None,
        tolerance: float = 1e-6,
        limit: int = 50000,
        log: Callable[[str], None] | None = None,
    ) -> dict[str, float]:
        """Differentiate one output with respect to the inputs.

        output names an entry of outputs(), or is a function of that
        dictionary returning a scalar tensor. Returns a dictionary over wrt,
        which defaults to all inputs. tolerance is the estimated relative
        error of each derivative, and limit the number of backward sweeps.

        The weights travel upstream one time step per sweep, so this takes
        about as many sweeps as the model takes steps to settle. Faster
        linear solvers gain nothing on that.

        Parameters
        ----------
        output : str or callable
            Output to differentiate.
        wrt : iterable of str, optional
            Input names.
        tolerance : float, optional
            Estimated relative error at which the sweeps stop.
        limit : int, optional
            Largest number of backward sweeps.
        log : callable, optional
            Receives a line of text every hundred sweeps.

        Returns
        -------
        dict of str to float
            Derivative for each input.

        Raises
        ------
        ArithmeticError
            If the sweeps diverge or do not settle.
        """
        names = list(self.inputs if wrt is None else wrt)
        inputs = [self.inputs[name] for name in names]
        if self._tape is None:
            self._record()
        assert self._tape is not None  # _record() sets it
        start, end = self._tape
        keys = [k for k in end if end[k].requires_grad]

        # The output, as a function of the steady state and the inputs.
        settled = {k: v.detach() for k, v in end.items()}
        leaves = {k: settled[k].clone().requires_grad_() for k in keys}
        self._set(leaves)
        with torch.enable_grad():
            out = self.outputs()
            target = out[output] if isinstance(output, str) else output(out)
        self._set(settled)
        direct = _grad(target, [*leaves.values(), *inputs])
        direct, explicit = direct[: len(keys)], torch.stack(direct[len(keys) :])

        ends = [end[k] for k in keys]
        sources = [*(start[k] for k in keys), *inputs]
        weights, last, changes = direct, explicit, []
        window = 50
        for sweep in range(1, limit + 1):
            # (dF/ds)' w and (dF/dinputs)' w, one backward pass through the step.
            back = _grad(ends, sources, weights)
            gradient = explicit + torch.stack(back[len(keys) :])
            weights = [a + b for a, b in zip(direct, back, strict=False)]
            change = ((gradient - last).abs() / gradient.abs().clamp_min(1e-300)).max().item()
            if not change < float("inf"):
                raise ArithmeticError("Non-finite gradient of the time step.")
            last = gradient
            changes.append(change)
            if log is not None and sweep % 100 == 0:
                log(f"{sweep:6d}  change {change:.3e}")
            if sweep > window:
                # The changes shrink by a steady factor. Sum what is still to come.
                factor = (change / max(changes[-1 - window], 1e-300)) ** (1 / window)
                if change == 0 or (factor < 1 and change * factor / (1 - factor) < tolerance):
                    break
        else:
            raise ArithmeticError(
                f"The adjoint did not settle in {limit} sweeps. The flow may be unsteady."
            )
        self.sweeps = sweep
        return dict(zip(names, gradient.tolist(), strict=True))


def _grad(
    outputs: torch.Tensor | Sequence[torch.Tensor],
    inputs: Sequence[torch.Tensor],
    weights: Sequence[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    """Reverse sweep that keeps the graph and returns zeros for what is not reached.

    Parameters
    ----------
    outputs : torch.Tensor or sequence of torch.Tensor
        What to differentiate.
    inputs : sequence of torch.Tensor
        What to differentiate with respect to.
    weights : sequence of torch.Tensor, optional
        Weight of each output. Needed for non-scalar outputs.

    Returns
    -------
    list of torch.Tensor
        One gradient per input.
    """
    grads = torch.autograd.grad(
        outputs, inputs, weights, retain_graph=True, allow_unused=True, materialize_grads=True
    )
    return list(grads)


def main() -> None:
    """Solve a case file and print its report, and optionally one gradient."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", help="case JSON, as exported by the dashboard")
    parser.add_argument("--gradient", metavar="OUTPUT", help="also print d OUTPUT / d inputs")
    args = parser.parse_args()
    with Path(args.case).open() as file:
        case = Case.read(json.load(file))
    steady = Adjoint(case).solve(log=print)
    print(json.dumps(steady.report(), indent=2))
    if args.gradient:
        for name, value in steady.gradient(args.gradient, log=print).items():
            print(f"d {args.gradient} / d {name} = {value:.6g}")


if __name__ == "__main__":
    main()
