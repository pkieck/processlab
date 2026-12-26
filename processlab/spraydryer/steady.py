"""Steady state of the dryer as one nonlinear system, differentiable in its inputs.

    python -m processlab.spraydryer.steady case.json --gradient moisture

The transient model marches the same balances in time. Here every cell holds
the gas velocity (u_z, u_r, r u_theta), gauge pressure, vapour mass fraction,
sensible enthalpy per kg gas, ln k and ln epsilon, the spray solids per
volume, and the moisture, heat and momentum of the drops per kg of solids.
Newton's method drives all balances to zero together. The Jacobian comes from
automatic differentiation, and one transposed solve then gives the gradient of
any output with respect to all inputs.
"""

import argparse
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from torch.autograd import forward_ad

from ..common.adjoint import Sensitivities
from ..common.autograd import residual_gradient
from .case import Case
from .economics import PER_PRODUCT, SENSITIVE, economics
from .mesh import FP, Mesh, build_mesh
from .model import BALANCES, Dryer, OutletMoisture
from .newton import Newton
from .physics import CA, CL, CS, CV, LATENT
from .residual import TRACE
from .residual import blowing as blowing
from .residual import carried as carried
from .residual import drying as drying
from .residual import read_inputs as read_inputs
from .residual import wet_bulb as wet_bulb


class Steady(Newton):
    """Solve a case for its steady state, then report it or differentiate it.

    x holds the unknowns as [axial, radial, variable]. inputs maps
    '<patch name>.<field>' to scalar tensors. Edit them before solve().
    """

    def outputs(
        self, x: torch.Tensor | None = None, v: dict[str, torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor]:
        """Scalar results as tensors that depend on the state and the inputs.

        Parameters
        ----------
        x : torch.Tensor, optional
            State. Defaults to the solved one.
        v : dict of str to torch.Tensor, optional
            Input values. Defaults to inputs.

        Returns
        -------
        dict of str to torch.Tensor
            Results by name.
        """
        x = self.x if x is None else x
        return self._outputs(x, self.evaluate(x, v))

    def _outputs(self, x: torch.Tensor, e: SimpleNamespace) -> dict[str, torch.Tensor]:
        b, m, g = e.b, self.m, self.g
        gas_out = e.z[-1].clamp_min(0)
        vapour = (gas_out * x[-1, :, 4]).sum()
        air = gas_out.sum() - vapour
        heat = (gas_out * x[-1, :, 5]).sum()
        inlet_p = x[0, :, 3] - 0.5 * g.dz[0] * e.grad[0, :, 0]
        out = {
            "pressure": (inlet_p * m.caps[0]).sum() / m.caps[0].sum(),
            "gas_in": b.inlet.sum(),
            "gas_out": e.z[-1].sum(),
            "gas_backflow": -e.z[-1].clamp_max(0).sum(),
            "temperature": heat / (CA * air + CV * vapour),
            "humidity": vapour / air,
            "wall_heat": e.wall.sum(),
            "evaporation": e.evaporated.sum(),
            "reverse_volume": m.volume[x[..., 0] < 0].sum() / m.volume.sum(),
        }
        # Net discharge of dry air, water, solids, drops and energy.
        net = e.z[-1].sum() - (e.z[-1].clamp_max(0).sum() * b.reservoir[0] + vapour)
        water = vapour + e.z[-1].clamp_max(0).sum() * b.reservoir[0]
        energy = heat + e.z[-1].clamp_max(0).sum() * b.reservoir[1] + LATENT * water
        inflow_water = (b.inlet * b.gas[:, 0]).sum()
        inflow = [
            b.rate.sum(),
            inflow_water,
            0.0,
            0.0,
            (b.inlet * b.gas[:, 1]).sum() + LATENT * inflow_water + e.wall.sum(),
        ]
        outflow = [net, water, 0.0, 0.0, energy]
        if self.spray:
            solids = (e.spray_z[-1] * e.solids[-1]).sum()
            water, drop_heat = (
                (e.spray_z[-1] * e.solids[-1])[:, None] * e.specific[-1, :, :2]
            ).sum(0)
            feed = b.feed.sum() + b.seed.sum()
            out["feed"] = feed * (1 + b.fresh[0])
            out["powder_out"] = solids + water
            out["recovery"] = solids / feed
            out["moisture"] = water / solids
            out["powder_temperature"] = drop_heat / (CS * solids + CL * water)
            fed = feed, feed * b.fresh[0], feed * b.fresh[1]
            for k, a, b_ in ((2, fed[0], solids), (1, fed[1], water), (4, fed[2], drop_heat)):
                inflow[k] = inflow[k] + a
                outflow[k] = outflow[k] + b_
            # Every drop holds the same solids, so the count follows the solids.
            inflow[3], outflow[3] = fed[0] / b.grain, solids / b.grain
        out.update(self._economics(e))
        out["balance"] = torch.stack(
            [
                (a - b) / (abs(a) + 1e-300) if torch.is_tensor(a) else torch.zeros((), dtype=FP)
                for a, b in zip(inflow, outflow, strict=True)
            ]
        )
        return out

    def _economics(self, e: SimpleNamespace) -> dict[str, torch.Tensor]:
        """Energy, losses and cost of the streams of the steady state.

        Parameters
        ----------
        e : types.SimpleNamespace
            Evaluation of a state.

        Returns
        -------
        dict of str to torch.Tensor
            Figures of economics.economics.
        """
        b, x = e.b, e.x
        out, back = e.z[-1].clamp_min(0), e.z[-1].clamp_max(0).sum()
        vapour = (out * x[-1, :, 4]).sum() + back * b.reservoir[0]
        heat = (out * x[-1, :, 5]).sum() + back * b.reservoir[1]
        inlet = (b.rate, b.inlet * b.gas[:, 0], b.inlet * b.gas[:, 1])
        zero = torch.zeros_like(b.rate)
        feed, powder = (zero, zero, zero), (zero.sum(),) * 3
        if self.spray:
            fed = b.feed + b.seed
            feed = (fed, fed * b.fresh[0], fed * b.fresh[1])
            leaving = e.spray_z[-1] * e.solids[-1]
            powder = (
                leaving.sum(),
                (leaving * e.specific[-1, :, 0]).sum(),
                (leaving * e.specific[-1, :, 1]).sum(),
            )
        air = e.z[-1].sum() - vapour
        return economics(
            self.c.economics, inlet, feed, (air, vapour, heat), powder, e.wall.sum()
        )

    def report(self) -> dict[str, Any]:
        """Give the same headline numbers as Dryer.report(), for the steady state.

        Returns
        -------
        dict
            Scalars, iteration count, residual and balance errors.
        """
        out = self.outputs()
        errors = out.pop("balance").abs().tolist()
        report: dict[str, Any] = {k: v.item() for k, v in out.items()}
        report.update(
            iterations=self.iterations,
            residual=self.residual_norm,
            errors=dict(zip(BALANCES, errors, strict=True)),
        )
        return report

    def fields(self) -> dict[str, torch.Tensor]:
        """Cell fields under the names used by Dryer.fields().

        Returns
        -------
        dict of str to torch.Tensor
            Fields by name.
        """
        with torch.no_grad():
            return self._fields(self.x, self.evaluate(self.x))

    def _fields(self, x: torch.Tensor, e: SimpleNamespace) -> dict[str, torch.Tensor]:
        """Cell fields of an evaluated state.

        Parameters
        ----------
        x : torch.Tensor
            State.
        e : types.SimpleNamespace
            Evaluation of that state.

        Returns
        -------
        dict of str to torch.Tensor
            Fields by name.
        """
        fields = {
            "temperature": e.gas_temp,
            "density": e.rho,
            "viscosity": e.flow.mu,
            "humidity": e.humidity,
            "pressure": x[..., 3],
            "gas_z": x[..., 0],
            "gas_r": x[..., 1],
            "gas_theta": x[..., 2] / self.g.r,
        }
        if self.spray:
            vz, spin, vr = e.velocity.unbind(-1)
            fields.update(
                concentration=e.solids * (1 + e.moisture),
                particle_temp=e.drop_temp,
                diameter=e.diameter * 1e6,
                moisture=e.moisture,
                particle_z=vz,
                particle_r=vr,
                particle_theta=spin / self.g.r,
            )
        if self.turbulent:
            fields.update(k=e.k, epsilon=e.epsilon, eddy_viscosity=e.nut)
        return fields

    def _factorize(self) -> tuple[np.ndarray, np.ndarray]:
        """Factors of the scaled Jacobian at the solution. Returns its row and column scales.

        Returns
        -------
        rows : numpy.ndarray
            Row scales.
        columns : numpy.ndarray
            Column scales.
        """
        if self._factor is None:
            unknown, balance = (a.numpy() for a in self.boundary(self.inputs).scales)
            repeat = self.x.numel() // len(balance)
            self._scaling = np.tile(1 / balance, repeat), np.tile(unknown, repeat)
            rows, columns = (diags(a) for a in self._scaling)
            self._factor = splu((rows @ self.jacobian(self.x) @ columns).tocsc())
        return self._scaling

    def tangents(
        self, names: Iterable[str] | None = None
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Differentiate every cell field by each input, as {input: {field: cells}}.

        The adjoint gives one output for all inputs. This is the other direction:
        one forward solve per input gives the change of the whole chamber.

        Parameters
        ----------
        names : iterable of str, optional
            Inputs to differentiate. Defaults to all.

        Returns
        -------
        dict
            Field derivatives by input name.
        """
        rows, columns = self._factorize()
        found = {}
        for name in self.inputs if names is None else names:
            v = dict(self.inputs)
            with forward_ad.dual_level():
                v[name] = forward_ad.make_dual(v[name].detach(), torch.ones_like(v[name]))
                pushed = forward_ad.unpack_dual(self.residual(self.x, v)).tangent
                pushed = torch.zeros_like(self.x) if pushed is None else pushed
                step = self._factor.solve(-pushed.flatten().numpy() * rows) * columns
                x = forward_ad.make_dual(self.x, torch.from_numpy(step).view(self.x.shape))
                fields = self._fields(x, self.evaluate(x, v))
                found[name] = {
                    key: torch.zeros_like(primal) if tangent is None else tangent.clone()
                    for key, (primal, tangent) in (
                        (key, forward_ad.unpack_dual(value)) for key, value in fields.items()
                    )
                }
        return found

    def _adjoint(
        self,
        output: str | Callable[[dict[str, torch.Tensor]], torch.Tensor],
        names: list[str],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Weights of the balances in one output, and its derivatives with respect to names.

        Parameters
        ----------
        output : str or callable
            Name of an entry of outputs(), or a function of that dictionary.
        names : list of str
            Inputs to differentiate.

        Returns
        -------
        adjoint : torch.Tensor
            Weight of each balance.
        gradient : dict of str to float
            Derivative for each name.
        """
        v = dict(self.inputs)
        for name in names:
            v[name] = v[name].detach().clone().requires_grad_()
        leaves = [v[name] for name in names]
        x = self.x.detach().clone().requires_grad_()
        out = self.outputs(x, v)
        target = out[output] if isinstance(output, str) else output(out)

        def solve_transpose(seed: torch.Tensor) -> torch.Tensor:
            rows, columns = self._factorize()
            adjoint = self._factor.solve(seed.flatten().numpy() * columns, trans="T") * rows
            return torch.from_numpy(adjoint).view(x.shape)

        adjoint, gradient = residual_gradient(
            target, x, leaves, lambda: self.residual(self.x, v), solve_transpose
        )
        return adjoint, {
            name: slope.item() for name, slope in zip(names, gradient, strict=True)
        }

    def gradient(
        self,
        output: str | Callable[[dict[str, torch.Tensor]], torch.Tensor],
        wrt: Iterable[str] | None = None,
    ) -> dict[str, float]:
        """Differentiate one output with respect to the inputs, by the adjoint method.

        output names an entry of outputs(), or is a function of that
        dictionary returning a scalar tensor. Returns a dictionary over wrt,
        which defaults to all inputs. The cost is one Jacobian and one
        transposed solve, however many inputs there are.

        Parameters
        ----------
        output : str or callable
            Output to differentiate.
        wrt : iterable of str, optional
            Input names.

        Returns
        -------
        dict of str to float
            Derivative for each input.
        """
        return self._adjoint(output, list(self.inputs if wrt is None else wrt))[1]

    def influence(
        self, output: str | Callable[[dict[str, torch.Tensor]], torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Change of one output per unit source added to each balance of each cell.

        A dictionary over the names of the unknowns, each a cell field. For
        example influence("moisture")["enthalpy"] is the change in outlet
        water loading per watt of heat released into the gas of that cell.

        Parameters
        ----------
        output : str or callable
            Output to differentiate.

        Returns
        -------
        dict of str to torch.Tensor
            Cell field per unknown.
        """
        # A balance is outflow less sources, so a source enters with weight one.
        adjoint = self._adjoint(output, [])[0]
        return dict(zip(self.names, adjoint.unbind(-1), strict=True))

    # Records for the dashboard

    def outlet_moisture(self, e: SimpleNamespace) -> dict[str, Any]:
        """Share of the drops leaving through each outlet ring, binned by water loading.

        Parameters
        ----------
        e : types.SimpleNamespace
            Evaluation of a state.

        Returns
        -------
        dict
            Histogram in the layout of OutletMoisture.report().
        """
        record = OutletMoisture(self.c.atomizer.solids)
        if self.spray:
            solids = e.spray_z[-1] * e.solids[-1]
            powder = torch.stack((solids, solids * e.moisture[-1], solids / e.b.grain), -1)
            record.add(powder.detach())
        return record.report()

    def trajectories(self) -> list[list[dict[str, float]]]:
        """Flight histories of the transient model's three diagnostic drops in this gas.

        Returns
        -------
        list of list of dict
            Samples per ray. Empty without spray.
        """
        if not self.spray:
            return []
        with torch.no_grad():
            e = self.evaluate(self.x)
        dryer = Dryer(self.m, self.c)
        dryer.flow.u, dryer.flow.mu = self.x[..., :3].clone(), e.flow.mu
        mass = (e.rho * self.m.volume)[..., None]
        vapour = self.x[..., 4:5]
        dryer.gas = mass * torch.cat((1 - vapour, vapour, self.x[..., 5:6]), -1)
        dryer.steps = self.c.trajectory_step
        previous: list[dict[str, float] | None] = [None for _ in dryer.x]
        samples: list[list[dict[str, float]]] = [[] for _ in dryer.x]
        end = self.m.z[-1]
        for step in range(20000):
            if step:
                dryer._trace(self.c.dt, e.rho)
                dryer.steps += 1
            for k, point in dryer.drops.sample(
                dryer.trace_radius,
                dryer.azimuth,
                dryer.z,
                dryer.trace_velocity,
                previous,
                dryer.gas[dryer._trace_cells()],
            ):
                samples[k].append(point)
            if (dryer.z >= end).all():
                break
        # Keep the launch in full and thin the rest for display.
        return [
            ray[:24] + ray[24 : -1 : max(1, len(ray) // 400)] + ray[-1:]
            if len(ray) > 25
            else ray
            for ray in samples
        ]

    def frame(self, fields: bool = True) -> dict[str, Any]:
        """One record in the layout of Dryer.frames(), with the iteration as its time.

        Parameters
        ----------
        fields : bool, optional
            Include the cell fields.

        Returns
        -------
        dict
            The record.
        """
        with torch.no_grad():
            e = self.evaluate(self.x)
            out = self._outputs(self.x, e)
        errors = out.pop("balance").abs().tolist()
        record: dict[str, Any] = {k: v.item() for k, v in out.items()}
        record.setdefault("feed", 0.0)
        record.setdefault("powder_out", 0.0)
        for key in ("recovery", "moisture", "wall_energy", *PER_PRODUCT):
            record.setdefault(key, None)
        outlet = self.outlet_moisture(e)
        if outlet["cumulative_mean"] is not None:
            # One steady snapshot has exactly the bulk loading, regardless of summation order.
            outlet["cumulative_mean"] = record["moisture"]
        record.update(
            time=self.iterations,
            step=self.iterations,
            residual=self.residual_norm,
            continuity=(e.residual[..., 3].abs().max() / e.b.inlet.sum()).item(),
            peak_courant=0.0,
            peak_spray_courant=0.0,
            outlet_moisture=outlet,
            errors=dict(zip(BALANCES, errors, strict=True)),
        )
        if fields:
            record.update(
                fields={k: v.flatten().tolist() for k, v in self._fields(self.x, e).items()},
                tracks=[],
                path=[],
                trajectories=[],
            )
        return record

    def sensitivities(self, outputs: Iterable[str]) -> Sensitivities:
        """Gradients of several outputs, with the inputs they refer to.

        Parameters
        ----------
        outputs : iterable of str
            Names of outputs.

        Returns
        -------
        Sensitivities
            Input values, gradients by output and the method used.
        """
        return {
            "inputs": {name: value.item() for name, value in self.inputs.items()},
            "gradients": {name: self.gradient(name) for name in outputs},
            "method": "adjoint of the steady solver",
        }


# Outputs differentiated for the dashboard, and the sources whose influence it maps:
# unknown, name and size of the source in SI units (1 kW, 1 g/s, 1 N).
TOLERANCE = 1e-9
OUTPUTS = (
    "moisture",
    "powder_temperature",
    "temperature",
    "humidity",
    "evaporation",
    "pressure",
    *SENSITIVE,
)
SOURCES = (
    ("enthalpy", "heat", 1e3),
    ("vapour", "vapour", 1e-3),
    ("u_z", "push", 1.0),
)
# Largest mesh whose field sensitivities are sent to the dashboard: every input
# adds every field, about 20 numbers per cell.
TANGENT_CELLS = 12_000


# Meshes of this many cells or more are first solved on coarser ones.
DIRECT_CELLS = 1500
PATIENCE = 20  # iterations a warm start may go without halving its residual


def coarser(mesh: Mesh, case: Case) -> list[Mesh]:
    """Meshes of about a quarter and a half of the rings and rows, coarsest first.

    Parameters
    ----------
    mesh : Mesh
        The fine mesh.
    case : Case
        Its case.

    Returns
    -------
    list of Mesh
        Coarser meshes. Empty for small meshes.
    """
    if mesh.volume.numel() < DIRECT_CELLS:
        return []
    found: list[Mesh] = []
    size = mesh.volume.numel()
    for factor in (2, 4):
        grid = build_mesh(
            replace(case, nr=max(4, case.nr // factor), nz=max(12, case.nz // factor))
        )
        # A mesh that fits its boundaries may not shrink with the request.
        if grid.volume.numel() <= size / 2:
            found.insert(0, grid)
            size = grid.volume.numel()
    return found


def prolong(coarse: Steady, fine: Steady) -> torch.Tensor:
    """Carry the state of a solved case to another mesh of it, as a first guess.

    Parameters
    ----------
    coarse : Steady
        Solved state.
    fine : Steady
        Solver on the target mesh.

    Returns
    -------
    torch.Tensor
        State on the target mesh.
    """

    def middle(edges: torch.Tensor) -> torch.Tensor:
        return (edges[1:] + edges[:-1]) / 2

    def carry(a: torch.Tensor) -> torch.Tensor:
        for dim, (old, new) in enumerate(((coarse.m.z, fine.m.z), (coarse.m.x, fine.m.x))):
            old, new = middle(old), middle(new)
            i = torch.searchsorted(old, new).clamp(1, len(old) - 1)
            share = ((new - old[i - 1]) / (old[i] - old[i - 1])).clamp(0, 1)
            shape = [-1 if d == dim else 1 for d in range(a.ndim)]
            a = torch.lerp(
                a.index_select(dim, i - 1), a.index_select(dim, i), share.view(shape)
            )
        return a

    x = carry(coarse.x)
    if fine.spray:
        # The loading spans decades. Interpolate its logarithm.
        n = fine.first
        x[..., n] = carry(coarse.x[..., n].clamp_min(TRACE).log()).exp()
    if fine.turbulent:
        # The wall function sets the dissipation from the distance to the wall.
        with torch.no_grad():
            x[:, -1, 7] = fine.evaluate(x).epsilon[:, -1].log()
    return x


def records(mesh: Mesh, case: Case, limit: int = 150) -> Iterator[dict[str, Any]]:
    """Yield the iterations of a steady solve as dashboard frames, the last with gradients.

    Large meshes are solved on coarser ones first, each starting from the one
    before. A change of mesh sends a new header. If no mesh converges, the
    iteration restarts from a transient run of the case's duration. If only
    coarser ones do, the result is that of the finest of them, with a warning.
    The time of a frame is its iteration number.

    Parameters
    ----------
    mesh : Mesh
        Mesh to solve on.
    case : Case
        The case.
    limit : int, optional
        Largest number of iterations per mesh.

    Yields
    ------
    dict
        Headers, frames and notes of the solve.
    """
    shown, offset = mesh, 0
    # The finest solution so far and its last frame.
    solved: Steady | None = None
    held: dict[str, Any] | None = None

    def header(grid: Mesh) -> dict[str, Any]:
        nonlocal shown
        shown = grid
        return {
            "grid": grid.grid(),
            "case": case.json(),
            "steady": True,
            "tolerance": TOLERANCE,
        }

    def attempt(
        grid: Mesh, start: Steady | Dryer | None, patience: int | None
    ) -> Iterator[dict[str, Any]]:
        """Yield the frames of one solve on one mesh. The last one is kept back, in held.

        Parameters
        ----------
        grid : Mesh
            Mesh of this solve.
        start : Steady or Dryer or None
            Earlier solution or transient run to start from.
        patience : int or None
            Iterations allowed without halving the best residual.

        Yields
        ------
        dict
            A header when the mesh changes, then the frames.
        """
        nonlocal solved, held, offset
        steady = Steady(grid, case)
        first = prolong(start, steady) if isinstance(start, Steady) else start
        frame = None
        try:
            for _ in steady.iterate(
                start=first, tolerance=TOLERANCE, limit=limit, patience=patience
            ):
                if grid is not shown:
                    yield header(grid)
                if frame is not None:
                    yield frame
                frame = steady.frame()
                frame["time"] = frame["step"] = offset + steady.iterations
        finally:
            offset += steady.iterations
        solved, held = steady, frame

    for grid in (*coarser(mesh, case), mesh):
        if held is not None:
            yield held
            held = None
        previous = solved
        try:
            yield from attempt(grid, previous, PATIENCE if previous else None)
        except ArithmeticError:
            if previous is not None:
                held = previous.frame()
                held["time"] = held["step"] = offset
    if solved is None:
        dryer = Dryer(mesh, case)
        for i in range(case.steps):
            dryer.step(case.dt if i < case.steps - 1 else case.duration - dryer.time)
            if i % 20 == 0:
                yield {"note": f"Transient start · {dryer.time:.2f} / {case.duration:g} s"}
        yield from attempt(mesh, dryer, None)
    assert solved is not None  # attempt() sets both or raises
    assert held is not None
    steady = solved
    if steady.m is not mesh:
        rows, rings = steady.m.volume.shape
        held["warning"] = (
            f"No steady state on {mesh.volume.shape[1]} × {mesh.volume.shape[0]} cells. "
            f"Showing the one found on {rings} × {rows}."
        )
        if shown is not steady.m:
            yield header(steady.m)
    outputs = [name for name in OUTPUTS if held.get(name) is not None]
    held["trajectories"] = steady.trajectories()
    held["sensitivities"] = steady.sensitivities(outputs)
    for output in outputs:
        influence = steady.influence(output)
        for unknown, name, size in SOURCES:
            key = f"influence_{output}_{name}"
            held["fields"][key] = (size * influence[unknown]).flatten().tolist()
    if steady.m.volume.numel() <= TANGENT_CELLS:
        # Five digits are plenty to colour a cell and keep the record small.
        held["tangents"] = {
            name: {
                key: [float(f"{v:.5g}") for v in value.flatten().tolist()]
                for key, value in fields.items()
            }
            for name, fields in steady.tangents().items()
        }
    held["converged"] = True
    yield held


def main() -> None:
    """Solve a case file and print its report, and optionally one gradient."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", help="case JSON, as exported by the dashboard")
    parser.add_argument("--gradient", metavar="OUTPUT", help="also print d OUTPUT / d inputs")
    args = parser.parse_args()
    with Path(args.case).open() as file:
        case = Case.read(json.load(file))
    steady = Steady(build_mesh(case), case).solve(log=print)
    print(json.dumps(steady.report(), indent=2))
    if args.gradient:
        for name, value in steady.gradient(args.gradient).items():
            print(f"d {args.gradient} / d {name} = {value:.6g}")


if __name__ == "__main__":
    main()
