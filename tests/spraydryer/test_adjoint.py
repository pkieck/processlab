"""Reverse differentiation of the transient model against finite differences."""

import pytest
import torch

from cases import flat
from processlab.spraydryer.adjoint import Adjoint
from processlab.spraydryer.mesh import FP, build_mesh
from processlab.spraydryer.model import Dryer
from processlab.spraydryer.physics import root
from processlab.spraydryer.transport import Stencil, operator, solve

SMALL = {"nr": 3, "nz": 6, "turbulence": "k-epsilon", "dt": 0.1}


def settle(fields):
    """Solve the transient model to steady state, ready for differentiation."""
    return Adjoint(flat(fields)).solve(tolerance=1e-11, limit=4000)


@pytest.fixture(scope="module")
def steady():
    """Settled adjoint of the small case."""
    return settle(SMALL)


def fields(seed, nz=6, nr=4):
    """Random volumes, face fluxes and diffusion conductances from a seed."""
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape: int):
        """Uniform random tensor from the seeded generator."""
        return torch.rand(*shape, generator=rng, dtype=FP)

    volume = 0.5 + rand(nz, nr)
    z, r = rand(nz + 1, nr) - 0.5, rand(nz, nr + 1) - 0.5
    return rand, volume, z, r, rand(nz + 1, nr), rand(nz, nr + 1)


@pytest.mark.parametrize("diffusion", [False, True])
def test_differentiable_stencil_matches_the_native_one(diffusion):
    """The traced operator has the same weights as the native one."""
    _, volume, z, r, *spread = fields(1)
    spread = spread if diffusion else ()
    native = operator(volume, 0.25, z, r, *spread).weights
    traced = operator(volume.clone().requires_grad_(), 0.25, z, r, *spread).weights
    assert traced.requires_grad
    assert torch.allclose(traced, native, rtol=1e-14, atol=0)


@pytest.mark.parametrize(("components", "each"), [(1, False), (3, False), (2, True)])
def test_transport_solve_gradient(components, each):
    """The transposed solve gives the gradient for the right-hand side and the matrix."""
    rand, volume, z, r, dz, dr = fields(2)
    weights = operator(volume, 0.25, z, r, dz, dr).weights
    matrices = [
        (weights * (1 + 0.1 * n)).requires_grad_() for n in range(components if each else 1)
    ]
    rhs = (rand(*volume.shape, components) - 0.5).requires_grad_()

    def solution(rhs, *matrices: torch.Tensor):
        """Solve with one stencil per weight tensor."""
        return solve([Stencil(a) for a in matrices], rhs)

    assert torch.autograd.gradcheck(solution, (rhs, *matrices), atol=1e-7)


def test_pressure_solve_gradient():
    """The pressure solve passes a finite-difference gradient check."""
    case = flat({"nr": 4, "nz": 6})
    poisson = Dryer(build_mesh(case), case).flow.projection.poisson
    rhs = torch.randn(6, 4, dtype=FP, generator=torch.Generator().manual_seed(3))
    assert torch.autograd.gradcheck(poisson.solve, (rhs.requires_grad_(),), atol=1e-7)


def test_root_carries_the_derivative_of_the_root():
    """The root has the implicit derivatives with respect to its parameters."""
    # x³ + a x = b has dx/da = -x / (3x² + a) and dx/db = 1 / (3x² + a).
    a = torch.tensor([1.0, 2.0], dtype=FP, requires_grad=True)
    b = torch.tensor([3.0, 0.5], dtype=FP, requires_grad=True)
    lo, hi = torch.zeros(2, dtype=FP), torch.full((2,), 5.0, dtype=FP)
    x = root(lambda x: b - x**3 - a * x, lo, hi)
    plain = root(lambda x: b.detach() - x**3 - a.detach() * x, lo, hi)
    assert torch.equal(x.detach(), plain)
    da, db = torch.autograd.grad(x.sum(), (a, b))
    slope = 3 * plain**2 + a.detach()
    assert torch.allclose(da, -plain / slope, rtol=1e-12)
    assert torch.allclose(db, 1 / slope, rtol=1e-12)


def test_tensor_inputs_leave_the_model_unchanged():
    """The traced model steps like the plain model."""
    case = flat(SMALL)
    plain = Dryer(build_mesh(case), case)
    traced = Adjoint(case).dryer
    for _ in range(20):
        plain.step(case.dt)
        with torch.no_grad():
            traced.step(case.dt)
    # Tensor arithmetic rounds the boundary values differently from floats.
    for a, b in ((plain.gas, traced.gas), (plain.p, traced.p), (plain.flow.u, traced.flow.u)):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    ("output", "name"), [("moisture", "Hot air.air_temp"), ("temperature", "Nozzle.diameter")]
)
def test_gradient_matches_finite_differences(steady, output, name):
    """Adjoint gradients agree with central differences of settled runs."""
    gradient = steady.gradient(output, wrt=[name])[name]
    key = name.split(".")[1]
    value = steady.inputs[name].item()
    step = 1e-3 * value
    high, low = (
        settle({**SMALL, key: value + sign * step}).report()[output] for sign in (1, -1)
    )
    assert gradient == pytest.approx((high - low) / (2 * step), rel=1e-4)


def test_gradient_of_a_function_of_the_outputs(steady):
    """The gradient of a product of outputs follows the product rule."""
    names = ["Hot air.air", "Nozzle.feed"]
    moisture = steady.gradient("moisture", wrt=names)
    powder = steady.gradient("powder_out", wrt=names)
    # Water leaving with the powder per second: d(a b) = a db + b da.
    out = steady.report()
    water = steady.gradient(lambda out: out["moisture"] * out["powder_out"], wrt=names)
    for name in names:
        expected = out["moisture"] * powder[name] + out["powder_out"] * moisture[name]
        assert water[name] == pytest.approx(expected, rel=1e-4)


def test_unsteady_flow_is_reported():
    """A solve that does not settle raises an error naming unsteady flow."""
    with pytest.raises(ArithmeticError, match="unsteady"):
        Adjoint(flat({"nr": 4, "nz": 6, "dt": 0.1})).solve(limit=100)
