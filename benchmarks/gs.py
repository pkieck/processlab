"""Compare eager Torch red-black GS and the native line GS on one momentum solve."""

from collections.abc import Callable
from statistics import median
from time import perf_counter

import torch

from processlab.spraydryer.case import Case
from processlab.spraydryer.mesh import build_mesh
from processlab.spraydryer.model import Dryer
from processlab.spraydryer.transport import Stencil, operator


def torch_gs(matrix: Stencil, rhs: torch.Tensor) -> torch.Tensor:
    """Solve a five-point system by red-black Gauss–Seidel in eager Torch.

    Parameters
    ----------
    matrix : Stencil
        Diagonal and four neighbour weights per cell.
    rhs : torch.Tensor
        Right-hand side per row, ring and field.

    Returns
    -------
    torch.Tensor
        The solution, with the shape of rhs.

    Raises
    ------
    ArithmeticError
        If the residual stays above the tolerance after 1024 rounds of three sweeps.
    """
    nz, nr, nf = rhs.shape
    padded = rhs.new_zeros(nz + 2, nr + 2, nf)
    x = padded[1:-1, 1:-1]
    diagonal, *weights = matrix.weights[..., None].unbind(2)
    neighbors = (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:])
    # Two strided rectangles per color. Cache views so each sweep needs
    # only vector operations and no Python loop over individual cells.
    blocks = []
    for color in (0, 1):
        for row in (0, 1):
            idx = (slice(row, None, 2), slice(row ^ color, None, 2))
            pairs = [(w[idx], u[idx]) for w, u in zip(weights, neighbors, strict=True)]
            blocks.append((x[idx], rhs[idx], diagonal[idx], pairs))

    tolerance = 1e-14 * rhs.abs().sum((0, 1))
    for _ in range(1024):
        for _ in range(3):
            for target, b, diag, pairs in blocks:
                target.copy_(b)
                for w, u in pairs:
                    target.addcmul_(w, u)
                target.div_(diag)
        residual = rhs.clone()
        for w, u in zip(weights, neighbors, strict=True):
            residual.addcmul_(w, u)
        residual -= diagonal * x
        if (residual.abs().sum((0, 1)) <= tolerance).all():
            return x
    raise ArithmeticError("Red-black GS failed to converge")


def benchmark(nr: int, nz: int, dt: float) -> None:
    """Time both solvers on the momentum system after ten steps and print the medians.

    Parameters
    ----------
    nr : int
        Rings of the mesh.
    nz : int
        Rows of the mesh.
    dt : float
        Time step (s).
    """
    c = Case(nr=nr, nz=nz, dt=dt)
    m = build_mesh(c)
    dryer = Dryer(m, c)
    for _ in range(10):
        dryer.step(dt)
    f = dryer.flow
    matrix = operator(m.volume, dt, f.z, f.radial, f.dz, f.dr)
    rhs = m.volume[..., None] * f.u + dt * f._sources()
    rhs[..., :2] -= dt * m.volume[..., None] * f.grad

    def native() -> torch.Tensor:
        return matrix.solve(rhs)

    def red_black() -> torch.Tensor:
        return torch_gs(matrix, rhs)

    torch.testing.assert_close(native(), red_black(), atol=1e-10, rtol=1e-10)

    def time_ms(solve: Callable[[], torch.Tensor]) -> float:
        times = []
        for _ in range(15):
            start = perf_counter()
            solve()
            times.append(1000 * (perf_counter() - start))
        return median(times)

    print(
        f"{nr} × {nz}, dt={dt:g} s | native {time_ms(native):.3f} ms"
        f" | Torch {time_ms(red_black):.3f} ms"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    benchmark(16, 48, 0.01)
    benchmark(32, 96, 0.001)
    benchmark(96, 240, 0.001)
