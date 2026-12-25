"""Body-fitted annular finite volumes. All arrays indexed [axial, radial]."""

from dataclasses import dataclass
from itertools import pairwise
from math import pi
from typing import Any

import torch
from torch import Tensor

from .case import Atomizer, Axis, Case, GasInlet, Outlet, Wall

FP = torch.float64


@dataclass
class Mesh:
    """Annular finite-volume mesh. Lengths are in m, areas in m² and volumes in m³.

    Attributes
    ----------
    z : torch.Tensor
        Axial face stations.
    radius : torch.Tensor
        Outer radius at each station.
    x : torch.Tensor
        Fractional radii at ring edges.
    volume : torch.Tensor
        Cell volumes.
    caps : torch.Tensor
        Annulus areas.
    sides : torch.Tensor
        Revolved side areas.
    patches : dict of str to torch.Tensor
        Face areas of each boundary patch, by patch name.
    inlet_rings : dict of str to slice
        Rings covered by each gas inlet, by patch name.
    nozzle_row : int
        Index of the cell row that receives the spray.
    nozzle_rings : slice
        Rings covered by the spray.
    """

    z: Tensor  # axial face stations
    radius: Tensor  # outer radius at each station
    x: Tensor  # fractional radii at ring edges
    volume: Tensor
    caps: Tensor  # annulus areas
    sides: Tensor  # revolved side areas
    patches: dict[str, Tensor]
    inlet_rings: dict[str, slice]
    nozzle_row: int
    nozzle_rings: slice

    @property
    def centers(self) -> torch.Tensor:
        """Fractional radius at the middle of each ring.

        Returns
        -------
        torch.Tensor
            One value per ring.
        """
        return (self.x[1:] + self.x[:-1]) / 2

    @property
    def mid_radius(self) -> torch.Tensor:
        """Wall radius at the middle of each row.

        Returns
        -------
        torch.Tensor
            One value per row, m.
        """
        return (self.radius[1:] + self.radius[:-1]) / 2

    def grid(self) -> dict[str, Any]:
        """Describe the mesh in JSON types for the dashboard.

        Returns
        -------
        dict
            Stations, radii, cell counts, nozzle row, total volume and patch areas.
        """
        nz, nr = self.volume.shape
        return {
            "z": self.z.tolist(),
            "radius": self.radius.tolist(),
            "x": self.x.tolist(),
            "nz": nz,
            "nr": nr,
            "nozzle_row": self.nozzle_row,
            "volume": self.volume.sum().item(),
            "areas": {name: area.sum().item() for name, area in self.patches.items()},
        }


def axial_grid(case: Case) -> tuple[torch.Tensor, torch.Tensor, list[int], int]:
    """Fit the nozzle plane and every corner while preserving wall patch indices.

    Parameters
    ----------
    case : Case
        Case with the profile, the nozzle depth and the number of rows.

    Returns
    -------
    radius : torch.Tensor
        Wall radius at each axial station, m.
    z : torch.Tensor
        Axial stations, m.
    counts : list of int
        Number of rows on each profile segment.
    nozzle_row : int
        Index of the station at the nozzle depth.
    """
    depth = case.atomizer.depth
    vertices = [case.profile[0]]
    owners = []
    for i, ((_, z0), (r1, z1)) in enumerate(pairwise(case.profile)):
        if z0 < depth < z1:
            vertices.append([case.radius_at(depth), depth])
            owners.append(i)
        vertices.append([r1, z1])
        owners.append(i)
    v = torch.tensor(vertices, dtype=FP)
    lengths = v[:, 1].diff()
    rows = torch.ones_like(lengths, dtype=torch.long)
    for _ in range(case.nz - len(rows)):
        rows[(lengths / rows).argmax()] += 1
    stations = [v[:1]]
    counts = [0] * (len(case.profile) - 1)
    for i, n in enumerate(rows.tolist()):
        a, b = v[i], v[i + 1]
        stations.append(a + torch.linspace(0, 1, n + 1, dtype=FP)[1:-1, None] * (b - a))
        stations.append(b[None, :])
        counts[owners[i]] += n
    radius, z = torch.cat(stations).T.contiguous()
    return radius, z, counts, int(torch.searchsorted(z, depth))


def build_mesh(case: Case) -> Mesh:
    """Validate a case and build its mesh.

    Parameters
    ----------
    case : Case
        Case to mesh.

    Returns
    -------
    Mesh
        The body-fitted mesh.

    Raises
    ------
    ValueError
        If the case is invalid.
    """
    case.validate()
    radius, z, counts, nozzle_row = axial_grid(case)
    edges = case.radial_edges
    nr = max(case.nr, len(edges) - 1)
    cuts: dict[float, int] = {0: 0}
    parts = [torch.zeros(1, dtype=FP)]
    for i, (lo, hi) in enumerate(pairwise(edges), start=1):
        remaining = len(edges) - 1 - i
        cuts[hi] = min(nr - remaining, max(cuts[lo] + 1, round(nr * hi)))
        parts.append(torch.linspace(lo, hi, cuts[hi] - cuts[lo] + 1, dtype=FP)[1:])
    x = torch.cat(parts)
    a, b = radius[:-1, None], radius[1:, None]
    dz = z.diff()[:, None]
    rings = pi * x.square().diff()
    caps = radius[:, None].square() * rings
    volume = dz * (a * a + a * b + b * b) / 3 * rings
    sides = pi * (a + b) * x * torch.hypot(dz, (b - a) * x)
    patches, inlet_rings = {}, {}
    walls = sides[:, -1].split(counts)
    for p in case.patches:
        match p:
            case GasInlet():
                band = slice(cuts[p.inner], cuts[p.outer])
                inlet_rings[p.name] = band
                patches[p.name] = caps[0, band]
            case Atomizer():  # exactly one, see Case.validate
                # Intersect the actual spray annulus with the grid in either mode.
                inner = case.spray_inner
                clipped = x.clamp(inner, p.spray)
                area = pi * radius[nozzle_row] ** 2 * clipped.square().diff()
                nozzle_rings = slice(int((x[1:] <= inner).sum()), int((x[:-1] < p.spray).sum()))
                patches[p.name] = area[nozzle_rings]
            case Outlet():
                patches[p.name] = caps[-1]
            case Axis():
                patches[p.name] = sides[:, 0]
            case Wall():
                patches[p.name] = walls[p.segment]
    return Mesh(
        z, radius, x, volume, caps, sides, patches, inlet_rings, nozzle_row, nozzle_rings
    )
