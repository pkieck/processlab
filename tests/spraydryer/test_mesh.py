"""Geometry of the mesh and rejection of bad case input."""

import json
from math import hypot, pi

import pytest

from cases import flat
from processlab.spraydryer.case import Case
from processlab.spraydryer.mesh import build_mesh


@pytest.mark.parametrize("bottom", [0.5, 0.12, 0.85])
def test_frustum(bottom):
    """Volume and patch areas of a frustum match the formulas."""
    a, h = 0.5, 1.7
    case = flat({"profile": [[a, 0], [bottom, h]], "walls": ["Shell"]})
    restored = Case.read(json.loads(json.dumps(case.json())))
    assert case == restored
    mesh = build_mesh(restored)
    areas = mesh.grid()["areas"]
    assert mesh.volume.sum().item() == pytest.approx(
        pi * h * (a * a + a * bottom + bottom**2) / 3
    )
    assert (mesh.volume > 0).all()
    assert areas["Axis"] == 0
    assert areas["Shell"] == pytest.approx(pi * (a + bottom) * hypot(h, a - bottom))
    assert areas[case.inlets[0].name] == pytest.approx(pi * a * a)
    assert areas["Exhaust"] == pytest.approx(pi * bottom**2)
    assert areas[case.atomizer.name] == pytest.approx(pi * (a * case.atomizer.spray) ** 2)


@pytest.mark.parametrize(
    "bad",
    [
        {"air": -1},
        {"nz": 5.1},
        {"dt": 0},
        {"profile": [[0, 0], [1, 1]]},
        {"profile": [[1, 0], [1, 0]]},
        {"walls": []},
        {"name": "Axis"},
        {"foo": 1},
        {"feed": True},
    ],
)
def test_bad_input(bad):
    """Invalid fields raise ValueError."""
    with pytest.raises(ValueError):
        flat(bad)
