"""Checks of the preset dryer designs."""

from math import pi

import pytest

from processlab.spraydryer.case import Case
from processlab.spraydryer.designs import designs, starting_case
from processlab.spraydryer.mesh import build_mesh
from processlab.spraydryer.physics import density


def test_comparable_designs():
    """All designs share the air, feed and drop size."""
    for key, (_, _, c) in designs().items():
        mesh = build_mesh(c)
        assert sum(p.air for p in c.inlets) == pytest.approx(0.45)
        assert c.atomizer.feed == 0.01 and c.atomizer.diameter == 100
        assert mesh.z[mesh.nozzle_row].item() == pytest.approx(c.atomizer.depth)
        if key != "hollow":
            assert mesh.patches[c.atomizer.name].sum().item() == pytest.approx(pi * 0.01**2)


def test_presets_launch_drops_after_two_residence_times():
    """Drops launch after two residence times and have time to leave."""
    for c in (starting_case(), *(entry[2] for entry in designs().values())):
        c.validate()
        assert c.nr == 32 and c.nz >= 96
        flow = sum(p.air * (1 + p.humidity) / density(p.air_temp, p.humidity) for p in c.inlets)
        residence = build_mesh(c).volume.sum().item() / flow
        launch = c.trajectory_step * c.dt
        assert 0 <= launch - 2 * residence < c.dt * 1.001
        assert c.duration - launch > 1.5  # enough for every drop to leave


def test_pipe_extends_original_chamber_and_moves_injection():
    """The pipe and lance designs share a lengthened chamber and differ in nozzle depth."""
    cases = designs()
    pipe, lance = cases["pipe"][2], cases["lance"][2]
    assert pipe.profile == lance.profile
    assert pipe.profile[:2] == [[0.125, 0], [0.125, 0.3]]
    for (r, z), (base_r, base_z) in zip(pipe.profile[2:], Case().profile, strict=True):
        assert r == base_r and z == pytest.approx(base_z + 0.65)
    assert pipe.atomizer.depth == pipe.profile[1][1]
    assert lance.atomizer.depth == pipe.profile[2][1] + 0.25
    assert pipe.atomizer.depth < lance.atomizer.depth
