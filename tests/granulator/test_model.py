"""Tests of the granulator model: balances, grids, spray, outlets and weirs."""

from math import log, pi, sqrt
from typing import Any

import numpy as np
import pytest

from processlab.gas import CL, saturation_humidity
from processlab.granulator.case import Case
from processlab.granulator.designs import designs
from processlab.granulator.model import Granulator, limited
from processlab.granulator.physics import impingement
from processlab.granulator.train import build


def run(**fields: Any):
    """Run a vessel case and return the model and all its frames."""
    model = Granulator(Case.read(fields))
    return model, list(model.frames())


def test_batch_growth_matches_the_mass_balance():
    """Check that batch growth adds the sprayed mass as an equal layer on every particle."""
    model, frames = run(seed_spread=5, classes=400, max_diameter=1200, duration=2, interval=0.5)
    first, last = frames[0], frames[-1]
    # Every particle gains the same layer, so 15 kg of cores growing to 27 kg scale by
    # the cube root.
    grown = 500 * (27 / 15) ** (1 / 3)
    assert last["bed_mass"] == pytest.approx(27, rel=1e-12)
    assert last["d50"] == pytest.approx(grown, rel=2e-3)
    assert last["layer"] == pytest.approx((grown - 500) / 2, rel=5e-3)
    assert last["particles"] == pytest.approx(first["particles"], rel=1e-12)
    assert (model.count >= -1e-9 * model.count.max()).all()
    # The spread of a narrow distribution survives the transport across 35 classes.
    assert last["d90"] - last["d10"] < 3 * (first["d90"] - first["d10"])
    assert max(abs(e) for e in last["errors"].values()) < 1e-9


def test_growth_rate_is_proportional_to_surface():
    """Check that the growth rate conserves mass and number and follows the surface."""
    model = Granulator(Case.read({"classes": 800}))
    c = model.case
    deposit = c.spray * c.solids / 3600
    change, speed, pace = model.grow(model.count, deposit)
    assert speed == pytest.approx(2 * deposit / (c.particle_density * model.surface), rel=1e-3)
    assert pace == pytest.approx(speed / model.width[0])
    assert change @ model.m == pytest.approx(deposit, rel=1e-12)
    assert change.sum() == pytest.approx(0, abs=1e-6 * abs(change).max())


def test_limited_face_values_stay_between_neighbours():
    """Check that the limiter stays within neighbouring values and is exact for a line."""
    rng = np.random.default_rng(4)
    count = rng.random(50)
    face = limited(count)
    padded = np.concatenate(([0.0], count))
    low = np.minimum(padded[:-2], np.minimum(count[:-1], count[1:]))
    high = np.maximum(padded[:-2], np.maximum(count[:-1], count[1:]))
    assert (face >= low - 1e-12).all() and (face <= high + 1e-12).all()
    assert limited(np.arange(1.0, 9)) == pytest.approx(np.arange(1.5, 8.5))


def test_bed_settles_where_evaporation_matches_the_spray():
    """Check that evaporation and outlet gas settle to the balance of the spray water."""
    _, frames = run(duration=1, interval=0.25)
    last = frames[-1]
    c = Case()
    assert last["evaporation"] == pytest.approx(c.spray * (1 - c.solids), rel=5e-3)
    assert last["outlet_humidity"] == pytest.approx(
        c.humidity + last["evaporation"] / c.air, rel=1e-12
    )
    # With far more transfer area than needed the gas leaves at the temperature of the
    # top of the bed.
    assert last["outlet_temp"] == pytest.approx(last["profile"]["solid_temp"][-1], abs=0.01)
    assert 0 < last["wetting"] < 0.01
    assert last["outlet_humidity"] < saturation_humidity(last["bed_temp"])
    assert c.spray_temp < last["bed_temp"] < c.air_temp
    assert not last["warnings"]


def test_wall_loss_cools_the_bed_and_closes_the_energy_balance():
    """Check that wall loss lowers the bed temperature and the energy balance closes."""
    _, warm = run(duration=0.5, interval=0.5)
    model, cool = run(duration=0.5, interval=0.5, wall_loss=200)
    assert cool[-1]["bed_temp"] < warm[-1]["bed_temp"] - 1
    assert model.totals["wall_heat"] > 0
    assert abs(cool[-1]["errors"]["energy"]) < 1e-9
    heat = model.solids * model.case.heat_capacity + model.water.sum() * CL
    assert model.energy.sum() == pytest.approx(heat * model.temperature)


def test_too_much_spray_floods_the_bed():
    """Check that excess spray wets the whole surface and warns."""
    _, frames = run(**designs()["wet"][2].json())
    assert frames[-1]["wetting"] == 1
    assert any("fully wetted" in w for w in frames[-1]["warnings"])
    assert frames[-1]["moisture"] > frames[len(frames) // 2]["moisture"] > 0
    assert abs(frames[-1]["errors"]["water"]) < 1e-9


def test_classifying_outlet_reaches_a_steady_product():
    """Check that the classifying outlet settles with product rate equal to the feed."""
    _, frames = run(**designs()["classifier"][2].json())
    last = frames[-1]
    assert last["product_rate"] == pytest.approx(20 * 0.3 + 0.02, rel=5e-3)
    assert last["bed_mass"] == pytest.approx(15, rel=1e-9)
    assert last["product_d50"] > 850
    assert frames[-1]["d32"] == pytest.approx(frames[-20]["d32"], rel=2e-3)
    assert abs(last["errors"]["solids"]) < 1e-12


def test_screen_mill_cycle_settles_or_oscillates_with_the_mill_size():
    """Check that the mill size decides whether the screen-mill cycle settles."""

    def swing(key):
        """Run a design for 40 h and return the relative swing of d32 in the second half."""
        _, frames = run(**designs()[key][2].json() | {"duration": 40})
        tail = [f["d32"] for f in frames[len(frames) // 2 :]]
        assert abs(frames[-1]["errors"]["solids"]) < 1e-12
        assert frames[-1]["product"] == pytest.approx(frames[-1]["sprayed"], rel=0.05)
        assert 600 < frames[-1]["product_d50"] < 1000
        return (max(tail) - min(tail)) / np.mean(tail)

    assert swing("cycle") < 0.08
    assert swing("oscillating") > 0.3


def test_grid_and_distribution_are_normalized():
    """Check the normalization of q3, the initial mass, the surface and the grid size."""
    model = Granulator(Case())
    q3 = np.array(model.density(model.count))
    assert q3 @ model.width * 1e6 == pytest.approx(1)
    assert model.solids == pytest.approx(15)
    assert model.surface == pytest.approx(pi * model.count @ model.d**2)
    assert len(model.grid()["diameters"]) == 200


def test_geometric_grid_agrees_with_the_linear_grid():
    """Check that the geometric and linear grids give the same batch growth."""
    fields = {"seed_spread": 25, "max_diameter": 1200, "duration": 2, "interval": 1}
    _, linear = run(**fields, classes=400)
    model, geometric = run(**fields, classes=400, grid="geometric", min_diameter=50)
    assert np.diff(np.log(model.edges)) == pytest.approx(log(1200 / 50) / 400)
    for key in ("d10", "d50", "d90", "d32", "layer"):
        assert geometric[-1][key] == pytest.approx(linear[-1][key], rel=3e-3)
    assert geometric[-1]["bed_mass"] == pytest.approx(27, rel=1e-12)
    assert geometric[-1]["particles"] == pytest.approx(geometric[0]["particles"], rel=1e-12)
    q3 = np.array(geometric[-1]["q3"])
    assert q3 @ model.width * 1e6 == pytest.approx(1)
    assert (model.count >= -1e-9 * model.count.max()).all()


def test_geometric_grid_resolves_nuclei_beside_coarse_product():
    """Check the screen-mill cycle on a geometric grid with fewer classes."""
    case = designs()["cycle"][2].json() | {"grid": "geometric", "classes": 150, "duration": 20}
    _, frames = run(**case)
    assert abs(frames[-1]["errors"]["solids"]) < 1e-12
    assert frames[-1]["product"] == pytest.approx(frames[-1]["sprayed"], rel=0.1)
    assert 700 < frames[-1]["product_d50"] < 1000


def test_spray_lands_next_to_the_nozzle():
    """Check where top and bottom spray wet the bed and how the air profile runs."""
    _, top = run(duration=0.5, interval=0.5)
    _, bottom = run(duration=0.5, interval=0.5, nozzle="bottom", nozzle_height=0)
    for frames, wet in ((top, -1), (bottom, 0)):
        profile = frames[-1]["profile"]
        assert sum(profile["spray"]) == pytest.approx(1)
        assert profile["spray"][wet] > 0.95
        assert np.argmax(profile["wetting"]) == wet % 8
        assert np.argmin(profile["solid_temp"]) == 7  # the air has cooled by the time it leaves
        assert frames[-1]["wetting_max"] > 1.5 * frames[-1]["wetting"]
        assert frames[-1]["spray_dust"] == pytest.approx(0, abs=1e-12)
        assert max(abs(e) for e in frames[-1]["errors"].values()) < 1e-9
    # The air warms the solids at the bottom and reaches the bed temperature on its way up.
    assert np.all(np.diff(top[-1]["profile"]["gas_temp"]) < 0)
    assert np.all(np.diff(top[-1]["profile"]["gas_humidity"]) > 0)
    assert len(top[-1]["profile"]["height"]) == 8
    assert top[-1]["profile"]["height"][-1] < top[-1]["bed_height"]


def test_bottom_spray_passes_through_a_shallow_dilute_bed():
    """Check the spray that passes the bed and a submerged top nozzle."""
    fields = {"nozzle": "bottom", "nozzle_height": 0, "duration": 0.2, "interval": 0.2}
    model, deep = run(**fields)
    _, shallow = run(**fields, bed_mass=1.5, jet_voidage=0.99)
    assert deep[-1]["spray_passing"] < 1e-6
    passing = shallow[-1]["spray_passing"]
    assert 0.02 < passing < 0.9
    assert shallow[-1]["spray_dust"] == pytest.approx(passing)
    assert any("passes through the bed" in w for w in shallow[-1]["warnings"])
    # Drops that miss the bed still evaporate, and their solids return as nuclei.
    assert abs(shallow[-1]["errors"]["water"]) < 1e-9
    assert abs(shallow[-1]["errors"]["solids"]) < 1e-12
    assert shallow[-1]["spray_reach"] > deep[-1]["spray_reach"]
    spread, lost, _ = model.deposition(model.flow(model.temperature))
    assert spread.sum() + lost == pytest.approx(1)
    # A top nozzle below the bed surface wets nothing above itself.
    _, sunk = run(nozzle_height=0.2, duration=0.1, interval=0.1)
    profile = sunk[-1]["profile"]
    assert all(
        x == 0 for x, h in zip(profile["spray"], profile["height"], strict=True) if h > 0.3
    )
    assert sum(profile["spray"]) == pytest.approx(1)


def test_slow_mixing_lets_the_spray_zone_cool_and_flood_first():
    """Check that slow mixing raises temperature differences and wetting in the spray zone."""
    _, fast = run(duration=0.5, interval=0.5)
    _, slow = run(duration=0.5, interval=0.5, mixing_time=300)

    def spread(frames):
        """Return the range of solids temperatures over the compartments."""
        return np.ptp(frames[-1]["profile"]["solid_temp"])

    assert spread(fast) < 2 and spread(slow) > 10
    assert slow[-1]["wetting_max"] > 2 * fast[-1]["wetting_max"]
    # The hot air from below still dries the spray zone: it wets more, but does not flood.
    assert slow[-1]["wetting_max"] < 0.1 and not slow[-1]["warnings"]
    assert slow[-1]["evaporation"] == pytest.approx(fast[-1]["evaporation"], rel=0.02)


def test_one_compartment_is_the_well_mixed_bed():
    """Check that one compartment matches very fast mixing."""
    _, one = run(duration=0.5, interval=0.5, compartments=1)
    _, many = run(duration=0.5, interval=0.5, mixing_time=0.1)
    assert one[-1]["outlet_temp"] == pytest.approx(one[-1]["bed_temp"], abs=0.01)
    assert many[-1]["bed_temp"] == pytest.approx(one[-1]["bed_temp"], abs=0.1)
    assert many[-1]["evaporation"] == pytest.approx(one[-1]["evaporation"], rel=2e-3)


def test_impingement_efficiency_limits():
    """Check the limits and the trend of the impingement efficiency."""
    assert impingement(1e-6, 100) < 1e-10
    assert impingement(1e6, 100) == pytest.approx(1, abs=1e-5)
    assert impingement(0.25, 1000) == pytest.approx(0.25)
    assert impingement(2, 0.5) < impingement(2, 10) < impingement(2, 100)


@pytest.mark.parametrize("limit", [1, 30, 50, 90])
def test_impingement_efficiency_has_no_jumps(limit):
    """Check that the efficiency is continuous at the limits of the tabulated ranges."""
    below, above = impingement(1, limit * (1 - 1e-9)), impingement(1, limit * (1 + 1e-9))
    assert below == pytest.approx(above, rel=1e-6)


def test_side_outlet_passes_nothing_above_the_bed_and_limits_when_small():
    """Check the flow through the side outlet against its position and size."""
    steady = {"mode": "continuous", "seed_feed": 0.02, "duration": 3, "interval": 0.5}
    free = run(**steady)[1][-1]
    assert free["outlet_covered"] == 1 and free["product"] > 0
    # Jones and Davidson: C ρ0 A √(2 g H0), here for a small opening deep in the bed.
    model = Granulator(Case.read(steady | {"outlet_diameter": 0.004, "outlet_height": 0.05}))
    gas = model.flow(model.temperature)
    depth = (gas["height"] - 0.05) * (1 - gas["voidage"]) / 0.6
    expected = 0.5 * 900 * pi * 0.002**2 * sqrt(2 * 9.81 * depth)
    passing, covered = model.outlet(gas)
    assert covered == 1 and passing.sum() == pytest.approx(expected, rel=1e-3)
    assert np.flatnonzero(passing).tolist() == [int(0.05 / gas["height"] * 8)]

    high = run(**steady, outlet_height=1.4)[1][-1]
    assert high["outlet_covered"] == 0 and high["product"] == 0
    assert high["bed_mass"] > free["bed_mass"]
    assert any("below the outlet" in w for w in high["warnings"])

    small = run(**steady, outlet_diameter=0.004)[1][-1]
    assert small["freeboard"] == pytest.approx(1.5 - small["bed_height"])
    assert 0 < small["product"] < free["product"]
    assert any("limits the discharge" in w for w in small["warnings"])
    for frame in (free, high, small):
        assert max(abs(e) for e in frame["errors"].values()) < 1e-9

    # A half-covered opening passes less than half: the head above it is small.
    half = Granulator(
        Case.read(steady | {"outlet_height": gas["height"], "outlet_diameter": 0.1})
    )
    passing, covered = half.outlet(gas)
    assert covered == pytest.approx(0.5, abs=0.03)
    full = Granulator(Case.read(steady | {"outlet_height": 0.1, "outlet_diameter": 0.1}))
    assert passing.sum() < 0.5 * full.outlet(gas)[0].sum()


def test_dust_is_removed_or_returned_as_nuclei_or_as_layer():
    """Check mass and particle numbers for the three fates of the dust."""
    spray = {"overspray": 0.2, "duration": 1, "interval": 0.5}
    (_, nuclei), (_, removed), (_, layered) = (
        run(**spray),
        run(**spray, dust_return=0),
        run(**spray, dust_integration=1),
    )
    sprayed = 20 * 0.3
    assert nuclei[-1]["bed_mass"] == pytest.approx(15 + sprayed)
    assert removed[-1]["bed_mass"] == pytest.approx(15 + 0.8 * sprayed)
    assert removed[-1]["dust_lost"] == pytest.approx(0.2 * sprayed)
    assert removed[-1]["dust_rate"] == pytest.approx(0.2 * sprayed)
    assert layered[-1]["bed_mass"] == pytest.approx(15 + sprayed)
    # Dust that sticks adds no particles. Dust that stays loose does.
    assert layered[-1]["particles"] == pytest.approx(layered[0]["particles"], rel=1e-9)
    assert removed[-1]["particles"] == pytest.approx(removed[0]["particles"], rel=1e-9)
    assert nuclei[-1]["particles"] > 1.5 * nuclei[0]["particles"]
    assert layered[-1]["d50"] > removed[-1]["d50"]
    for frames in (nuclei, removed, layered):
        assert max(abs(e) for e in frames[-1]["errors"].values()) < 1e-9


def chambers(*weirs: Any, **fields: Any):
    """Run a train with one chamber per weir dict and return its frames."""
    row = [
        {"name": f"C{i}", "length": 0.4, "velocity": 1.6, "spray": 10} | weir
        for i, weir in enumerate(weirs)
    ]
    case = {"mode": "continuous", "discharge": "weir", "bed_mass": 40, "seed_feed": 1}
    case |= {"nuclei_diameter": 250, "nuclei_spread": 30, "duration": 12, "interval": 1}
    return list(build(Case.read(case | {"chambers": row} | fields)).frames())


def test_overflow_weirs_hold_the_bed_at_their_crest_and_pass_the_feed_on():
    """Check bed levels and transfer rates with overflow weirs."""
    low = {"weir_height": 0.2}
    frames = chambers({}, low, {"spray": 0, "air_temp": 40})
    last = frames[-1]
    first, second, third = last["chambers"]
    # Each bed stands a little above its crest. The head drives the flow over it.
    assert 0.3 < first["bed_height"] < 0.32 and 0.2 < second["bed_height"] < 0.22
    # Steady state: every weir passes what was fed and sprayed upstream of it.
    assert first["transfer"] == pytest.approx(1 + 3, rel=0.03)
    assert second["transfer"] == pytest.approx(1 + 6, rel=0.03)
    assert last["product_rate"] == pytest.approx(1 + 6, rel=0.03)
    assert first["d50"] < second["d50"] and third["d50"] == pytest.approx(
        second["d50"], rel=0.05
    )
    assert third["bed_temp"] < 45 < second["bed_temp"]
    assert third["air"] > first["air"]  # the same velocity moves more cold air
    assert last["product_d50"] == pytest.approx(third["d50"], rel=0.02)
    assert all(abs(e) < 1e-9 for e in last["errors"].values())
    assert last["bed_mass"] == pytest.approx(sum(r["bed_mass"] for r in last["chambers"]))


def test_underflow_gaps_level_the_bed_weights():
    """Check that underflow gaps nearly level the bed weights."""
    gap = {"weir": "underflow", "weir_height": 0.03}
    last = chambers(gap, gap | {"length": 0.8}, {})[-1]
    drops = [r["pressure_drop"] for r in last["chambers"]]
    # A small difference in bed weight is left: it drives the solids through the gaps.
    assert drops[0] > drops[1] > drops[2]
    assert drops[0] == pytest.approx(drops[2], rel=0.03)
    masses = [r["bed_mass"] for r in last["chambers"]]
    assert masses[1] == pytest.approx(2 * masses[0], rel=0.02)
    # The hold-up still shifts as the particles coarsen, so the product is near the feed.
    assert last["product_rate"] == pytest.approx(1 + 9, rel=0.06)
    assert all(abs(e) < 1e-9 for e in last["errors"].values())


def test_weir_coefficient_sets_the_heads_whatever_the_exchange_step(monkeypatch):
    """Check that a tighter weir raises the levels and the exchange step does not."""
    gap = {"weir": "underflow", "weir_height": 0.03}
    cycle = {"discharge": "screen-mill", "duration": 1, "interval": 1}

    def heights(coefficient):
        last = chambers(gap, gap, {}, weir_coefficient=coefficient, **cycle)[-1]
        return [r["bed_height"] for r in last["chambers"]]

    free, tight = heights(0.6), heights(0.2)
    assert all(a < b for a, b in zip(free, tight, strict=True))
    assert free[0] > free[1] > 0.3  # the level falls along the solids path to the crest
    monkeypatch.setattr("processlab.granulator.train.STEP", 10.0)
    assert heights(0.6) == pytest.approx(free, rel=2e-3)


def test_chambers_share_the_wall_loss_by_length():
    """Check that the chambers split the heat loss conductance of the vessel."""
    case = designs()["chambers"][2].json() | {"wall_loss": 90}
    case["chambers"][0]["length"] = 0.8
    cells = build(Case.read(case)).cells
    assert [cell.case.wall_loss for cell in cells] == pytest.approx([45, 22.5, 22.5])


def test_screened_weir_stream_returns_fines_and_milled_oversize_to_the_first_chamber():
    """Check the screen-mill recycle of a train."""
    cycle = {"discharge": "screen-mill", "seed_feed": 0, "mill_diameter": 600}
    last = chambers({}, {}, max_diameter=3000, classes=300, duration=30, **cycle)[-1]
    assert last["recycle_rate"] > 0 and last["product"] > 0
    assert 700 < last["product_d50"] < 1000
    assert all(abs(e) < 1e-9 for e in last["errors"].values())


def test_chamber_cases_are_checked():
    """Check that invalid chamber cases are refused with a message."""

    def refused(**fields: Any):
        """Return the error message for an invalid chamber case."""
        row = fields.pop("chambers", [{"name": "A"}])
        case = {"mode": "continuous", "discharge": "weir", "chambers": row} | fields
        with pytest.raises(ValueError) as error:
            Case.read(case)
        return str(error.value)

    assert "continuous" in refused(mode="batch")
    assert "weir or screen-mill" in refused(discharge="classifier")
    assert "last chamber" in refused(chambers=[{"name": "A", "weir": "underflow"}])
    assert "distinct" in refused(chambers=[{"name": "A"}, {"name": "A"}])
    assert "chamber field" in refused(chambers=[{"name": "A", "air": 5}])
    assert "velocity" in refused(chambers=[{"name": "A", "velocity": 0}])
    assert "lower than the vessel" in refused(chambers=[{"name": "A", "weir_height": 2}])
    with pytest.raises(ValueError, match="needs chambers"):
        Case.read({"mode": "continuous", "discharge": "weir"})
