"""Forward model against balances, limits and expected behaviour."""

import numpy as np
import pytest

from processlab.beltdryer.case import Case, Zone
from processlab.beltdryer.model import LOOP, Belt, distribute, size_classes
from processlab.beltdryer.physics import ergun, packed_transfer
from processlab.gas import CL, density, gas_enthalpy, saturation_humidity

SMALL = {"layers": 4, "classes": 3, "stations": 12}


def solve(**fields: object):
    """Solve a small case and return the model, frames and summary."""
    belt = Belt(Case.read(SMALL | fields))
    *frames, last = belt.records()
    return belt, frames, last["summary"]


def test_size_classes_follow_each_distribution():
    """Size classes follow each distribution type."""
    d, share = size_classes(Case.read({"classes": 31}))
    assert share.sum() == pytest.approx(1)
    assert d[15] == pytest.approx(4000e-6)  # the middle class sits at the median
    assert share[:15].sum() == pytest.approx(share[16:].sum())
    assert np.all(np.diff(d) > 0)
    # 63.2 % of an RRSB distribution is finer than its characteristic size.
    d, share = size_classes(Case.read({"distribution": "rrsb", "classes": 40}))
    assert share[d < 4000e-6].sum() == pytest.approx(1 - np.exp(-1), abs=0.03)
    d, share = size_classes(
        Case.read({"distribution": "table", "sizes": [[3000, 3], [1000, 1]]})
    )
    assert d.tolist() == [1e-3, 3e-3] and share.tolist() == [0.25, 0.75]
    d, share = size_classes(Case.read({"classes": 1}))
    assert d.tolist() == [4e-3] and share.tolist() == [1]


def test_layer_exchange_conserves_water_and_energy():
    """One layer conserves water and energy."""
    belt = Belt(Case.read({"classes": 5, "diffusivity": 1e-9}))
    c = belt.case
    rng = np.random.default_rng(2)
    x = rng.uniform(0.05, 1.2, (5, 7))
    t = rng.uniform(15, 95, (5, 7))
    flux, humidity, gas_temp = 0.7, 0.02, 110.0
    dx, dt, out_temp, out = belt.exchange(x, t, gas_temp, humidity, flux)
    water = -(belt.mass * dx).sum(0)
    assert flux * (out - humidity) == pytest.approx(water, rel=1e-12)
    solids = (belt.mass * ((c.heat_capacity + CL * x) * dt + CL * t * dx)).sum(0)
    gas = flux * (gas_enthalpy(out_temp, out) - gas_enthalpy(gas_temp, humidity))
    assert gas == pytest.approx(-solids, rel=1e-10)
    assert (dx[:, 0] <= 0).all() or (saturation_humidity(t) < humidity).any()


def test_wet_solids_settle_at_the_wet_bulb_temperature():
    """Wet solids sit near the wet bulb."""
    # A thin bed in plenty of air: every particle sees the inlet gas.
    zone = {"name": "A", "length": 1, "air_temp": 80, "velocity": 2}
    fields = {"feed": 800, "width": 0.5, "speed": 0.5, "moisture": 3}
    _, frames, _ = solve(**fields, classes=1, layers=1, zones=[zone])
    t = frames[-1]["temperature"]
    assert frames[-1]["moisture"] > 1  # still in the constant-rate period
    # Wet bulb and adiabatic saturation of air at 80 °C and 8 g/kg both lie near 30 °C.
    assert 27 < t < 33
    assert frames[-1]["drying_rate"] > 0


def test_fine_classes_dry_first_and_diffusion_holds_back_the_coarse():
    """Fines dry first and diffusion slows the coarse classes."""
    _, _, free = solve(feed=4000, speed=0.2, spread=2.2, classes=5)
    _, frames, slow = solve(feed=4000, speed=0.2, spread=2.2, classes=5, diffusivity=3e-10)
    for summary in (free, slow):
        assert np.all(np.diff(summary["by_class"]) > 0)
    assert slow["by_class"][-1] > free["by_class"][-1]
    assert slow["by_class"][0] == pytest.approx(free["by_class"][0], abs=0.05)
    assert slow["moisture"] > free["moisture"]
    assert 0 < slow["above_target"] < 1
    assert frames[0]["moisture"] == 1 and frames[-1]["moisture"] == pytest.approx(
        slow["moisture"]
    )


def test_one_class_differs_from_a_distribution_with_the_same_median():
    """A single class differs from a distribution with the same median."""
    _, _, single = solve(feed=4000, speed=0.2, classes=1, diffusivity=3e-10)
    _, _, spread = solve(feed=4000, speed=0.2, classes=6, spread=2.2, diffusivity=3e-10)
    assert single["moisture_max"] - single["moisture_min"] < spread["moisture_max"]
    assert abs(single["moisture"] - spread["moisture"]) > 0.01


def test_air_direction_decides_which_side_dries_first():
    """The air inlet side dries first."""

    def profile(direction):
        zone = {
            "name": "A",
            "length": 4,
            "air_temp": 120,
            "velocity": 0.8,
            "direction": direction,
        }
        # Without a belt loss the bed is the same seen from either side.
        return solve(zones=[zone], belt_loss=0)[2]["by_layer"]

    up, down = profile("up"), profile("down")
    assert up[0] < up[-1] and down[0] > down[-1]
    assert up == pytest.approx(down[::-1], rel=1e-3)


def test_recirculation_closes_its_loop_and_saves_heat():
    """Recirculation converges and saves heat."""

    def zones(share):
        return [
            {"name": "A", "length": 8, "air_temp": 130, "velocity": 0.8, "recirculation": share}
        ]

    belt, _, loop = solve(zones=zones(0.7))
    _, _, fresh = solve(zones=zones(0))
    zone = loop["zones"][0]
    c = belt.case
    mixed = 0.3 * c.ambient_humidity + 0.7 * zone["exhaust_humidity"]
    assert zone["inlet_humidity"] == pytest.approx(mixed, abs=2 * LOOP)
    assert fresh["zones"][0]["inlet_humidity"] == c.ambient_humidity
    assert loop["specific_energy"] < fresh["specific_energy"]
    assert loop["moisture"] > fresh["moisture"]
    for summary in (loop, fresh):
        assert abs(summary["errors"]["water"]) < 1e-12
        assert 2500 < summary["specific_energy"] < 6000


def test_water_found_in_the_exhaust_matches_the_solids():
    """Exhaust water matches water lost."""
    _, frames, summary = solve(layers=8, classes=4, stations=120)
    assert max(abs(z["balance"]) for z in summary["zones"]) < 0.02
    dry = Case().dry_feed * 3600
    assert summary["evaporation"] == pytest.approx(dry * (1 - summary["moisture"]), rel=1e-9)
    assert summary["product"] == pytest.approx(dry * (1 + summary["moisture"]))
    assert [f["zone"] for f in frames] == sorted(f["zone"] for f in frames)
    assert frames[-1]["x"] == pytest.approx(12)


def test_turning_mixes_the_bed_and_keeps_its_water_and_heat():
    """A transfer mixes and conserves."""
    belt = Belt(Case.read(SMALL))
    rng = np.random.default_rng(5)
    x, t = rng.uniform(0, 1, (4, 3)), rng.uniform(20, 90, (4, 3))
    mixed_x, mixed_t = belt.turn(x, t)
    assert belt.inventory(mixed_x, mixed_t) == pytest.approx(belt.inventory(x, t))
    assert np.ptp(mixed_x, 0).max() == 0 and np.ptp(mixed_t, 0).max() == 0

    def spread(turn):
        zones = [
            {"name": "A", "length": 6, "air_temp": 130, "velocity": 0.8},
            {"name": "B", "length": 6, "air_temp": 110, "velocity": 0.8, "turn": turn},
        ]
        summary = solve(feed=4000, speed=0.2, zones=zones)[2]
        return summary["moisture_max"] - summary["moisture_min"]

    assert spread(True) < 0.7 * spread(False)


def test_bed_height_and_pressure_drop():
    """Bed height and pressure drops match Ergun and the belt."""
    c = Case()
    assert c.bed_height == pytest.approx(1500 / 3600 / (720 * 2 * 0.0025))
    belt, frames, summary = solve()
    zone, first = c.zones[0], summary["zones"][0]
    # At the feed end the whole bed is at the wet-bulb temperature.
    rho = density(140, first["inlet_humidity"])
    speed = frames[0]["velocity"] * rho / density(45, first["inlet_humidity"])
    gradient = ergun(speed, belt.sauter, 0.4, density(45, first["inlet_humidity"]), 1.93e-5)
    assert frames[0]["bed_drop"] == pytest.approx(gradient * c.bed_height, rel=0.1)
    assert frames[0]["belt_drop"] == pytest.approx(
        100 * rho * frames[0]["velocity"] ** 2, rel=0.01
    )
    assert first["pressure_drop"] == pytest.approx(
        frames[0]["bed_drop"] + frames[0]["belt_drop"]
    )
    assert frames[0]["fields"]["pressure"] == sorted(
        frames[0]["fields"]["pressure"], reverse=True
    )
    assert belt.sauter < 4000e-6
    assert summary["fan"] > 0 and zone.direction == "up"
    assert not any("lifts" in w for w in summary["warnings"])
    lifted = solve(zones=[Zone("Fast", 4, 120, 6.0).__dict__])[2]
    assert any("lifts the bed" in w for w in lifted["warnings"])


def test_air_shares_one_plenum_pressure_along_a_zone():
    """A zone has one plenum pressure."""
    linear, quadratic = np.array([100.0, 100, 300, 300, 300]), np.full(5, 50.0)
    pressure, flux = distribute(linear, quadratic, 0.8)
    assert (flux[:-1] + flux[1:]).sum() / 8 == pytest.approx(0.8)
    assert linear * flux + quadratic * flux**2 == pytest.approx(np.full(5, pressure))
    assert flux[0] > flux[-1]
    assert distribute(np.full(4, 200.0), np.full(4, 80.0), 0.5)[1] == pytest.approx(
        np.full(4, 0.5)
    )

    _, frames, summary = solve()
    for index, zone in enumerate(summary["zones"]):
        mine = [f for f in frames if f["zone"] == index]
        total = [f["bed_drop"] + f["belt_drop"] for f in mine]
        assert total == pytest.approx([zone["pressure_drop"]] * len(mine))
        assert zone["velocity"][0] < Case().zones[index].velocity < zone["velocity"][1]
    # A high belt loss evens the air out.
    stiff = solve(belt_loss=5000)[2]["zones"][0]["velocity"]
    loose = summary["zones"][0]["velocity"]
    assert stiff[1] - stiff[0] < 0.5 * (loose[1] - loose[0])


def test_shrinking_particles_settle_the_bed_and_ease_the_air():
    """Shrinkage lowers bed and drop."""
    belt, frames, shrunk = solve(shrinkage=0.6)
    rigid = solve()[2]
    c = belt.case
    assert frames[0]["bed_height"] == pytest.approx(c.bed_height)
    by_class = np.array(shrunk["by_class"])
    volume = (1 - 0.6 * (1 - by_class / c.moisture)) @ belt.share
    assert shrunk["bed_height"] == pytest.approx(c.bed_height * volume, rel=0.02)
    assert shrunk["zones"][-1]["pressure_drop"] < 0.8 * rigid["zones"][-1]["pressure_drop"]
    assert abs(shrunk["errors"]["water"]) < 1e-12
    x = np.array([[1.0], [0.5], [0.0]])
    assert belt.volume(x)[:, 0] == pytest.approx([1, 0.7, 0.4])


def test_zones_that_lead_air_backwards_are_solved_together():
    """Backward air links form blocks."""

    def blocks(*supplies: object):
        zones = [
            {"name": f"Z{i}", "length": 2, "supply": supply}
            for i, supply in enumerate(supplies)
        ]
        belt = Belt(Case.read(SMALL | {"zones": zones}))
        return belt.blocks(belt.wiring())

    assert blocks({}, {}, {}) == [(0, 0), (1, 1), (2, 2)]
    assert blocks({}, {"Z0": 0.5}, {"Z1": 0.5}) == [(0, 0), (1, 1), (2, 2)]
    assert blocks({"Z1": 0.5}, {}, {}) == [(0, 1), (2, 2)]
    assert blocks({}, {"Z3": 0.2}, {}, {}, {}) == [(0, 0), (1, 3), (4, 4)]
    assert blocks({"Z1": 0.5}, {"Z2": 0.5}, {}, {"Z0": 0.1}) == [(0, 2), (3, 3)]


def test_air_cascade_closes_the_network():
    """A counter-current cascade converges and balances."""

    def zones(first, second):
        return [
            {"name": "A", "length": 4, "air_temp": 130, "recirculation": 0.2, "supply": first},
            {"name": "B", "length": 4, "air_temp": 110, "supply": second},
            {"name": "C", "length": 4, "air_temp": 90},
        ]

    belt, _, cascade = solve(zones=zones({"B": 0.5, "C": 0.2}, {"C": 0.6}))
    a, b, c = cascade["zones"]
    ambient = belt.case.ambient_humidity
    assert c["inlet_humidity"] == ambient
    assert b["inlet_humidity"] == pytest.approx(
        0.4 * ambient + 0.6 * c["exhaust_humidity"], abs=3 * LOOP
    )
    mixed = 0.1 * ambient + 0.2 * a["exhaust_humidity"]
    mixed += 0.5 * b["exhaust_humidity"] + 0.2 * c["exhaust_humidity"]
    assert a["inlet_humidity"] == pytest.approx(mixed, abs=3 * LOOP)
    assert a["fresh"] == pytest.approx(0.1 * a["air"])
    assert c["vent"] == pytest.approx(c["air"] - 0.2 * a["air"] - 0.6 * b["air"])
    assert abs(cascade["errors"]["air"]) < 1e-12 and abs(cascade["errors"]["water"]) < 1e-12
    separate = solve(zones=zones({}, {}))[2]
    assert cascade["specific_energy"] < separate["specific_energy"]
    assert cascade["fresh_air"] < separate["fresh_air"]
    # Three zones without a backward link take one block each and fewer marches.
    assert separate["marches"] < cascade["marches"]


def test_impossible_wiring_is_refused():
    """Impossible air wiring raises an error."""

    def zones(first, second, velocity=0.8):
        return [
            {"name": "A", "length": 4, "supply": first},
            {"name": "B", "length": 4, "velocity": velocity, "supply": second},
        ]

    with pytest.raises(ValueError, match="without fresh air"):
        solve(zones=zones({"B": 1}, {"A": 1}))
    with pytest.raises(ValueError, match="is drawn from it"):
        solve(zones=zones({"B": 0.9}, {}, velocity=0.3))
    with pytest.raises(ValueError, match="other zones"):
        Case.read({"zones": zones({"A": 0.5}, {})})
    with pytest.raises(ValueError, match="other zones"):
        Case.read({"zones": zones({"X": 0.5}, {})})
    with pytest.raises(ValueError, match="more than all"):
        Case.read(
            {
                "zones": [
                    {"name": "A", "recirculation": 0.6, "supply": {"B": 0.5}},
                    {"name": "B"},
                ]
            }
        )


def test_packed_bed_transfer_limits():
    """The transfer correlation has the expected limits."""
    assert packed_transfer(0.0, 0.4, 0.7) == pytest.approx(1.9 * 2, rel=1e-3)
    assert packed_transfer(1000, 0.4, 0.7) > packed_transfer(100, 0.4, 0.7) > 3.8
