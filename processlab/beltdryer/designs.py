"""Starting cases offered by the dashboard."""

from .case import Case


def designs() -> dict[str, tuple[str, str, Case]]:
    """Name, description and case by key.

    Returns
    -------
    dict of str to tuple
        Name, description and validated `Case` of each design.
    """
    two_belts = [
        {"name": "Upper belt", "length": 6, "air_temp": 130, "velocity": 0.8,
         "direction": "up", "recirculation": 0.5},
        {"name": "Lower belt", "length": 6, "air_temp": 110, "velocity": 0.8,
         "direction": "up", "recirculation": 0.5, "turn": True},
    ]  # fmt: skip
    zones = Case().json()["zones"]
    cascade = [
        zones[0] | {"recirculation": 0, "supply": {"Zone 2": 0.7}},
        zones[1] | {"recirculation": 0, "supply": {"Zone 3": 0.7}},
        zones[2] | {"recirculation": 0},
    ]
    cooler = {"name": "Cooler", "length": 2, "air_temp": 20, "velocity": 0.8}
    recovery = [
        zones[0] | {"supply": {"Cooler": 0.3}},
        zones[1] | {"supply": {"Cooler": 0.3}},
        zones[2],
        cooler,
    ]
    presets = {
        "default": (
            "Three zones",
            (
                "Air flows up, down and up again through a 116 mm bed. Half of each zone's "
                "exhaust is recirculated."
            ),
            {},
        ),
        "coarse": (
            "Wide size distribution, slow coarse particles",
            (
                "Moisture diffusion inside the particles limits drying. Fines finish early "
                "while the coarse classes leave wet."
            ),
            {"spread": 2.2, "diffusivity": 3e-10, "classes": 8},
        ),
        "turned": (
            "Two belts with a transfer",
            (
                "The bed is mixed where it drops onto the second belt, which evens out the "
                "wet top layer."
            ),
            {"zones": two_belts},
        ),
        "fresh": (
            "Three zones without recirculation",
            (
                "All exhaust is vented. Drying is slightly faster and uses more heat per "
                "kilogram of water."
            ),
            {"zones": [z | {"recirculation": 0} for z in zones]},
        ),
        "cascade": (
            "Counter-current air cascade",
            (
                "Fresh air enters the last zone. Each zone takes 70 % of its air from the "
                "exhaust of the next one, so the air travels against the product."
            ),
            {"zones": cascade},
        ),
        "recovery": (
            "Cooling zone with heat recovery",
            (
                "A fourth zone cools the product with ambient air. Its warm exhaust replaces "
                "fresh air in the first two zones."
            ),
            {"zones": recovery},
        ),
        "shrinking": (
            "Shrinking product",
            (
                "Particles lose 60 % of their volume. The bed settles to less than half its "
                "height, its pressure drop falls and the air shifts along each zone."
            ),
            {"shrinkage": 0.6},
        ),
    }
    return {
        key: (name, text, Case.read(values)) for key, (name, text, values) in presets.items()
    }
