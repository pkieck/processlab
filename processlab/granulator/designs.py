"""Starting cases offered by the dashboard."""

from typing import Any

from .case import Case


def designs() -> dict[str, tuple[str, str, Case]]:
    """Name, description and case by key.

    Returns
    -------
    dict
        For each design key, its name, its description and its checked case.
    """
    continuous = {"mode": "continuous", "duration": 40, "interval": 0.25}
    cycle = continuous | {"discharge": "screen-mill", "max_diameter": 3000, "classes": 300}
    train = continuous | {"discharge": "weir", "seed_feed": 1, "bed_mass": 40, "duration": 20}
    train |= {"nuclei_diameter": 250, "nuclei_spread": 30}

    def chamber(name: str) -> dict[str, Any]:
        """Return the JSON fields of a spraying chamber with the given name.

        Parameters
        ----------
        name : str
            Chamber name.

        Returns
        -------
        dict
            Name, length (m), velocity (m/s), air temperature (°C) and spray (kg/h).
        """
        return {"name": name, "length": 0.4, "velocity": 1.6, "air_temp": 90, "spray": 10}

    cooler = chamber("Cooler") | {"air_temp": 40, "spray": 0}
    gap = {"weir": "underflow", "weir_height": 0.03}
    presets = {
        "batch": (
            "Batch coating",
            (
                "Two hours of spraying onto 15 kg of 500 µm cores. Every particle gains the "
                "same layer thickness."
            ),
            {},
        ),
        "bottom": (
            "Batch coating, bottom spray",
            (
                "The nozzle sits in the distributor and sprays upward into a shallow bed. "
                "Part of the spray passes through and leaves as dust, which returns as nuclei."
            ),
            {"nozzle": "bottom", "nozzle_height": 0, "bed_mass": 4, "jet_voidage": 0.985},
        ),
        "classifier": (
            "Continuous, classifying outlet",
            "A steady feed of fine nuclei balances the product leaving above the 900 µm cut.",
            continuous | {"seed_feed": 0.02},
        ),
        "cycle": (
            "Continuous, screen and mill",
            (
                "Bed material is screened outside the granulator. Oversize is milled to 600 µm "
                "and returned as nuclei. The size distribution settles."
            ),
            cycle | {"mill_diameter": 600},
        ),
        "oscillating": (
            "Screen and mill, oscillating",
            (
                "Milling to 450 µm makes too many nuclei at once. Bed size and product rate "
                "cycle without settling."
            ),
            cycle | {"duration": 60},
        ),
        "chambers": (
            "Three chambers with overflow weirs",
            (
                "A horizontal granulator. Nuclei enter the first chamber, solids pass over "
                "0.3 m weirs, and the last chamber cools the product without spray."
            ),
            train | {"chambers": [chamber("Spray 1"), chamber("Spray 2"), cooler]},
        ),
        "gaps": (
            "Three chambers with underflow gaps, screens and mill",
            (
                "Solids pass under the first two weirs, which levels the bed weights. The "
                "stream over the last weir is screened and the oversize milled back into "
                "the first chamber."
            ),
            train
            | cycle
            | {"seed_feed": 0, "mill_diameter": 600, "duration": 30}
            | {"chambers": [chamber("A") | gap, chamber("B") | gap, chamber("C")]},
        ),
        "wet": (
            "Batch, too much spray",
            "Spraying 45 kg/h exceeds what the air can evaporate. The bed surface floods.",
            {"spray": 45, "duration": 1.5, "interval": 0.025},
        ),
    }
    return {
        key: (name, text, Case.read(values)) for key, (name, text, values) in presets.items()
    }
