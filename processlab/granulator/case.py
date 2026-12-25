"""Public case format. Flows in kg/h, times in h, diameters in µm, temperatures in °C."""

from dataclasses import asdict, dataclass, field, fields
from math import isfinite
from typing import Any

MODES = ("batch", "continuous")
DISCHARGES = ("classifier", "screen-mill", "weir")
WEIRS = ("overflow", "underflow")
GRIDS = ("linear", "geometric")
NOZZLES = ("top", "bottom")


@dataclass
class Chamber:
    """One chamber of a horizontal granulator, with the weir at its downstream end."""

    name: str = "Chamber"
    length: float = 0.4  # along the solids path, m
    velocity: float = 1.6  # superficial, at the inlet temperature, m/s
    air_temp: float = 90
    spray: float = 10  # kg solution or suspension/h
    weir: str = "overflow"  # solids pass over its crest, or under it through a gap
    weir_height: float = 0.3  # crest height of an overflow weir, gap height of an underflow, m


CHAMBER_LIMITS = {
    "length": (0.02, 20),
    "velocity": (0.01, 20),
    "air_temp": (1, 400),
    "spray": (0, 1e5),
    "weir_height": (0.002, 20),
}


@dataclass
class Case:
    """One simulation case: apparatus, gas, spray, bed, operation and numerics."""

    mode: str = "batch"

    # Apparatus and fluidizing gas
    diameter: float = 0.4  # bed cross-section, m
    height: float = 1.5  # of the vessel from the distributor to the exhaust, m
    air: float = 900  # kg dry air/h
    air_temp: float = 90
    humidity: float = 0.008  # kg vapour/kg dry air
    wall_loss: float = 0  # heat loss conductance UA, W/K
    ambient: float = 20

    # Spray
    spray: float = 20  # kg solution or suspension/h
    solids: float = 0.3  # mass fraction of solids in the spray
    spray_temp: float = 20
    overspray: float = (
        0  # share of sprayed solids that dries to nuclei before reaching a particle
    )
    dust_return: float = 1  # share of the dust the filter returns to the bed. The rest leaves.
    dust_integration: float = 0  # share of the returned dust that sticks to particles as layer
    nuclei_diameter: float = 150
    nuclei_spread: float = 25  # standard deviation of the mass distribution, µm
    film_thickness: float = 50  # liquid film on wetted surface, µm
    nozzle: str = "top"  # sprays down onto the bed, or up from below
    nozzle_height: float = 0.8  # above the distributor, m
    drop_diameter: float = 40
    drop_velocity: float = 20  # of the drops along the spray axis, m/s
    jet_voidage: float = 0.97  # in the spray jet, where the atomizing air thins the bed

    # Bed
    bed_mass: float = 15  # initial dry hold-up, and the setpoint in continuous operation, kg
    bed_temp: float = 20  # at the start
    seed_diameter: float = 500
    seed_spread: float = 40
    particle_density: float = 1500  # apparent density of cores and the sprayed layer, kg/m³
    heat_capacity: float = 1500  # dry solids, J/(kg K)
    mixing_time: float = 5  # for solids to mix over the bed height, s

    # Continuous operation
    discharge: str = "classifier"
    seed_feed: float = 0  # external nuclei, kg/h, with the nuclei size distribution
    max_discharge: float = 500  # capacity of the conveying behind the outlet, kg/h
    outlet_diameter: float = 0.05  # round opening in the side wall, m
    outlet_height: float = 0.1  # of its centre above the distributor, m
    outlet_coefficient: float = 0.5  # discharge coefficient, sharp-edged orifice
    cut_diameter: float = 900  # classifying outlet
    cut_sharpness: float = 0.08  # standard deviation of the separation over the cut size
    screen_upper: float = 1000
    screen_lower: float = 700
    mill_diameter: float = 450
    mill_spread: float = 60

    # Horizontal granulator. An empty list leaves the single round vessel above.
    chambers: list[Chamber] = field(default_factory=list)
    width: float = 0.3  # of all chambers, across the solids path, m
    weir_coefficient: float = 0.6  # discharge coefficient of weirs and gaps

    # Numerics
    compartments: int = 8  # over the bed height
    grid: str = "linear"  # class widths: equal, or growing in proportion to size
    classes: int = 200
    min_diameter: float = 20  # lower end of a geometric grid. A linear grid starts at zero.
    max_diameter: float = 2000
    duration: float = 2
    interval: float = 0.05  # between reported snapshots

    def json(self) -> dict[str, Any]:
        """Return the case as JSON data.

        Returns
        -------
        dict
            Every field by name, with the chambers as dicts.
        """
        return asdict(self)

    @classmethod
    def read(cls, data: Any) -> "Case":
        """Build a case from JSON data and check it.

        Parameters
        ----------
        data : Any
            A dict of case fields. Missing fields keep their defaults.

        Returns
        -------
        Case
            The checked case.

        Raises
        ------
        ValueError
            If data is not a dict, has an unknown field or fails a check.
        """
        if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
            raise ValueError("Expected a case object")
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown case field {min(unknown)}")
        data = data.copy()
        if "chambers" in data:
            if not isinstance(data["chambers"], list):
                raise ValueError("Expected a list of chambers")
            try:
                data["chambers"] = [Chamber(**entry) for entry in data["chambers"]]
            except TypeError as exc:
                raise ValueError("Missing or unexpected chamber field") from exc
        case = cls(**data)
        case.validate()
        return case

    def check_chambers(self) -> None:
        """Check the chambers and that they agree with the mode and the discharge.

        Raises
        ------
        ValueError
            If a chamber field or a combination of fields is not allowed.
        """
        if not self.chambers:
            if self.discharge == "weir":
                raise ValueError("A weir outlet needs chambers")
            return
        if self.mode != "continuous":
            raise ValueError("Chambers need continuous mode")
        if self.discharge == "classifier":
            raise ValueError("With chambers the discharge is weir or screen-mill")
        if len(self.chambers) > 12:
            raise ValueError("Use at most 12 chambers")
        names = set()
        for chamber in self.chambers:
            if not isinstance(chamber.name, str) or not 0 < len(chamber.name) <= 40:
                raise ValueError("Use chamber names of 1–40 characters")
            if chamber.name in names:
                raise ValueError("Chamber names must be distinct")
            names.add(chamber.name)
            if chamber.weir not in WEIRS:
                raise ValueError(f"{chamber.name} weir must be overflow or underflow")
            for key, (lo, hi) in CHAMBER_LIMITS.items():
                value = getattr(chamber, key)
                if (
                    type(value) not in (int, float)
                    or not isfinite(value)
                    or not lo <= value <= hi
                ):
                    raise ValueError(f"{chamber.name} {key} must be between {lo} and {hi}")
            if chamber.weir_height >= self.height:
                raise ValueError(f"{chamber.name} weir must be lower than the vessel")
        if self.chambers[-1].weir != "overflow":
            raise ValueError("The last chamber needs an overflow weir. It sets the bed level")

    def validate(self) -> None:
        """Check every field and the relations between them.

        Raises
        ------
        ValueError
            If a field is out of its limits or two fields disagree.
        """
        if self.mode not in MODES:
            raise ValueError("mode must be batch or continuous")
        if self.discharge not in DISCHARGES:
            raise ValueError("discharge must be classifier, screen-mill or weir")
        self.check_chambers()
        if self.nozzle not in NOZZLES:
            raise ValueError("nozzle must be top or bottom")
        if type(self.compartments) is not int:
            raise ValueError("compartments must be an integer")
        if self.grid not in GRIDS:
            raise ValueError("grid must be linear or geometric")
        for key, (lo, hi) in LIMITS.items():
            value = getattr(self, key)
            if type(value) not in (int, float) or not isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}")
        if type(self.classes) is not int:
            raise ValueError("classes must be an integer")
        if self.duration / self.interval > 5000:
            raise ValueError("Use at most 5000 snapshots")
        top = self.max_diameter
        bottom = self.min_diameter if self.grid == "geometric" else 0
        if bottom >= top / 2:
            raise ValueError("min_diameter must be below half of max_diameter")
        for key in ("seed", "nuclei", "mill"):
            mean, spread = getattr(self, key + "_diameter"), getattr(self, key + "_spread")
            if mean + 2 * spread > top or mean - 2 * spread < bottom:
                raise ValueError(
                    f"{key}_diameter ± 2 {key}_spread must lie within the size grid"
                )
        if self.nozzle_height > self.height:
            raise ValueError("nozzle_height must lie within the vessel height")
        if self.outlet_height + self.outlet_diameter / 2 > self.height:
            raise ValueError("The outlet opening must lie within the vessel height")
        if self.outlet_height < self.outlet_diameter / 2:
            raise ValueError("The outlet opening must lie above the distributor")
        if self.outlet_diameter >= self.diameter:
            raise ValueError("outlet_diameter must be smaller than the bed diameter")
        if max(self.cut_diameter, self.screen_upper) >= top:
            raise ValueError("Cut and screen sizes must be below max_diameter")
        if self.screen_lower >= self.screen_upper:
            raise ValueError("screen_lower must be smaller than screen_upper")
        if self.mill_diameter >= self.screen_upper:
            raise ValueError("mill_diameter must be smaller than screen_upper")


LIMITS = {
    "diameter": (0.05, 10),
    "air": (1, 1e6),
    "air_temp": (15, 300),
    "humidity": (0, 0.2),
    "wall_loss": (0, 1e5),
    "ambient": (-50, 100),
    "spray": (0, 1e5),
    "solids": (0.01, 1),
    "spray_temp": (5, 95),
    "overspray": (0, 0.9),
    "nuclei_diameter": (1, 20000),
    "nuclei_spread": (0.1, 5000),
    "film_thickness": (1, 1000),
    "nozzle_height": (0, 20),
    "dust_return": (0, 1),
    "dust_integration": (0, 1),
    "width": (0.02, 20),
    "weir_coefficient": (0.05, 1),
    "height": (0.05, 50),
    "drop_diameter": (1, 1000),
    "drop_velocity": (0.1, 200),
    "jet_voidage": (0.5, 0.999),
    "mixing_time": (0.1, 10000),
    "compartments": (1, 40),
    "bed_mass": (0.01, 1e5),
    "bed_temp": (5, 200),
    "seed_diameter": (1, 20000),
    "seed_spread": (0.1, 5000),
    "particle_density": (100, 10000),
    "heat_capacity": (100, 10000),
    "seed_feed": (0, 1e5),
    "max_discharge": (0.001, 1e6),
    "outlet_diameter": (0.002, 2),
    "outlet_height": (0.001, 20),
    "outlet_coefficient": (0.05, 1),
    "cut_diameter": (1, 20000),
    "cut_sharpness": (0.001, 1),
    "screen_upper": (1, 20000),
    "screen_lower": (1, 20000),
    "mill_diameter": (1, 20000),
    "mill_spread": (0.1, 5000),
    "classes": (20, 2000),
    "min_diameter": (0.1, 10000),
    "max_diameter": (10, 50000),
    "duration": (0.001, 1000),
    "interval": (0.0001, 100),
}
