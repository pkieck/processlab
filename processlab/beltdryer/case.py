"""Public case format.

SI units except °C, µm for particle sizes, kg/h feed and m/min belt speed.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from math import isfinite
from typing import Any, Self

DISTRIBUTIONS = ("lognormal", "rrsb", "table")
DIRECTIONS = ("up", "down")


@dataclass
class Zone:
    """One drying zone along the belt, with its own air supply.

    Attributes
    ----------
    name : str
        Zone name, 1 to 40 characters, distinct within a case.
    length : float
        Length along the belt, m.
    air_temp : float
        Air temperature at the bed inlet, °C.
    velocity : float
        Superficial air velocity at the bed inlet, m/s.
    direction : str
        ``"up"`` or ``"down"`` through the bed.
    recirculation : float
        Share of the inlet air taken from the zone's own exhaust.
    turn : bool
        Whether the bed is mixed on entering the zone.
    supply : dict of str to float
        Share of the inlet air taken from the exhaust of other zones, by zone name.
    """

    name: str = "Zone"
    length: float = 4  # m
    air_temp: float = 120  # at the bed inlet
    velocity: float = 0.8  # superficial, at the bed inlet, m/s
    direction: str = "up"  # through the bed from the belt side, or down onto it
    recirculation: float = 0  # share of this zone's inlet air taken from its own exhaust
    turn: bool = False  # mix the bed on entering, as at a transfer between belts
    # Share of this zone's inlet air taken from the exhaust of other zones, by zone name.
    supply: dict[str, float] = field(default_factory=dict)


@dataclass
class Economics:
    """Prices and recovery assumptions. They do not act on the drying. Illustrative defaults.

    Attributes
    ----------
    energy_price : float
        Price of heater fuel or steam, €/kWh.
    electricity_price : float
        Price of electricity, €/kWh.
    heater_efficiency : float
        Heat into the air per unit of purchased energy.
    fan_pressure : float
        Pressure loss of ducts and filters, on top of bed and belt, Pa.
    fan_efficiency : float
        Fan efficiency.
    other_cost : float
        Labour, maintenance and capital, €/h.
    condenser_temperature : float
        Temperature of the exhaust leaving the heat recovery, °C.
    recovery_efficiency : float
        Share of the ideal recovery down to that temperature.
    """

    energy_price: float = 0.08  # €/kWh of heater fuel or steam
    electricity_price: float = 0.2  # €/kWh
    heater_efficiency: float = 0.9  # heat into the air per unit of purchased energy
    fan_pressure: float = 1000  # Pa of ducts and filters, on top of bed and belt
    fan_efficiency: float = 0.65
    other_cost: float = 0  # €/h of labour, maintenance and capital
    condenser_temperature: float = 20  # °C, exhaust leaving the heat recovery
    recovery_efficiency: float = 0.7  # share of the ideal recovery down to that temperature


def default_zones() -> list[Zone]:
    """Build the three zones of the default case.

    Returns
    -------
    list of Zone
        New zone objects.
    """
    return [
        Zone("Zone 1", 4, 140, 0.8, "up", 0.5),
        Zone("Zone 2", 4, 120, 0.8, "down", 0.5),
        Zone("Zone 3", 4, 90, 0.6, "up", 0.6),
    ]


def default_sizes() -> list[list[float]]:
    """Build the default size table.

    Returns
    -------
    list of list of float
        Rows of particle diameter (µm) and mass share.
    """
    return [[1000, 0.1], [2000, 0.25], [4000, 0.35], [6000, 0.2], [9000, 0.1]]


@dataclass
class Case:
    """Complete input of one belt dryer run.

    Attributes
    ----------
    feed : float
        Wet solids fed to the belt, kg/h.
    moisture : float
        Water loading of the feed, kg/kg dry.
    feed_temp : float
        Feed temperature, °C.
    width : float
        Belt width, m.
    speed : float
        Belt speed, m/min.
    particle_density : float
        Dry solids per particle volume at the feed water loading, kg/m³.
    voidage : float
        Void share of the bed.
    heat_capacity : float
        Heat capacity of the dry solids, J/(kg K).
    shrinkage : float
        Share of the particle volume lost on drying from the feed water loading to zero.
    belt_loss : float
        Pressure loss of the belt in velocity heads of the air crossing it.
    distribution : str
        ``"lognormal"``, ``"rrsb"`` or ``"table"``.
    median : float
        Lognormal median or RRSB characteristic size, µm.
    spread : float
        Lognormal geometric standard deviation.
    uniformity : float
        RRSB exponent.
    classes : int
        Number of size classes of an analytic distribution.
    sizes : list of list of float
        Table rows of diameter (µm) and mass share.
    critical_moisture : float
        Water loading where the drying rate starts to fall, kg/kg dry.
    exponent : float
        Exponent of the normalized drying curve below the critical water loading.
    diffusivity : float
        Diffusivity of water in the particle, m²/s. Zero leaves it unlimited.
    equilibrium_moisture : float
        Water loading where drying stops, kg/kg dry.
    target_moisture : float
        Product specification as water loading, kg/kg dry.
    ambient_temp : float
        Fresh air temperature, °C.
    ambient_humidity : float
        Fresh air humidity, kg vapour per kg dry air.
    zones : list of Zone
        Zones in belt order.
    economics : Economics
        Prices and recovery assumptions.
    layers : int
        Layers over the bed height.
    stations : int
        Reporting intervals along the belt.
    """

    # Feed and belt
    feed: float = 3000  # kg wet solids/h
    moisture: float = 1.0  # kg water/kg dry solids
    feed_temp: float = 20
    width: float = 2  # m
    speed: float = 0.15  # m/min

    # Solids
    particle_density: float = 1200  # dry solids per particle volume at feed moisture, kg/m³
    voidage: float = 0.4
    heat_capacity: float = 1500  # dry solids, J/(kg K)
    shrinkage: float = (
        0  # share of the particle volume lost on drying from feed moisture to zero
    )
    belt_loss: float = 200  # pressure loss of the belt in velocity heads of the air crossing it

    # Particle size distribution by mass
    distribution: str = "lognormal"
    median: float = 4000  # lognormal median or RRSB characteristic size (63.2 % passing), µm
    spread: float = 1.6  # lognormal geometric standard deviation
    uniformity: float = 2.5  # RRSB exponent
    classes: int = 6
    sizes: list[list[float]] = field(
        default_factory=default_sizes
    )  # table of [diameter µm, mass share]

    # Drying kinetics
    critical_moisture: float = 0.5  # kg/kg dry, where the rate starts to fall
    exponent: float = 1  # of the normalized drying curve below critical moisture
    diffusivity: float = 0  # of moisture in the particle, m²/s. Zero leaves it unlimited.
    equilibrium_moisture: float = 0.01  # kg/kg dry, where drying stops
    target_moisture: float = 0.1  # product specification, kg/kg dry

    # Fresh air
    ambient_temp: float = 20
    ambient_humidity: float = 0.008

    zones: list[Zone] = field(default_factory=default_zones)
    economics: Economics = field(default_factory=Economics)

    # Numerics
    layers: int = 10
    stations: int = 90

    @property
    def length(self) -> float:
        """Total length of all zones, m.

        Returns
        -------
        float
            Length, m.
        """
        return sum(z.length for z in self.zones)

    @property
    def bulk_density(self) -> float:
        """Dry solids per bed volume, kg/m³.

        Returns
        -------
        float
            Density at the feed water loading, kg/m³.
        """
        return self.particle_density * (1 - self.voidage)

    @property
    def dry_feed(self) -> float:
        """Dry feed in kg dry solids/s.

        Returns
        -------
        float
            Dry solids fed to the belt, kg/s.
        """
        return self.feed / (1 + self.moisture) / 3600

    @property
    def bed_height(self) -> float:
        """Height of the bed at the feed end, m.

        Returns
        -------
        float
            Bed height, m.
        """
        return self.dry_feed / (self.bulk_density * self.width * self.speed / 60)

    def json(self) -> dict[str, Any]:
        """Convert the case to plain containers.

        Returns
        -------
        dict
            Fields by name, with zones and economics as dicts.
        """
        return asdict(self)

    @classmethod
    def read(cls, data: Any) -> Self:
        """Build and validate a case from decoded JSON.

        Parameters
        ----------
        data : object
            Decoded JSON, expected to be an object of case fields. Missing fields
            take their defaults and retired fields are dropped.

        Returns
        -------
        Case
            The validated case.

        Raises
        ------
        ValueError
            If the data do not describe a valid case.
        TypeError
            If the supply of a zone is not a mapping.
        """
        if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
            raise ValueError("Expected a case object")
        data = dict(data)  # zones are replaced below, the caller keeps its own
        if set(data) - {f.name for f in fields(cls)}:
            raise ValueError("Unknown case field. Air conditions belong on zones.")
        if "zones" in data:
            if not isinstance(data["zones"], list):
                raise ValueError("Expected a list of zones")
            try:
                data["zones"] = [Zone(**z) for z in data["zones"]]
            except TypeError as exc:
                raise ValueError("Missing or unexpected zone field") from exc
        if "economics" in data:
            names = {f.name for f in fields(Economics)}
            if not isinstance(data["economics"], dict) or set(data["economics"]) - names:
                raise ValueError("Unknown economics input")
            data["economics"] = Economics(**data["economics"])
        case = cls(**data)
        case.validate()
        return case

    def validate(self) -> None:
        """Check types, limits, air wiring, size table and bed height.

        Raises
        ------
        ValueError
            If an input is out of range or inconsistent.
        TypeError
            If the supply of a zone is not a mapping.
        """
        if self.distribution not in DISTRIBUTIONS:
            raise ValueError("distribution must be lognormal, rrsb or table")
        check(self, "", LIMITS)
        check(self.economics, "economics ", ECONOMICS_LIMITS)
        if type(self.classes) is not int or type(self.layers) is not int:
            raise ValueError("classes and layers must be integers")
        if type(self.stations) is not int:
            raise ValueError("stations must be an integer")
        if not isinstance(self.zones, list) or not 1 <= len(self.zones) <= 12:
            raise ValueError("Use 1–12 zones")
        names = set()
        for zone in self.zones:
            if not isinstance(zone.name, str) or not 0 < len(zone.name.strip()) <= 40:
                raise ValueError("Use zone names of 1–40 characters")
            if zone.name in names:
                raise ValueError("Zone names must be distinct")
            names.add(zone.name)
            check(zone, zone.name + " ", ZONE_LIMITS)
            if zone.direction not in DIRECTIONS:
                raise ValueError(f"{zone.name} direction must be up or down")
            if type(zone.turn) is not bool:
                raise ValueError(f"{zone.name} turn must be true or false")
        for zone in self.zones:
            if not isinstance(zone.supply, dict):
                raise TypeError(f"{zone.name} supply must map zone names to shares")
            for source, share in zone.supply.items():
                if source == zone.name or source not in {z.name for z in self.zones}:
                    raise ValueError(
                        f"{zone.name} supply must name other zones. "
                        "Use recirculation for its own exhaust"
                    )
                number(f"{zone.name} supply from {source}", share, 0, 1)
            if zone.recirculation + sum(zone.supply.values()) > 1 + 1e-9:
                raise ValueError(f"{zone.name} takes more than all of its air from exhausts")
        if self.stations < len(self.zones):
            raise ValueError("Use at least one station per zone")
        if self.distribution == "table":
            rows = self.sizes
            if not isinstance(rows, list) or not 1 <= len(rows) <= 40:
                raise ValueError("Use 1–40 rows in the size table")
            for row in rows:
                if not isinstance(row, list) or len(row) != 2:
                    raise ValueError("Each size row must be [diameter, mass share]")
                number("Table diameter", row[0], *LIMITS["median"])
                number("Table mass share", row[1], 0, 1e9)
            if sum(row[1] for row in rows) <= 0:
                raise ValueError("The size table needs a positive mass share")
            if len({row[0] for row in rows}) != len(rows):
                raise ValueError("Diameters in the size table must be distinct")
        if not 0.005 <= self.bed_height <= 1:
            raise ValueError(
                f"Bed height is {self.bed_height * 1000:.0f} mm. Change feed, width or "
                "belt speed to bring it between 5 and 1000 mm"
            )


def number(name: str, value: Any, lo: float, hi: float) -> None:
    """Check that a value is a finite int or float within bounds.

    Parameters
    ----------
    name : str
        Name used in the error message.
    value : object
        Value to check, of any type.
    lo : float
        Smallest allowed value.
    hi : float
        Largest allowed value.

    Raises
    ------
    ValueError
        If the value is not a finite number between `lo` and `hi`.
    """
    if type(value) not in (int, float) or not isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")


def check(owner: object, prefix: str, limits: Mapping[str, tuple[float, float]]) -> None:
    """Check the attributes of an object against their limits.

    Parameters
    ----------
    owner : object
        Object that holds the attributes.
    prefix : str
        Text put before the attribute name in an error message.
    limits : mapping of str to tuple of float
        Lower and upper bound by attribute name.
    """
    for key, (lo, hi) in limits.items():
        number(prefix + key, getattr(owner, key), lo, hi)


LIMITS = {
    "feed": (0.1, 1e6),
    "moisture": (0.001, 20),
    "feed_temp": (1, 95),
    "width": (0.05, 20),
    "speed": (0.001, 50),
    "particle_density": (50, 10000),
    "voidage": (0.2, 0.9),
    "heat_capacity": (100, 10000),
    "shrinkage": (0, 0.8),
    "belt_loss": (0, 1e5),
    "median": (50, 100000),
    "spread": (1.01, 5),
    "uniformity": (0.5, 20),
    "classes": (1, 40),
    "critical_moisture": (0.001, 20),
    "exponent": (0.5, 5),
    "diffusivity": (0, 1e-4),
    "equilibrium_moisture": (0, 1),
    "target_moisture": (0, 20),
    "ambient_temp": (-30, 60),
    "ambient_humidity": (0, 0.1),
    "layers": (1, 60),
    "stations": (2, 2000),
}

ZONE_LIMITS = {
    "length": (0.05, 200),
    "air_temp": (15, 400),
    "velocity": (0.01, 10),
    "recirculation": (0, 0.98),
}

ECONOMICS_LIMITS = {
    "energy_price": (0, 10),
    "electricity_price": (0, 10),
    "heater_efficiency": (0.1, 1),
    "fan_pressure": (0, 100000),
    "fan_efficiency": (0.1, 1),
    "other_cost": (0, 100000),
    "condenser_temperature": (0, 100),
    "recovery_efficiency": (0, 1),
}
