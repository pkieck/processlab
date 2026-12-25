"""Public case format. z increases downwards. Radial patch limits are fractions of R."""

from dataclasses import asdict, dataclass, field, fields
from itertools import pairwise
from math import ceil, isfinite
from typing import Any, Self, cast


@dataclass
class GasInlet:
    """Annular air inlet in the top plane.

    Attributes
    ----------
    name : str
        Patch name, distinct within a case.
    inner : float
        Inner radius as a fraction of the chamber radius.
    outer : float
        Outer radius as a fraction of the chamber radius.
    air : float
        Dry air mass flow, kg/s.
    air_temp : float
        Air temperature, °C.
    humidity : float
        Vapour per dry air, kg/kg.
    swirl : float
        Tangential velocity at the outer rim of this inlet, m/s.
    swirl_angle : float | None
        Swirl angle in degrees. Overrides the rim speed when supplied.
    intensity : float
        Turbulence intensity, percent of the local inlet speed.
    length_scale : float
        Turbulence length scale, m.
    """

    kind = "gas_inlet"
    name: str = "Hot air"
    inner: float = 0
    outer: float = 1
    air: float = 0.45  # kg dry air/s
    air_temp: float = 165
    humidity: float = 0.008  # kg vapour/kg dry air
    swirl: float = 1.2  # m/s at this inlet's outer rim
    swirl_angle: float | None = None  # degrees, overrides rim speed when supplied
    intensity: float = 5  # turbulence intensity, percent of local inlet speed
    length_scale: float = 0.03  # turbulence length scale, metres


@dataclass
class Atomizer:
    """Spray nozzle with the properties of its feed.

    Attributes
    ----------
    name : str
        Patch name, distinct within a case.
    feed : float
        Wet feed mass flow, kg/s.
    solids : float
        Solids mass fraction of the feed.
    feed_temp : float
        Feed temperature, °C.
    critical_moisture : float
        Water loading where drying starts to slow, kg/kg dry solids.
    monolayer_moisture : float
        GAB monolayer water loading, kg/kg dry solids.
    gab_c : float
        GAB constant C.
    gab_k : float
        GAB constant K.
    diameter : float
        Initial drop diameter, micrometres.
    spray : float
        Outer spray radius at injection, as a fraction of the chamber radius.
    speed : float
        Axial launch speed, m/s.
    angle : float
        Outer spray half-angle, degrees.
    depth : float
        Axial insertion below the top, m.
    inner_diameter : float
        Diameter of the unsprayed core at the nozzle plane, m.
    inner_angle : float | None
        Inner half-angle in degrees. Automatic if omitted.
    """

    kind = "atomizer"
    name: str = "Nozzle"
    feed: float = 0.01  # kg wet feed/s
    solids: float = 0.32
    feed_temp: float = 25
    critical_moisture: float = 1  # kg water/kg dry solids where drying starts to slow
    # GAB sorption isotherm of the solids: bound water against gas relative humidity.
    monolayer_moisture: float = 0.06  # kg water/kg dry solids
    gab_c: float = 10
    gab_k: float = 0.9
    diameter: float = 125  # micrometres
    spray: float = 0.38  # fraction of chamber radius at injection
    speed: float = 4
    angle: float = 0  # outer spray half-angle, degrees
    depth: float = 0  # axial insertion below the top, metres
    inner_diameter: float = 0  # unsprayed core at the nozzle plane, metres
    inner_angle: float | None = None  # inner half-angle in degrees, automatic if omitted

    @property
    def shell(self) -> float:
        """Water loading at which the outer diameter locks. Never above that of the feed.

        Returns
        -------
        float
            Water loading, kg/kg dry solids.
        """
        return min(self.critical_moisture, (1 - self.solids) / self.solids)

    @property
    def sorption(self) -> tuple[float, float, float]:
        """GAB isotherm of the solids.

        Returns
        -------
        tuple of float
            Monolayer water loading (kg/kg dry solids) and the constants C and K.
        """
        return self.monolayer_moisture, self.gab_c, self.gab_k


@dataclass
class Wall:
    """Wall patch on one segment of the profile.

    Attributes
    ----------
    name : str
        Patch name, distinct within a case.
    segment : int
        Index of the profile segment. Joins profile[segment] to profile[segment + 1].
    heat_transfer : float
        Overall heat transfer coefficient U, W/(m² K). Zero insulates the wall.
    ambient : float
        Ambient temperature outside the wall, °C.
    """

    kind = "wall"
    name: str
    segment: int  # joins profile[segment] to profile[segment + 1]
    heat_transfer: float = 0  # overall U, W/(m² K). Zero insulates the wall.
    ambient: float = 20  # °C


@dataclass
class Axis:
    """Symmetry axis of the chamber.

    Attributes
    ----------
    name : str
        Patch name, distinct within a case.
    """

    kind = "axis"
    name: str = "Axis"


@dataclass
class Outlet:
    """Pressure outlet at the bottom.

    Attributes
    ----------
    name : str
        Patch name, distinct within a case.
    """

    kind = "outlet"
    name: str = "Exhaust"


@dataclass
class Economics:
    """Prices and recovery assumptions. They do not act on the flow. Illustrative defaults.

    Attributes
    ----------
    energy_price : float
        Price of heater fuel or steam, €/kWh.
    electricity_price : float
        Price of electricity, €/kWh.
    heater_efficiency : float
        Heat into the air per unit of purchased energy.
    fan_pressure : float
        Fan pressure rise of the whole plant including filters and ducts, Pa.
    fan_efficiency : float
        Fan efficiency.
    other_cost : float
        Labour, maintenance and capital, €/h.
    ambient_temperature : float
        Reference state and temperature of the air and feed supply, °C.
    condenser_temperature : float
        Temperature of the exhaust leaving the heat recovery, °C.
    recovery_efficiency : float
        Share of the ideal recovery down to that temperature.
    """

    energy_price: float = 0.08  # €/kWh of heater fuel or steam
    electricity_price: float = 0.2  # €/kWh
    heater_efficiency: float = 0.9  # heat into the air per unit of purchased energy
    fan_pressure: float = 3000  # Pa, whole plant including filters and ducts
    fan_efficiency: float = 0.65
    other_cost: float = 0  # €/h of labour, maintenance and capital
    ambient_temperature: float = 20  # °C, reference state and air and feed supply
    condenser_temperature: float = 20  # °C, exhaust leaving the heat recovery
    recovery_efficiency: float = 0.7  # share of the ideal recovery down to that temperature


Patch = GasInlet | Atomizer | Wall | Axis | Outlet
PATCH_TYPES: dict[str, type[Patch]] = {
    p.kind: p for p in (GasInlet, Atomizer, Wall, Axis, Outlet)
}


def default_patches() -> list[Patch]:
    """Build the patches of the default case.

    Returns
    -------
    list of Patch
        One inlet, the nozzle, axis, outlet and three walls.
    """
    return [
        GasInlet(),
        Atomizer(),
        Axis(),
        Outlet(),
        Wall("Barrel", 0),
        Wall("Cone", 1),
        Wall("Neck", 2),
    ]


def read_patch(data: Any) -> Patch:
    """Build a patch from its JSON object.

    Parameters
    ----------
    data : Any
        Parsed JSON with a ``kind``, a ``name`` and the fields of that patch class.

    Returns
    -------
    Patch
        The patch object.

    Raises
    ------
    ValueError
        If the object is not a valid patch.
    """
    match data:
        case {"kind": str(kind), "name": name, **values} if kind in PATCH_TYPES:
            try:
                return PATCH_TYPES[kind](name=name, **cast(dict[str, Any], values))
            except TypeError as exc:
                raise ValueError(f"Missing or unexpected field for {kind} patch") from exc
        case _:
            raise ValueError("Each patch needs a name and a valid kind")


def check(name: str, value: Any, lo: float, hi: float) -> None:
    """Require a finite number within limits.

    Parameters
    ----------
    name : str
        Name used in the error message.
    value : Any
        Value to check. Only int and float pass.
    lo : float
        Lower limit, inclusive.
    hi : float
        Upper limit, inclusive.

    Raises
    ------
    ValueError
        If the value is not a finite number between lo and hi.
    """
    if type(value) not in (int, float) or not lo <= value <= hi or not isfinite(value):
        raise ValueError(f"{name} must be between {lo} and {hi}")


@dataclass
class Case:
    """Full description of one simulation case.

    Attributes
    ----------
    profile : list of list of float
        Wall vertices as [radius, z] in m, with z increasing downwards from 0.
    patches : list of Patch
        Boundary patches.
    nr : int
        Number of radial cells.
    nz : int
        Number of axial cells.
    dt : float
        Time step, s.
    duration : float
        Simulated time, s.
    fit_nozzle : bool
        Add radial mesh lines at the spray rims.
    turbulence : str
        "laminar" or "k-epsilon".
    drop_diffusion : bool
        Turbulent dispersion of drops. Only active for k-epsilon.
    particle_schmidt : float
        Schmidt number of the drop dispersion. The default matches gas heat and vapour mixing.
    trajectory_step : int
        Completed solver steps before launching the diagnostic drops.
    economics : Economics
        Prices and recovery assumptions.
    """

    profile: list[list[float]] = field(
        default_factory=lambda: [[0.5, 0], [0.5, 1.2], [0.2, 1.85], [0.2, 2]]
    )
    patches: list[Patch] = field(default_factory=default_patches)
    nr: int = 16
    nz: int = 48
    dt: float = 0.01
    duration: float = 6
    fit_nozzle: bool = True  # Add radial mesh lines at the spray rims

    turbulence: str = "laminar"
    drop_diffusion: bool = True  # only active for k-epsilon
    particle_schmidt: float = 0.85  # matches gas heat and vapour mixing
    trajectory_step: int = 0  # completed solver steps before launching diagnostic drops
    economics: Economics = field(default_factory=Economics)

    @property
    def steps(self) -> int:
        """Number of time steps in the duration.

        Returns
        -------
        int
            Step count.
        """
        return ceil(self.duration / self.dt - 1e-12)

    @property
    def inlets(self) -> list[GasInlet]:
        """Gas inlets, ordered from the axis outwards.

        Returns
        -------
        list of GasInlet
            Inlet patches.
        """
        return sorted(
            (p for p in self.patches if isinstance(p, GasInlet)), key=lambda p: p.inner
        )

    @property
    def atomizer(self) -> Atomizer:
        """The nozzle patch.

        Returns
        -------
        Atomizer
            The first atomizer in the patches.
        """
        return next(p for p in self.patches if isinstance(p, Atomizer))

    @property
    def walls(self) -> list[Wall]:
        """Wall patches, ordered by profile segment.

        Returns
        -------
        list of Wall
            Wall patches.
        """
        return sorted((p for p in self.patches if isinstance(p, Wall)), key=lambda p: p.segment)

    def radius_at(self, depth: float) -> float:
        """Interpolate the chamber radius at a depth.

        Parameters
        ----------
        depth : float
            Distance below the top, m.

        Returns
        -------
        float
            Wall radius, m.

        Raises
        ------
        ValueError
            If the depth is not above the outlet.
        """
        for (r0, z0), (r1, z1) in pairwise(self.profile):
            if z0 <= depth < z1:
                return r0 + (r1 - r0) * (depth - z0) / (z1 - z0)
        raise ValueError("The nozzle must be above the outlet")

    @property
    def spray_inner(self) -> float:
        """Inner spray radius as a fraction of the local chamber radius.

        Returns
        -------
        float
            Radius fraction.
        """
        nozzle = self.atomizer
        return nozzle.inner_diameter / (2 * self.radius_at(nozzle.depth))

    @property
    def radial_edges(self) -> list[float]:
        """Radius fractions that the mesh must have as ring edges.

        Returns
        -------
        list of float
            Sorted fractions: inlet rims and, when fitted, the spray rims.
        """
        edges = {0, *(p.outer for p in self.inlets)}
        if not self.fit_nozzle:
            return sorted(edges)
        for rim in (self.atomizer.spray, self.spray_inner):
            if all(abs(rim - edge) > 1e-8 for edge in edges):
                edges.add(rim)
        return sorted(edges)

    def json(self) -> dict[str, Any]:
        """Convert the case to its JSON form.

        Returns
        -------
        dict
            Dataclass fields, with the kind added to each patch.
        """
        data = asdict(self)
        for raw, patch in zip(data["patches"], self.patches, strict=True):
            raw["kind"] = patch.kind
        return data

    @classmethod
    def read(cls, data: Any) -> Self:
        """Build and validate a case from parsed JSON.

        Parameters
        ----------
        data : Any
            Parsed JSON object. Omitted fields take their defaults.

        Returns
        -------
        Case
            The validated case.

        Raises
        ------
        ValueError
            If the input is not a valid case.
        """
        if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
            raise ValueError("Expected a case object")
        data = data.copy()
        if "patches" in data:
            if not isinstance(data["patches"], list):
                raise ValueError("Expected a list of patches")
            data["patches"] = [read_patch(p) for p in data["patches"]]
        if "economics" in data:
            names = {f.name for f in fields(Economics)}
            if not isinstance(data["economics"], dict) or set(data["economics"]) - names:
                raise ValueError("Unknown economics input")
            data["economics"] = Economics(**data["economics"])
        if set(data) - {f.name for f in fields(cls)}:
            raise ValueError("Unknown case field. Specify boundary conditions on patches.")
        case = cls(**data)
        case.validate()
        return case

    def validate(self) -> None:
        """Check all inputs of the case.

        Raises
        ------
        ValueError
            At the first invalid input.
        """
        if not isinstance(self.profile, list) or not 2 <= len(self.profile) <= 48:
            raise ValueError("Use 2–48 wall vertices")
        last: float = -1
        for point in self.profile:
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("Each vertex must be [radius, z]")
            r, z = point
            check("Radius (m)", r, 0.001, 5)
            check("Depth (m)", z, 0, 20)
            if (last == -1 and z != 0) or z - last < 0.0001 - 1e-12:
                raise ValueError("Start at z = 0 and increase depth by at least 0.1 mm")
            last = z
        for key in ("nr", "nz", "dt", "duration", "particle_schmidt"):
            check(key, getattr(self, key), *LIMITS[key])
        if type(self.nr) is not int or type(self.nz) is not int:
            raise ValueError("nr and nz must be integers")
        if type(self.fit_nozzle) is not bool:
            raise ValueError("fit_nozzle must be true or false")
        if self.turbulence not in ("laminar", "k-epsilon"):
            raise ValueError("Choose laminar or k-epsilon turbulence")
        if type(self.drop_diffusion) is not bool:
            raise ValueError("drop_diffusion must be true or false")
        if self.duration / self.dt > 100_000:
            raise ValueError("Use at most 100,000 time steps")
        if type(self.trajectory_step) is not int or not 0 <= self.trajectory_step < self.steps:
            raise ValueError(
                f"Trajectory launch step must be an integer from 0 to {self.steps - 1}"
            )
        self._validate_patches()
        self._validate_economics()

    def _validate_economics(self) -> None:
        """Check the prices and recovery assumptions.

        Raises
        ------
        ValueError
            If a value is out of range.
        """
        for key, value in vars(self.economics).items():
            check(f"economics {key}", value, *LIMITS[key])
        if self.economics.condenser_temperature < self.economics.ambient_temperature:
            raise ValueError("The condenser outlet cannot be colder than ambient")

    def _validate_patches(self) -> None:
        """Check the boundary patches and their geometry.

        Raises
        ------
        ValueError
            If a patch is invalid or the patches do not fit the profile.
        """
        if not isinstance(self.patches, list) or not all(
            isinstance(p, Patch) for p in self.patches
        ):
            raise ValueError("Expected a list of boundary patches")
        names = set()
        for p in self.patches:
            if not isinstance(p.name, str) or not p.name.strip() or len(p.name) > 40:
                raise ValueError("Use patch names of 1–40 characters")
            if p.name.strip() in names:
                raise ValueError("Patch names must be distinct")
            names.add(p.name.strip())
            for key, value in vars(p).items():
                if value is None and key in ("swirl_angle", "inner_angle"):
                    continue
                if key in LIMITS:
                    check(f"{p.name} {key}", value, *LIMITS[key])
        for kind in (Axis, Atomizer, Outlet):
            if sum(isinstance(p, kind) for p in self.patches) != 1:
                raise ValueError(f"Expected one {kind.kind} patch")
        segments = [p.segment for p in self.patches if isinstance(p, Wall)]
        if any(type(s) is not int for s in segments) or sorted(segments) != list(
            range(len(self.profile) - 1)
        ):
            raise ValueError("Assign one wall patch to each profile segment")
        edge: float = 0
        for inlet in self.inlets:
            if inlet.inner != edge or inlet.outer - inlet.inner < 1e-6:
                raise ValueError(
                    "Gas inlets must tile the top from 0 to 1 without gaps or overlaps"
                )
            edge = inlet.outer
        if edge != 1:
            raise ValueError("Gas inlets must cover the full top radius")
        nozzle = self.atomizer
        outer = 2 * self.radius_at(nozzle.depth) * nozzle.spray
        if nozzle.inner_diameter >= outer or self.spray_inner >= nozzle.spray:
            raise ValueError(
                f"Inner cone diameter must be smaller than the outer diameter ({outer:g} m)"
            )
        if nozzle.inner_angle is not None:
            if nozzle.inner_angle and not nozzle.inner_diameter:
                raise ValueError("A positive inner half-angle needs a positive inner diameter")
            if nozzle.inner_angle > nozzle.angle:
                raise ValueError("Inner half-angle cannot exceed the outer half-angle")
        if len(self.radial_edges) - 1 > LIMITS["nr"][1]:
            raise ValueError("Too many inlet edges for the maximum number of rings")


LIMITS = {
    "intensity": (0.01, 100),
    "length_scale": (0.000001, 10),
    "particle_schmidt": (0.05, 100),
    "swirl_angle": (-85, 85),
    "angle": (0, 85),
    "inner_angle": (0, 85),
    "depth": (0, 20),
    "heat_transfer": (0, 2000),
    "ambient": (-50, 500),
    "inner": (0, 1),
    "outer": (0, 1),
    "air": (0.001, 10),
    "air_temp": (15, 300),
    "humidity": (0, 0.2),
    "swirl": (-10, 10),
    "feed": (0, 0.5),
    "solids": (0.01, 1),
    "feed_temp": (5, 95),
    "critical_moisture": (0, 20),
    "monolayer_moisture": (0, 1),
    "gab_c": (0.01, 1000),
    "gab_k": (0.1, 0.999),
    "diameter": (10, 500),
    "inner_diameter": (0, 10),
    "spray": (0.000001, 1),
    "speed": (0.1, 30),
    "nr": (2, 192),
    "nz": (2, 512),
    "dt": (0.00001, 0.1),
    "duration": (0.01, 60),
    "energy_price": (0, 10),
    "electricity_price": (0, 10),
    "heater_efficiency": (0.1, 1),
    "fan_pressure": (0, 100000),
    "fan_efficiency": (0.1, 1),
    "other_cost": (0, 100000),
    "ambient_temperature": (-40, 60),
    "condenser_temperature": (0, 100),
    "recovery_efficiency": (0, 1),
}
