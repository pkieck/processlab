"""Shorthand for single-inlet test cases."""

from processlab.spraydryer.case import Case, Wall


def flat(fields):
    """The default case with fields set on the case, its gas inlet or its atomizer.

    walls names one wall per profile segment.
    """
    case = Case()
    fields = dict(fields)
    walls = fields.pop("walls", None)
    if walls is not None:
        case.patches = [p for p in case.patches if not isinstance(p, Wall)]
        case.patches += [Wall(name, i) for i, name in enumerate(walls)]
    for key, value in fields.items():
        owner = next((o for o in (case, case.inlets[0], case.atomizer) if key in vars(o)), None)
        if owner is None:
            raise ValueError(f"Unknown field {key}")
        setattr(owner, key, value)
    case.validate()
    return case
