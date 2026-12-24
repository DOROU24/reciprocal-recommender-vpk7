import json
import os
from pathlib import Path


def load_features() -> tuple[str, ...]:
    default = Path(__file__).resolve().parents[1] / "config" / "features.json"
    names = json.loads(Path(os.getenv("FEATURE_SCHEMA", default)).read_text(encoding="utf-8-sig"))
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name.strip() for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Feature schema requires a nonempty list of unique names")
    return tuple(names)


def valid_vector(values: object, names: tuple[str, ...]) -> bool:
    return (
        isinstance(values, dict)
        and values.keys() == set(names)
        and all(type(v) in (int, float) and 0 <= v <= 1 for v in values.values())
    )
