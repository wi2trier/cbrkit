"""Plain data from the cases that writers get: pydantic models, `frozendict`, and numpy values."""

from collections.abc import Mapping
from math import isfinite
from typing import Any

import numpy as np
from pydantic import JsonValue
from pydantic_core import from_json, to_json, to_jsonable_python

from ..errors import Refused

__all__ = ["dump_json", "load_json", "mapping", "plain"]


def _numpy(value: Any) -> Any:
    if isinstance(value, np.generic | np.ndarray):
        return value.tolist()

    raise TypeError(f"Cannot write a {type(value).__name__}")


def plain(value: Any) -> JsonValue:
    """A value as the plain data of JSON, which pydantic knows how to write and numpy values are converted to.

    Examples:
        >>> plain(np.int64(1)), plain(np.arange(2))
        (1, [0, 1])
    """
    return to_jsonable_python(value, fallback=_numpy)


def dump_json(value: Any, *, indent: bool = False) -> bytes:
    """A value as JSON, with the types that `plain` converts.

    Examples:
        >>> dump_json({"a": np.float32(1.5)})
        b'{"a":1.5}'
    """
    return to_json(
        value, indent=2 if indent else None, inf_nan_mode="null", fallback=plain
    )


def load_json(data: str | bytes) -> JsonValue:
    """The value of a JSON text, refusing the non-standard `NaN` and `Infinity` and numbers that overflow to infinity.

    The parser rejects the former, so a walk over the result is needed for the latter.

    Examples:
        >>> load_json(b'{"a": [1, 1.5]}')
        {'a': [1, 1.5]}
        >>> load_json(b"[1e999]")
        Traceback (most recent call last):
        ValueError: A number overflows
    """
    value: JsonValue = from_json(data, allow_inf_nan=False)
    pending = [value]

    while pending:
        item = pending.pop()

        if isinstance(item, float):
            if not isfinite(item):
                raise ValueError("A number overflows")
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)

    return value


def mapping(case: Any) -> Mapping[str, Any]:
    """A case as a record of a tabular file, a model converted, any other than a mapping refused.

    Raises:
        cbrkit.errors.Refused: If the case is no mapping.
    """
    if not isinstance(case, Mapping):
        case = plain(case)

    if not isinstance(case, Mapping):
        raise Refused(f"A record is a mapping, not {type(case).__name__}")

    return case
