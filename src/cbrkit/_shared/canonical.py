"""Canonical JSON for digests and signatures, serialized by pydantic-core."""

from pydantic_core import to_json, to_jsonable_python

__all__ = ["canonical_json"]


def canonical_json(value: object, /, *, indent: int | None = None) -> bytes:
    """The JSON of a value with sorted keys, compact unless indented, so equal values give equal bytes.

    Examples:
        >>> canonical_json({"b": [2, {"d": 1, "c": None}], "a": "ä"}).decode()
        '{"a":"ä","b":[2,{"c":null,"d":1}]}'
    """
    return to_json(_sorted(to_jsonable_python(value)), indent=indent)


def _sorted(value: object, /) -> object:
    match value:
        case dict():
            return {key: _sorted(value[key]) for key in sorted(value)}
        case list():
            return [_sorted(item) for item in value]
        case _:
            return value
