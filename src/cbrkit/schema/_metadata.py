"""JSON metadata of functions, for the records of what ran."""

from collections.abc import Mapping
from contextlib import suppress
from dataclasses import fields, is_dataclass
from importlib import import_module

from pydantic_core import PydanticSerializationError

from .._shared.family import Family, adapter, scope
from .._shared.host import get_name
from .._shared.models import is_serializable
from ..typing import JsonEntry

__all__ = ["get_metadata"]


def _families() -> frozenset[Family]:
    """The families of the measures, adaptations, and retrievers that fields declared by name resolve to, imported on first use since they depend on this package."""
    return frozenset(
        getattr(import_module(f"cbrkit.{package}"), name)
        for package, name in (
            ("sim", "MEASURES"),
            ("adapt", "ADAPTATIONS"),
            ("retrieve", "RETRIEVERS"),
        )
    )


def get_metadata(obj: object) -> JsonEntry:
    """The name and configuration of a function as JSON, such as the metadata of the steps of a result.

    A `serializable` function, such as a similarity measure or a phase, gives its serialized form
    with the members of the families of `cbrkit.sim`, `cbrkit.adapt`, and `cbrkit.retrieve` that its fields name,
    besides those that `using` adds,
    other dataclasses their name and fields, and other functions their name.

    Args:
        obj: The function.

    Examples:
        >>> from cbrkit.sim.numbers import Linear
        >>> get_metadata(Linear(max_distance=10))
        {'kind': 'linear', 'max_distance': 10.0, 'min_distance': 0.0}
        >>> get_metadata(len)
        {'name': 'len'}
    """
    if is_serializable(type(obj)):
        # values that do not serialize by the type of the class, such as custom functions, fall back to the fields
        with suppress(PydanticSerializationError, ValueError):
            return adapter(
                type(obj), frozenset(scope().values()) | _families()
            ).dump_python(obj, mode="json", warnings="error")

    if is_dataclass(obj) and not isinstance(obj, type):
        return {
            "name": get_name(obj),
            "metadata": {
                field.name: get_metadata(getattr(obj, field.name))
                for field in fields(obj)
                if field.repr
            },
        }

    if callable(obj):
        return {"name": get_name(obj)}

    if isinstance(obj, Mapping):
        return {str(key): get_metadata(value) for key, value in obj.items()}

    if isinstance(obj, list | tuple):
        return [get_metadata(value) for value in obj]

    if isinstance(obj, str | int | float | bool):
        return obj

    return None
