"""Configurable classes that pydantic validates and serializes, described by their docstrings.

Configurable classes are keyword-only dataclasses made `serializable`, or pydantic models deriving from `Model`.
A field that only Python code sets is `PythonOnly`, and one that a dataclass derives from its other fields is `Derived`,
while a model keeps such state in a `pydantic.PrivateAttr`, which validating another instance leaves out rather than refuses.
"""

from collections.abc import Callable, Mapping
from dataclasses import MISSING, dataclass, fields, is_dataclass
from functools import lru_cache
from typing import (
    Annotated,
    Any,
    TypeAliasType,
    TypeVar,
    get_args,
    get_origin,
    get_type_hints,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    with_config,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, PydanticOmit, SchemaSerializer, core_schema

from .docstrings import describe

__all__ = [
    "Derived",
    "Model",
    "PythonOnly",
    "Runtime",
    "any_annotation",
    "derive",
    "is_serializable",
    "json_serializer",
    "refuse_python_only",
    "serializable",
]

_T = TypeVar("_T")


def _refuse(value: object) -> Any:
    raise ValueError("Only Python code sets this field, it keeps its default otherwise")


@dataclass(slots=True, frozen=True)
class _Internal:
    """Leaves a field out of JSON Schemas and refuses every value that pydantic validates for it, without schemas for its type."""

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        return core_schema.no_info_plain_validator_function(_refuse)

    def __get_pydantic_json_schema__(
        self, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        raise PydanticOmit


@dataclass(slots=True, frozen=True)
class _PythonOnly(_Internal):
    """Marks the fields of `PythonOnly`, which serializing a member of a family checks."""


# classic aliases, since pydantic ignores field metadata such as `exclude` in `type` aliases
Derived = Annotated[_T, Field(exclude=True), _Internal()]
"""A field that a dataclass derives from its other fields, left out of serialized forms and schemas and refused in validated input.

Python code sets it through the constructor.
A model uses a `pydantic.PrivateAttr` instead, since validating an instance of a model,
as pydantic does to convert it to another parametrization or to check a response, would refuse the field.
"""

PythonOnly = Annotated[_T, Field(exclude=True), _PythonOnly()]
"""A field that only Python code sets, such as a function, left out of serialized forms and refused in validated input.

Serializing a member of a family whose field differs from its default raises,
so a serialized form never silently drops a custom function.
"""

_SERIALIZABLE = ConfigDict(
    extra="forbid", json_schema_extra=describe, arbitrary_types_allowed=True
)
"""The configuration shared by models and `serializable` dataclasses."""


class Model(BaseModel):
    """Base of the models: immutable, strict about unknown fields, described by their docstrings, and built on first use."""

    model_config = _SERIALIZABLE | ConfigDict(frozen=True, defer_build=True)


@lru_cache(maxsize=512)
def python_only(cls: type[Any]) -> Mapping[str, Any]:
    """Defaults of the `PythonOnly` fields of a dataclass by field name."""
    hints = get_type_hints(cls, include_extras=True)
    defaults: dict[str, Any] = {}

    for f in fields(cls):
        hint = hints[f.name]
        metadata = get_args(hint)[1:] if get_origin(hint) is Annotated else ()

        if any(isinstance(meta, _PythonOnly) for meta in metadata):
            defaults[f.name] = (
                f.default_factory() if f.default_factory is not MISSING else f.default
            )

    return defaults


def refuse_python_only(value: Any) -> None:
    """Raises if a `PythonOnly` field of a value or of one nested in it holds more than its default, which serializing it would drop.

    Raises:
        ValueError: If a field of a `serializable` dataclass differs from its default.
    """
    children: list[Any]

    if isinstance(value, BaseModel):
        children = [getattr(value, name) for name in type(value).model_fields]
    elif is_dataclass(value) and not isinstance(value, type):
        cls = type(value)
        defaults = python_only(cls) if is_serializable(cls) else {}

        for name, default in defaults.items():
            if getattr(value, name) != default:
                raise ValueError(
                    f"{cls.__name__}.{name} holds a custom value that cannot be serialized"
                )

        children = [
            getattr(value, f.name) for f in fields(value) if f.name not in defaults
        ]
    elif isinstance(value, Mapping):
        children = list(value.values())
    elif isinstance(value, list | tuple | set | frozenset):
        children = list(value)
    else:
        return

    for child in children:
        refuse_python_only(child)


def json_serializer(function: Callable[[Any], object], /) -> SchemaSerializer:
    """The `__pydantic_serializer__` that a class declares in its body to be serialized to JSON by a function, also in fields typed `Any`, where pydantic knows no schema."""
    return SchemaSerializer(
        core_schema.any_schema(
            serialization=core_schema.plain_serializer_function_ser_schema(
                function, info_arg=False, when_used="json"
            )
        )
    )


@dataclass(slots=True, frozen=True)
class Runtime:
    """Annotates a type that is known at runtime only, such as `Annotated[Any, Runtime(key_type)]`, so its schema and validation are those of that type.

    Args:
        annotation: The type, which static checkers cannot see in an annotation.
    """

    annotation: Any

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler, /
    ) -> CoreSchema:
        return handler.generate_schema(self.annotation)


def any_annotation(
    annotation: Any, predicate: Callable[[Any], bool], seen: set[int] | None = None
) -> bool:
    """Whether a predicate holds for a type or a type nested in it, also behind type aliases and in metadata."""
    if predicate(annotation):
        return True

    seen = set() if seen is None else seen

    if id(annotation) in seen:
        return False

    seen.add(id(annotation))

    if isinstance(annotation, TypeAliasType):
        return any_annotation(annotation.__value__, predicate, seen)

    origin = get_origin(annotation)

    return any(
        any_annotation(arg, predicate, seen)
        for arg in (*get_args(annotation), *([origin] if origin else []))
    )


def is_serializable(cls: type[Any], /) -> bool:
    """Whether a class is a dataclass that `serializable` configured, not one that only inherits from such a class."""
    return is_dataclass(cls) and "__pydantic_config__" in vars(cls)


def derive(obj: object, /, **values: object) -> None:
    """Sets the derived fields of a frozen dataclass, which its `__post_init__` computes once from its other fields."""
    for name, value in values.items():
        object.__setattr__(obj, name, value)


def serializable[C: type[Any]](cls: C) -> C:
    """Lets pydantic validate and serialize a keyword-only dataclass, described by its docstring.

    Unknown fields are rejected, and the JSON Schema takes its descriptions from the Google-style docstring.
    Constraints of the field types, such as `Annotated[float, Field(gt=0)]`, and their types hold
    when pydantic validates, such as a JSON document or a request, not when Python code constructs the class.

    Raises:
        TypeError: If the class is no dataclass with keyword-only parameters.

    Examples:
        >>> from pydantic import TypeAdapter
        >>> @serializable
        ... @dataclass(slots=True, frozen=True, kw_only=True)
        ... class Scale:
        ...     factor: Annotated[float, Field(gt=0)]
        >>> TypeAdapter(Scale).validate_python({"factor": 0})
        Traceback (most recent call last):
        pydantic_core._pydantic_core.ValidationError: 1 validation error for Scale
        ...
    """
    if positional := [f.name for f in fields(cls) if f.init and not f.kw_only]:
        raise TypeError(
            f"{cls.__name__} takes positional parameters {positional}, declare it with kw_only=True"
        )

    return with_config(_SERIALIZABLE)(cls)
