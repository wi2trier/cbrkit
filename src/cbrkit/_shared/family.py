"""A `Family` is an immutable set of serializable dataclasses that share a `kind` tag.

It validates and serializes its members by that tag and builds the JSON Schema offering all of them.
A member declares no tag, a family registers it under `kind_of` its class name,
so that it serializes with its kind wherever pydantic handles it, also outside of a family.
"""

import re
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import InitVar, dataclass, field, fields
from functools import lru_cache, partial
from types import MappingProxyType
from typing import Any

from pydantic import (
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    SerializerFunctionWrapHandler,
    TypeAdapter,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, core_schema

from .models import derive, is_serializable, python_only

__all__ = ["Family", "adapter", "kind_of", "resolve", "scope", "using"]

_WORDS = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def kind_of(cls: type[Any]) -> str:
    """The kind of a class, its name in snake case, which keeps acronyms together.

    Examples:
        >>> class GeometricMean: ...
        >>> class VF2Networkx: ...
        >>> class BM25: ...
        >>> kind_of(GeometricMean), kind_of(VF2Networkx), kind_of(BM25)
        ('geometric_mean', 'vf2_networkx', 'bm25')
    """
    return _WORDS.sub("_", cls.__name__).lower()


def _untag(kind: str, value: Any) -> Any:
    """The input of a member without its kind, which has to be the kind of the member."""
    if not isinstance(value, Mapping) or "kind" not in value:
        return value

    if value["kind"] != kind:
        raise ValueError(f"The kind {value['kind']!r} is not {kind!r}")

    return {name: item for name, item in value.items() if name != "kind"}


def _tag(kind: str, value: Any, handler: SerializerFunctionWrapHandler) -> Any:
    return {"kind": kind, **handler(value)}


def _member_core_schema(
    cls: type[Any], source: Any, handler: GetCoreSchemaHandler
) -> CoreSchema:
    """The schema of a registered dataclass, which takes and gives its kind.

    Its fields declared by the name of a family that no enclosing schema provides mean the family that registered it under that name.
    """
    families: Mapping[str, Family] = vars(cls).get("__families__", {})
    active = scope()

    with using(*(family for name, family in families.items() if name not in active)):
        schema = handler.resolve_ref_schema(handler(source))

    # subclasses inherit the hook, but only a registered class has a kind of its own
    if (kind := vars(cls).get("kind")) is None or schema["type"] != "dataclass":
        return schema

    tagged = schema.copy()
    tagged["schema"] = core_schema.no_info_before_validator_function(
        partial(_untag, kind), schema["schema"]
    )
    tagged["serialization"] = core_schema.wrap_serializer_function_ser_schema(
        partial(_tag, kind)
    )

    return tagged


def _member_json_schema(
    cls: type[Any], schema: CoreSchema, handler: GetJsonSchemaHandler
) -> JsonSchemaValue:
    json_schema = handler(schema)

    if (kind := vars(cls).get("kind")) is not None:
        definition = handler.resolve_ref_schema(json_schema)
        definition["properties"] = {
            "kind": {"const": kind, "default": kind, "type": "string"},
            **definition.get("properties", {}),
        }

    return json_schema


def _register(cls: type[Any], family: Family) -> None:
    """Tags a serializable dataclass with its kind, so that pydantic validates and serializes it with a `kind` key.

    It records the family by its name, the last one registering it wins.

    Raises:
        TypeError: If the class is no serializable dataclass or has a field named kind.
    """
    if not is_serializable(cls):
        raise TypeError(f"{cls.__name__} is no serializable dataclass")

    if any(f.name == "kind" for f in fields(cls)):
        raise TypeError(
            f"{cls.__name__} has a kind field, but a family derives the kind from the class name"
        )

    # a class attribute, which tagged unions look up on instances
    cls.kind = kind_of(cls)
    cls.__families__ = MappingProxyType(
        {**vars(cls).get("__families__", {}), family.name: family}
    )
    cls.__get_pydantic_core_schema__ = classmethod(_member_core_schema)
    cls.__get_pydantic_json_schema__ = classmethod(_member_json_schema)


@dataclass(slots=True, frozen=True)
class Family:
    """An immutable family of classes that serialize with a `kind` discriminator.

    Members are `serializable` dataclasses, which a family registers with their kind, see `kind_of`,
    such as `geometric_mean` for a class `GeometricMean`, so renaming a class changes its kind.
    Registered classes take and give their kind wherever pydantic validates or serializes them by their type,
    and their JSON Schemas show it.
    Serialized as `Any`, such as the defaults in JSON Schemas, they lack it,
    so a field defaults to a member with a `default_factory`.
    A field annotated with a family, as in `Annotated[Any, Family("pooling", (Mean, Max))]`,
    validates and serializes every member by its kind,
    and its JSON Schema offers all members with descriptions from their docstrings.
    JSON Schemas list the members once, as a definition named by the `title` of the family,
    and name each member by its class, so the classes of all families need distinct names.

    A family is a value: `|` combines two families of the same name into a new one,
    and `using` adds families to the pydantic schemas built in its block.
    A family whose members nest it across modules is declared by its name alone, as in `Family("measure")`,
    so that the modules of the members need not import each other.
    Inside a member, such a field means the family that is being built, so the members nest each other without importing it,
    and the family that registered the member if its own schema is built, as in `TypeAdapter(member)`.

    Args:
        name: Name of the family in words, for error messages and JSON Schemas.
        members: The member classes.
        register: Whether the family registers its members, which a family does where it is declared.
            Derived families, such as those of `|`, `resolve`, and `using`, leave them as their declarations made them.

    Attributes:
        by_kind: The members by their kind.

    Raises:
        TypeError: If a member is no serializable dataclass or has a field named kind.
        ValueError: If two members have the same kind.

    Examples:
        >>> from .models import serializable
        >>> @serializable
        ... @dataclass(slots=True, frozen=True, kw_only=True)
        ... class Mean:
        ...     '''The arithmetic mean.'''
        >>> @serializable
        ... @dataclass(slots=True, frozen=True, kw_only=True)
        ... class KMax:
        ...     '''The mean of the k largest values.'''
        ...     k: int = 1
        >>> family = Family("pooling", (Mean,)) | Family("pooling", (KMax,))
        >>> sorted(family.by_kind), KMax.kind
        (['k_max', 'mean'], 'k_max')
    """

    name: str
    members: tuple[type[Any], ...] = ()
    register: InitVar[bool] = True
    by_kind: Mapping[str, type[Any]] = field(init=False, repr=False, compare=False)

    def __post_init__(self, register: bool) -> None:
        if register:
            for cls in self.members:
                _register(cls, self)

        by_kind = {cls.kind: cls for cls in self.members}

        if len(by_kind) < len(self.members):
            kinds = [cls.kind for cls in self.members]
            duplicates = sorted({kind for kind in kinds if kinds.count(kind) > 1})

            raise ValueError(f"Duplicate {self.name} kinds {duplicates}")

        derive(self, by_kind=by_kind)

    @property
    def title(self) -> str:
        """Name of the family in JSON Schemas, such as `SimilarityValue` for the name `similarity value`."""
        return "".join(word[:1].upper() + word[1:] for word in self.name.split())

    def __or__(self, other: Family) -> Family:
        """The members of both families, which need the same name.

        Raises:
            ValueError: If the families have different names.
        """
        if other.name != self.name:
            raise ValueError(f"Cannot combine {self.name} and {other.name} families")

        return Family(
            self.name,
            tuple(dict.fromkeys((*self.members, *other.members))),
            register=False,
        )

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        family = resolve(self)

        if not family.members:
            raise TypeError(
                f"No {family.name} members are given, it only stands for the family of a member that nests it"
            )

        # a field declared by the name of the family inside a member means the family itself
        with using(family):
            if len(family.members) == 1:
                schema = handler.generate_schema(family.members[0])
            else:
                # a definition named by the family, so that its members are listed once
                schema = core_schema.tagged_union_schema(
                    {
                        kind: handler.generate_schema(cls)
                        for kind, cls in family.by_kind.items()
                    },
                    discriminator="kind",
                    ref=f"{family.title}:{hash(family.members)}",
                )

        return core_schema.no_info_after_validator_function(
            _same,
            schema,
            serialization=core_schema.wrap_serializer_function_ser_schema(
                family._serialize, schema=schema
            ),
        )

    def _serialize(self, value: Any, handler: SerializerFunctionWrapHandler) -> Any:
        """Serializes a member, refusing values that would not round-trip.

        Raises:
            ValueError: If the value is no member,
                or one of its `PythonOnly` fields differs from its default.
        """
        cls = type(value)

        if cls not in self.members:
            raise ValueError(
                f"{cls.__name__} is no {self.name} kind and cannot be serialized"
            )

        for name, default in python_only(cls).items():
            if getattr(value, name) != default:
                raise ValueError(
                    f"{cls.__name__}.{name} holds a custom value that cannot be serialized"
                )

        return handler(value)


def _same(value: Any) -> Any:
    return value


_SCOPE: ContextVar[Mapping[str, Family]] = ContextVar(
    "families", default=MappingProxyType({})
)


def scope() -> Mapping[str, Family]:
    """The families that `using` adds, by name, inside the current block."""
    return _SCOPE.get()


def resolve(family: Family) -> Family:
    """The members that a field annotated with a family accepts.

    These are the members of the family and those of the families of the same name that `using` adds.
    """
    if (added := scope().get(family.name)) is not None:
        return family | added

    return family


@contextmanager
def using(*families: Family) -> Generator[None]:
    """Adds the members of families to the fields annotated with families of the same names.

    Applies to the pydantic schemas built inside the block.

    Args:
        families: The families whose members are added.
    """
    added = dict(scope())

    for family in families:
        added[family.name] = (
            added[family.name] | family if family.name in added else family
        )

    token = _SCOPE.set(added)

    try:
        yield
    finally:
        _SCOPE.reset(token)


@lru_cache(maxsize=256)
def adapter[T](
    cls: type[T], families: frozenset[Family] = frozenset(), /
) -> TypeAdapter[T]:
    """The `TypeAdapter` of a type, built once, with the members of families added as by `using`."""
    with using(*families):
        return TypeAdapter(cls)
