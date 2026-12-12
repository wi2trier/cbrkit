from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Annotated, Any, TypeAliasType, get_args, get_origin, get_type_hints

from pydantic import BaseModel, Field, GetCoreSchemaHandler, create_model
from pydantic_core import CoreSchema

from .._shared.family import Family, using

__all__ = ["SerializedAs", "Unit", "extend", "nests"]


@dataclass(slots=True, frozen=True)
class SerializedAs:
    """Annotates a field that a protocol types, so that it validates and serializes as a class.

    Any implementation of the protocol works in Python,
    while serialized forms hold the configuration of the class and raise for other implementations.

    Args:
        cls: The class that the field validates and serializes as.
        name: The schema definition name for a specialization of a generic dataclass.

    Examples:
        >>> from collections.abc import Callable
        >>> from pydantic import TypeAdapter
        >>> @dataclass(frozen=True)
        ... class Doubler:
        ...     factor: int = 2
        ...     def __call__(self, value: int) -> int:
        ...         return value * self.factor
        >>> adapter = TypeAdapter(Annotated[Callable[[int], int], SerializedAs(Doubler)])
        >>> adapter.validate_python({"factor": 3})(1)
        3
    """

    cls: type
    name: str | None = None

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        schema = handler.generate_schema(self.cls)

        if self.name is None:
            return schema

        resolved = handler.resolve_ref_schema(schema)

        if resolved["type"] != "dataclass":
            raise TypeError("Only a dataclass can have a custom schema name")

        return {**resolved, "ref": self.name}


type Unit = Annotated[float, Field(ge=0, le=1)]
"""A number between 0 and 1 such as a similarity, validated in configurations."""


def nests(cls: type[Any], predicate: Callable[[Any], bool]) -> bool:
    """Whether the type of a field of a dataclass or a type nested in it satisfies a predicate, also its metadata.

    Examples:
        >>> @dataclass
        ... class Pair:
        ...     values: tuple[int, Annotated[str, "label"]]
        >>> nests(Pair, lambda annotation: annotation == "label"), nests(Pair, lambda annotation: annotation is float)
        (True, False)
    """
    hints = get_type_hints(cls, include_extras=True)
    seen: set[int] = set()

    def matches(annotation: Any) -> bool:
        if id(annotation) in seen:
            return False

        seen.add(id(annotation))

        if predicate(annotation):
            return True

        if isinstance(annotation, TypeAliasType):
            return matches(annotation.__value__)

        origin = get_origin(annotation)

        return any(map(matches, get_args(annotation))) or (
            origin is not None and matches(origin)
        )

    return any(matches(hints[f.name]) for f in fields(cls))


def extend[M: BaseModel](model: type[M], *families: Family) -> type[M]:
    """A subclass of a model whose fields also accept the members of further families.

    Nested fields accept them too, so a custom member serializes wherever a built-in one does.

    Args:
        model: The model.
        families: The families whose members are added.

    Examples:
        >>> from cbrkit.schema import serializable
        >>> @serializable
        ... @dataclass(slots=True, frozen=True, kw_only=True)
        ... class Exact:
        ...     '''Whether the case is the query.'''
        >>> @serializable
        ... @dataclass(slots=True, frozen=True, kw_only=True)
        ... class Prefix:
        ...     '''Whether the case starts with the query.'''
        >>> class Config(BaseModel):
        ...     measure: Annotated[Any, Family("measure", (Exact,))]
        >>> Extended = extend(Config, Family("measure", (Prefix,)))
        >>> Extended.model_validate({"measure": {"kind": "prefix"}}).measure
        Prefix()
    """
    built = create_model(model.__name__, __base__=model, __module__=model.__module__)

    with using(*families):
        built.model_rebuild(force=True)

    return built
