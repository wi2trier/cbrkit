"""Pydantic models of the cases and queries of a specification, derived from its measures."""

import inspect
from collections.abc import Iterable, Mapping, Sequence
from types import get_original_bases
from typing import (
    Annotated,
    Any,
    ClassVar,
    Protocol,
    TypeVar,
    get_args,
    get_origin,
    runtime_checkable,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    TypeAdapter,
    WithJsonSchema,
    create_model,
    model_validator,
)
from pydantic.errors import PydanticInvalidForJsonSchema, PydanticSchemaGenerationError

from .._shared.docstrings import parse_docstring
from .._shared.models import Runtime
from ..errors import Refused
from ..sim import AttributeValue
from ..typing import Casebase, JsonEntry, PairFunc
from ._config import Config

__all__ = [
    "ObservingFunc",
    "ValueTypedFunc",
    "blank",
    "case_model",
    "normalize_query",
]


@runtime_checkable
class ValueTypedFunc(Protocol):
    """A measure that declares the type of the values it compares where that differs from the `V` of its `cbrkit.typing.PairFunc` base.

    The JSON Schema of cases is derived from the declaration, or else from the base.
    """

    value_type: ClassVar[Any]
    """The type of the compared values, such as `str` or `Sequence[Any]`."""


@runtime_checkable
class ObservingFunc(Protocol):
    """A measure that describes the values of an attribute that it has been observed on, which queries are validated against.

    `cbrkit.sim.generic.Equality` lists the distinct texts and the number measures their range,
    so the JSON Schema of a query tells a language model which values exist.
    """

    def observe(self, values: Iterable[Any], /) -> Mapping[str, JsonEntry] | None:
        """The JSON Schema of the observed values, None if they tell nothing."""
        ...


def blank(value: object) -> bool:
    """Whether the value of a query attribute is left out, which null, empty or whitespace text, and records of blank values are.

    Examples:
        >>> blank(None), blank(" "), blank(0), blank("a")
        (True, True, False, False)
        >>> blank({"fuel": "", "engine": {}}), blank({"fuel": "gas"})
        (True, False)
    """
    if isinstance(value, Mapping):
        return all(blank(item) for item in value.values())

    return value is None or (isinstance(value, str) and not value.strip())


def records(cases: Casebase[Any, Any] | None) -> list[Mapping[str, Any]] | None:
    """The cases that are records, None if there are no cases at hand.

    Examples:
        >>> records({0: {"a": 1}, 1: "text"}), records(None)
        ([{'a': 1}], None)
    """
    if cases is None:
        return None

    return [case for case in cases.values() if isinstance(case, Mapping)]


def column(
    rows: Sequence[Mapping[str, Any]] | None, name: str
) -> tuple[list[Any] | None, list[Mapping[str, Any]] | None]:
    """The values of an attribute in the records and those of them that are records themselves, None if there are no records.

    Examples:
        >>> column([{"a": 1}, {"a": {"b": 2}}, {}], "a")
        ([1, {'b': 2}, None], [{'b': 2}])
    """
    if rows is None:
        return None, None

    values = [row.get(name) for row in rows]

    return values, [value for value in values if isinstance(value, Mapping)]


def _prune(query: Mapping[str, Any]) -> dict[str, Any]:
    """The partial record of a query, without the attributes whose values are blank, also in nested records.

    Examples:
        >>> _prune({"price": 10, "fuel": " ", "engine": {"fuel": "", "power": 5}, "other": {"a": None}})
        {'price': 10, 'engine': {'power': 5}}
    """
    return {
        name: _prune(value) if isinstance(value, Mapping) else value
        for name, value in query.items()
        if not blank(value)
    }


def _unknown(
    query: Mapping[str, Any], attributes: Mapping[str, object], prefix: str = ""
) -> str | None:
    """Why the query names attributes that the case base does not compare, None if it names none."""
    if unknown := sorted(set(query) - set(attributes)):
        return (
            f"The query names unknown attributes {', '.join(prefix + name for name in unknown)}. "
            f"Call describe for the attributes: {', '.join(prefix + name for name in attributes)}."
        )

    for name, value in query.items():
        measure = attributes[name]

        if (
            isinstance(measure, AttributeValue)
            and isinstance(value, Mapping)
            and (reason := _unknown(value, measure.attributes, f"{prefix}{name}."))
        ):
            return reason

    return None


def normalize_query(
    query: Mapping[str, Any], attributes: Mapping[str, object]
) -> dict[str, Any]:
    """The partial record of a query without its blank attributes, which need not be known, nested ones included.

    Args:
        query: The attributes of the query.
        attributes: The measures of the attributes that the case base compares by their names,
            whose nested records are checked by their own attributes.

    Raises:
        cbrkit.errors.Refused: If the query names attributes that the case base does not compare.

    Examples:
        >>> from cbrkit.sim.generic import Equality
        >>> attributes = {"price": Equality(), "fuel": Equality()}
        >>> normalize_query({"price": 10, "fuel": " ", "colour": None}, attributes)
        {'price': 10}
        >>> normalize_query({"colour": "red"}, attributes)
        Traceback (most recent call last):
        cbrkit.errors.Refused: The query names unknown attributes colour. Call describe for the attributes: price, fuel.
    """
    named = _prune(query)

    if reason := _unknown(named, attributes):
        raise Refused(reason)

    return named


def _concrete(annotation: Any) -> Any:
    """The annotation if pydantic has a JSON Schema for it, `Any` otherwise."""
    try:
        TypeAdapter(annotation).json_schema()
    except PydanticSchemaGenerationError, PydanticInvalidForJsonSchema:
        return Any

    return annotation


def _bound(annotation: Any, arguments: Mapping[Any, Any]) -> Any:
    """The annotation with its type variables replaced by their arguments, the unknown ones by `Any`."""
    if isinstance(annotation, TypeVar):
        return arguments.get(annotation, Any)

    if parameters := getattr(annotation, "__parameters__", ()):
        return annotation[tuple(arguments.get(param, Any) for param in parameters)]

    return annotation


def _pair_value(base: Any, arguments: Mapping[Any, Any]) -> Any | None:
    """The `V` of the `PairFunc[V, R]` that a class or its parametrized base derives from, None if it derives from none."""
    cls = get_origin(base) or base
    args = tuple(_bound(arg, arguments) for arg in get_args(base))

    if cls is PairFunc:
        return args[0] if args else Any

    if not isinstance(cls, type):
        return None

    inner = dict(zip(getattr(cls, "__parameters__", ()), args, strict=False))

    return next(
        (
            found
            for parent in get_original_bases(cls)
            if (found := _pair_value(parent, inner)) is not None
        ),
        None,
    )


def _value_type(
    measure: object,
    *,
    stored: bool = False,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> Any:
    """The type of the values that a measure compares, as it declares it or its `PairFunc` base does, see `ValueTypedFunc`.

    Attribute-value measures give a model of their attributes, which describes the values observed in the `records`,
    graph measures the graph of `cbrkit.model.graph`, validated from and serialized to its JSON form.

    Examples:
        >>> from cbrkit.sim.numbers import Linear
        >>> _value_type(Linear(max_distance=1))
        Number
    """
    if isinstance(measure, AttributeValue):
        return _model("Attributes", measure.attributes, stored=stored, records=records)

    if isinstance(measure, ValueTypedFunc):
        return _concrete(measure.value_type)

    return _concrete(_pair_value(type(measure), {}) or Any)


def _description(measure: object) -> str:
    summary = parse_docstring(inspect.getdoc(type(measure)) or "")[0].split("\n")[0]

    return f"Compared by {type(measure).__name__}: {summary}"


class _Strict(BaseModel):
    """The base of the models of cases, which reject unknown attributes and numbers that are not finite."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class _Query(_Strict):
    """The base of the models of queries, which leave blank attributes out before typed fields see them
    and name the attributes to call for an unknown one."""

    @model_validator(mode="before")
    @classmethod
    def _blanks(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data

        return normalize_query(data, cls.model_fields)


def _observed(value_type: Any, measure: object, values: Sequence[Any] | None) -> Any:
    """The type of the values of an attribute, whose JSON Schema is that of the values observed if the measure describes them."""
    if values is not None and isinstance(measure, ObservingFunc):
        observed = measure.observe(values)

        if observed is not None:
            return Annotated[Any, Runtime(value_type), WithJsonSchema(dict(observed))]

    return value_type


def _model(
    name: str,
    measures: Mapping[str, object],
    *,
    stored: bool,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> type[BaseModel]:
    fields: dict[str, Any] = {}

    for attribute, measure in measures.items():
        values, nested = column(records, attribute)
        value_type = _value_type(measure, stored=stored, records=nested)

        fields[attribute] = (
            _observed(value_type, measure, values) | None,
            Field(default=None, description=_description(measure)),
        )

    return create_model(name, __base__=_Strict if stored else _Query, **fields)


def case_model(
    config: Config, stored: bool = False, cases: Casebase[Any, Any] | None = None
) -> type[BaseModel]:
    """The model of the cases and queries of a configuration, every attribute being optional.

    Queries may leave out attributes, so `model_dump(exclude_unset=True)` gives the partial query,
    and blank values of a query are left out before they are validated.
    Unknown attributes and numbers that are not finite are rejected, so stored solutions never add columns to the case base.
    The model of stored cases is named `StoredCase` instead of `Case`, and keeps blank values as they are.

    Args:
        config: The configuration whose similarity defines the attributes.
        stored: Whether the model is that of stored cases, which keep blank values.
        cases: The case base whose records the schema of the queries describes, listing the values
            of a text attribute compared for equality and the range of a number.

    Examples:
        >>> from cbrkit.io import Source
        >>> from cbrkit.spec import infer
        >>> config = infer({0: {"price": 1.0, "fuel": "petrol"}}, Source(format="json"))
        >>> sorted(case_model(config).model_json_schema()["properties"])
        ['fuel', 'price']
        >>> cases = dict(enumerate(
        ...     {"price": price, "fuel": fuel} for price, fuel in [(1.0, "petrol"), (2.0, "diesel")] * 2
        ... ))
        >>> config = infer(cases, Source(format="json"))
        >>> schema = case_model(config, cases=cases).model_json_schema()["properties"]
        >>> schema["fuel"]["anyOf"][0], schema["price"]["anyOf"][0]["examples"]
        ({'enum': ['diesel', 'petrol'], 'type': 'string'}, [1.0, 2.0])
    """
    return model_from_measure(config.measure, stored=stored, cases=cases)


def model_from_measure(
    measure: PairFunc[Any, Any],
    *,
    stored: bool = False,
    cases: Casebase[Any, Any] | None = None,
) -> type[BaseModel]:
    """Build the query or stored case model from its similarity measure."""
    name = "StoredCase" if stored else "Case"

    if isinstance(measure, AttributeValue):
        return _model(
            name,
            measure.attributes,
            stored=stored,
            records=None if stored else records(cases),
        )

    return create_model(
        name, __base__=RootModel, root=(_value_type(measure, stored=stored), ...)
    )
