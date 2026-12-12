"""Shared helpers of the indexable storage backends."""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

from pydantic import BaseModel

from ..helpers import frozendict
from ..sim.embed.metrics import Cosine, Dot, Euclidean


def model_columns(model: type) -> tuple[str, ...]:
    """Return the declared field names of a dataclass or pydantic model.

    Raises:
        TypeError: If the class is neither of them.
    """
    if is_dataclass(model):
        return tuple(f.name for f in fields(model))

    if issubclass(model, BaseModel):
        return tuple(model.model_fields)

    raise TypeError(f"{model!r} is neither a dataclass nor a pydantic model")


@dataclass(frozen=True, slots=True, kw_only=True)
class RowCodec[V]:
    """Convert a casebase value `V` to/from a column-payload mapping.

    The payload mapping holds the user columns cbrkit owns for a row,
    the key column is added/stripped separately by the backend.  Two
    value shapes are supported, selected at construction:

    * **plain text**, `model` is `None`:
      `V` is `str`, the value is stored under the single column of `columns`
      and read back as the bare string.
    * **typed model**, `model` is a class: Pydantic
      `pydantic.BaseModel` values round-trip via
      `model_dump` / `model_validate`, any other class (dataclass,
      SQLAlchemy mapped class, ...) is read via `getattr` and rebuilt via
      its constructor, with the payload being `columns` projected from the
      value.

    `columns` is the explicit set of cbrkit-owned columns, driven
    off the resolved schema, never off dataclass `init=` flags, so the
    dump/load round-trip stays symmetric and independent of how the host
    declared the model.

    Build it with `build`, which derives `names`, `key_field`, and `init_fields`.

    Args:
        model: Class of typed values, plain text if None.
        columns: The user columns of a typed value, the text column of plain text.
        names: The model attribute of each column.
        key_field: The field of the model that `decode` restores the key into, None if there is none.
        init_fields: The fields the constructor of a dataclass model takes, None for other models.

    Examples:
        >>> import dataclasses
        >>> @dataclasses.dataclass
        ... class Car:
        ...     desc: str
        ...     brand: str
        >>> codec = RowCodec.build(model=Car, columns=("desc", "brand"))
        >>> codec.encode(Car("red sedan", "audi"))
        {'desc': 'red sedan', 'brand': 'audi'}
        >>> codec.decode({"desc": "red sedan", "brand": "audi"})
        Car(desc='red sedan', brand='audi')
        >>> RowCodec.build(columns=("value",)).encode("hello")
        {'value': 'hello'}
    """

    model: type[V] | None = None
    columns: tuple[str, ...] = ()
    names: Mapping[str, str] = field(default_factory=frozendict)
    key_field: str | None = None
    init_fields: frozenset[str] | None = None

    @classmethod
    def build(
        cls,
        *,
        model: type[V] | None = None,
        columns: tuple[str, ...] = (),
        key_column: str | None = None,
        attributes: Mapping[str, str] | None = None,
    ) -> RowCodec[V]:
        """Derive the attribute names, the key field, and the constructor fields of a codec.

        Args:
            model: Class of typed values, plain text if None.
            columns: The user columns of a typed value, the text column of plain text.
            key_column: Column of the key, which `decode` restores into the field of that name if the model has one,
                so a field that the model would otherwise fill itself, such as a generated id, matches the key.
            attributes: Model attribute names for columns mapped under a different name.
        """
        if model is None:
            return cls(columns=columns)

        attributes = attributes or {}
        key_field = None

        if key_column is not None:
            candidate = attributes.get(key_column, key_column)
            has_key = (
                candidate in model_columns(model)
                if is_dataclass(model) or issubclass(model, BaseModel)
                else hasattr(model, candidate)
            )

            if has_key:
                key_field = candidate

        return cls(
            model=model,
            columns=columns,
            names=frozendict((c, attributes.get(c, c)) for c in columns),
            key_field=key_field,
            init_fields=frozenset(f.name for f in fields(model) if f.init)
            if is_dataclass(model)
            else None,
        )

    def encode(self, value: V) -> dict[str, Any]:
        """Project a value to its column payload (key column excluded).

        Pydantic models go through `model_dump`, every other model type
        (dataclass, SQLAlchemy mapped class, ...) is read attribute-wise via
        `getattr`, the latter covers ORM rows used as plain data carriers.
        """
        if self.model is None:
            return {self.columns[0]: value}

        if isinstance(value, BaseModel):
            data = value.model_dump(include=set(self.names.values()))
            return {c: data[a] for c, a in self.names.items() if a in data}

        return {c: getattr(value, a) for c, a in self.names.items()}

    def decode(self, payload: Mapping[str, Any], key: Any = None) -> V:
        """Rebuild a value from a column payload (extra columns ignored), with its `key` in the `key_field`.

        Fields of a dataclass that its constructor does not take are set on the built value.
        """
        if self.model is None:
            return payload[self.columns[0]]

        data = {a: payload[c] for c, a in self.names.items() if c in payload}
        if self.key_field is not None and key is not None:
            data[self.key_field] = key
        if issubclass(self.model, BaseModel):
            return self.model.model_validate(data)
        init = self.init_fields
        if init is None:
            return self.model(**data)
        value = self.model(**{k: v for k, v in data.items() if k in init})
        for name, item in data.items():
            if name not in init:
                object.__setattr__(value, name, item)
        return value


type VectorMetric = Cosine | Dot | Euclidean
"""Vector metric of a dense index, one of `cbrkit.sim.embed.metrics.VECTOR_METRICS`.

The scores come from the backend, so they may differ from those of the metric itself.
"""


__all__ = [
    "RowCodec",
    "VectorMetric",
    "model_columns",
]
