"""An immutable and hashable mapping that pydantic validates from and serializes to a dict."""

from collections.abc import (
    ItemsView,
    Iterable,
    Iterator,
    KeysView,
    Mapping,
    ValuesView,
)
from typing import Any, ClassVar, Self, get_args, override

from pydantic import GetCoreSchemaHandler
from pydantic_core import CoreSchema, SchemaSerializer, core_schema

from .models import json_serializer

__all__ = ["frozendict"]


class frozendict[K, V](Mapping[K, V]):
    """Immutable, hashable mapping, a stand-in for the builtin of PEP 814.

    Equal to any mapping with the same items and hashable if its values are.
    Pydantic serializes it as a dict in JSON mode, also in fields typed `Any`.

    Examples:
        >>> d = frozendict({"a": 1}, b=2)
        >>> d
        frozendict({'a': 1, 'b': 2})
        >>> d == {"a": 1, "b": 2}, hash(d) == hash(frozendict(b=2, a=1))
        (True, True)
        >>> {"a": 0, "c": 3} | d
        frozendict({'a': 1, 'c': 3, 'b': 2})
    """

    __slots__ = ("_data", "_hash")
    __pydantic_serializer__: ClassVar[SchemaSerializer] = json_serializer(dict)

    _data: dict[K, V]
    _hash: int | None

    def __init__(
        self, data: Mapping[K, V] | Iterable[tuple[K, V]] = (), /, **kwargs: V
    ) -> None:
        self._data = dict(data, **kwargs)
        self._hash = None

    @classmethod
    def adopt(cls, data: dict[K, V], /) -> Self:
        """Wraps a freshly built dict without copying it, which must not be changed afterwards.

        Examples:
            >>> frozendict.adopt({"a": 1})
            frozendict({'a': 1})
        """
        self = cls.__new__(cls)
        self._data = data
        self._hash = None

        return self

    def __getitem__(self, key: K) -> V:
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    @override
    def __contains__(self, key: object) -> bool:
        return key in self._data

    @override
    def keys(self) -> KeysView[K]:
        return self._data.keys()

    @override
    def items(self) -> ItemsView[K, V]:
        return self._data.items()

    @override
    def values(self) -> ValuesView[V]:
        return self._data.values()

    @override
    def __eq__(self, other: object) -> bool:
        return self._data == other

    @override
    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash(frozenset(self._data.items()))

        return self._hash

    @override
    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._data!r})"

    def __or__(self, other: Mapping[K, V]) -> Self:
        return type(self)({**self._data, **other})

    def __ror__(self, other: Mapping[K, V]) -> Self:
        return type(self)({**other, **self._data})

    @override
    def __reduce__(self) -> tuple[type[Self], tuple[dict[K, V]]]:
        return type(self), (self._data,)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        key, value = get_args(source) or (Any, Any)
        schema = core_schema.dict_schema(
            handler.generate_schema(key), handler.generate_schema(value)
        )

        return core_schema.no_info_after_validator_function(
            cls,
            schema,
            serialization=core_schema.wrap_serializer_function_ser_schema(
                lambda data, serializer: serializer(dict(data)), schema=schema
            ),
        )
