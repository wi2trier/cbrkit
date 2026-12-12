"""A storage of JSON cases as a storage of typed cases."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any, override

from pydantic import JsonValue, TypeAdapter

from .._patch import check_expected
from ..typing import Casebase, Patch, Storage

__all__ = ["TypedStorage"]


@dataclass(frozen=True, slots=True, kw_only=True)
class TypedStorage[K, V](Storage[K, V]):
    """A storage of JSON cases as a storage of typed cases, such as pydantic models.

    Args:
        storage: The storage of the JSON cases.
        adapter: Validates and dumps the cases, such as `TypeAdapter(Case[str, str])`.

    Examples:
        >>> import asyncio
        >>> from datetime import date
        >>> from cbrkit.indexable import InMemory
        >>> storage = TypedStorage(storage=InMemory(key_type=int), adapter=TypeAdapter(date))
        >>> asyncio.run(storage.patch_index(Patch(add=[date(2024, 1, 2)], expected=None)))
        [0]
        >>> dict(asyncio.run(storage.storage.get_index())), dict(asyncio.run(storage.get_index()))
        ({0: '2024-01-02'}, {0: datetime.date(2024, 1, 2)})
    """

    storage: Storage[K, Any]
    adapter: TypeAdapter[V]

    def _load(self, cases: Casebase[K, Any]) -> dict[K, V]:
        return {key: self.adapter.validate_python(case) for key, case in cases.items()}

    def _dump_case(self, case: V) -> JsonValue:
        return self.adapter.dump_python(case, mode="json")

    def _dump(self, cases: Casebase[K, V]) -> dict[K, JsonValue]:
        return {key: self._dump_case(case) for key, case in cases.items()}

    @override
    async def get_index(self) -> dict[K, V]:
        """The current cases."""
        return self._load(await self.storage.get_index())

    @property
    @override
    def key_type(self) -> type[K]:
        """The type of the keys of the storage."""
        return self.storage.key_type

    @override
    async def get_keys(self) -> Collection[K]:
        """The keys of the current cases."""
        return await self.storage.get_keys()

    @override
    async def get_cases(self, keys: Collection[K], /) -> dict[K, V]:
        """The current cases of the keys, leaving out the keys that hold no case."""
        return self._load(await self.storage.get_cases(keys))

    @override
    async def patch_index(self, patch: Patch[K, V], /) -> Sequence[K]:
        """Inserts, replaces, deletes, and adds cases as one mutation, see `cbrkit.typing.Storage`."""
        expected = None

        if patch.expected is not None:
            # Compare typed cases, then let the storage check their raw values atomically.
            expected = await self.storage.get_cases(patch.expected)
            check_expected(
                self._load(expected), patch.expected, project=self._dump_case
            )

        return await self.storage.patch_index(
            Patch(
                upsert=self._dump(patch.upsert),
                delete=patch.delete,
                add=[self._dump_case(case) for case in patch.add],
                insert=self._dump(patch.insert),
                expected=expected,
                partial=patch.partial,
            )
        )
