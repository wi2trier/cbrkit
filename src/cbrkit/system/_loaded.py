"""Case bases loaded from files in memory, and the cache that keeps them for hosts that serve many requests."""

import threading
from collections import OrderedDict
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
)
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any, override

from pydantic import JsonValue

from ..helpers import frozendict
from ..io import FileKey, Polars, Source, decoded_size, load_detected
from ..limits import Limits
from ..sim.embed.core import Keyed
from ..spec import Config, case_model, infer
from ..typing import Casebase, EmbeddingFunc, NumpyArray

__all__ = ["CaseBaseCache", "Files", "Loaded", "load"]

type Files = Mapping[str, bytes] | Callable[[], Mapping[str, bytes]]
"""The content of the files of a case base by their path relative to the folder, or the one file by its name,
or a function that reads them, which a cache hit spares."""

MEMORY_FACTOR = 4
"""How many times larger than what its files decode to a loaded case base is estimated to be in memory."""


class _Store(MutableMapping[str, NumpyArray]):
    """The vectors of texts by text, which counts the bytes that they hold as they come and go and reports their growth."""

    def __init__(self, on_grow: Callable[[], None]) -> None:
        self._vectors: dict[str, NumpyArray] = {}
        self._lock = threading.Lock()
        self._on_grow = on_grow
        self.nbytes = 0

    def __getitem__(self, key: str) -> NumpyArray:
        return self._vectors[key]

    def __setitem__(self, key: str, value: NumpyArray) -> None:
        self.update({key: value})

    @override
    def update(
        self,
        other: Keyed | Iterable[tuple[str, NumpyArray]] = (),
        /,
        **kwargs: NumpyArray,
    ) -> None:
        """Stores the vectors under one lock and reports the growth once."""
        with self._lock:
            for key, value in dict(other, **kwargs).items():
                if (old := self._vectors.get(key)) is not None:
                    self.nbytes -= old.nbytes

                self._vectors[key] = value
                self.nbytes += value.nbytes

        self._on_grow()

    def __delitem__(self, key: str) -> None:
        with self._lock:
            self.nbytes -= self._vectors.pop(key).nbytes

    def __iter__(self) -> Iterator[str]:
        return iter(tuple(self._vectors))

    def __len__(self) -> int:
        return len(self._vectors)


@dataclass(slots=True, eq=False)
class Loaded[V]:
    """A case base loaded from files in memory with the configuration inferred from its cases.

    It is shared between the requests of a host, so besides its values it holds what they derive and fill, which is why it is no frozen value:
    the vectors of the texts of its cases, which `cbrkit.system.System.from_loaded` fills as long as the case base is kept,
    so its cases are embedded once per embedder rather than on every request, see `embedding_store`,
    the schema of its queries, which `query_schema` computes once,
    and what `memoized` keeps, such as the system built from it.

    Args:
        config: The configuration that ranks queries, see `cbrkit.spec.infer`.
        cases: The cases by their keys, read once from the files, which every system built from it shares.
        size: The bytes of the files it was loaded from, or the estimated size of a decoded table if larger,
            so a cached case base meets the same limits as a cold load.
        on_grow: Called after the vectors of the case base grew, which the cache that keeps it sets to drop case bases beyond its budget.
    """

    config: Config
    cases: frozendict[FileKey, V]
    size: int
    on_grow: Callable[[], None] | None = field(default=None, repr=False)
    _embeddings: dict[str, tuple[EmbeddingFunc[str, NumpyArray], _Store]] = field(
        default_factory=dict, init=False, repr=False
    )
    _query_schema: dict[str, JsonValue] | None = field(default=None, init=False, repr=False)
    _kept: tuple[Any, Any] | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def _grew(self) -> None:
        if self.on_grow is not None:
            self.on_grow()

    def embedding_store(
        self, name: str, embedder: EmbeddingFunc[str, NumpyArray]
    ) -> MutableMapping[str, NumpyArray]:
        """The vectors of the texts that an embedder embedded under a name, which another embedder under the same name starts anew."""
        with self._lock:
            kept = self._embeddings.get(name)

            if kept is None or kept[0] != embedder:
                kept = self._embeddings[name] = (embedder, _Store(self._grew))

            return kept[1]

    def query_schema(self) -> dict[str, JsonValue]:
        """The JSON Schema of a query, listing the values of a categorical attribute and the range of a number, empty for graphs.

        It is computed on first use and kept, so the caller shares the dictionary and does not mutate it.
        """
        with self._lock:
            if self._query_schema is None:
                self._query_schema = (
                    {}
                    if self.config.source.graphs
                    else case_model(self.config, cases=self.cases).model_json_schema()
                )

            return self._query_schema

    def memoized[T](self, key: Any, build: Callable[[], T]) -> T:
        """The value that `build` gave for an equal key last time, built anew for another key, so a host that asks for the same value on every request builds it once."""
        with self._lock:
            kept = self._kept

        if kept is not None and kept[0] == key:
            return kept[1]

        value = build()

        with self._lock:
            self._kept = (key, value)

        return value

    @property
    def weight(self) -> int:
        """The bytes that the case base is estimated to weigh in memory, its files times `MEMORY_FACTOR` and the vectors of its texts as of now."""
        with self._lock:
            stores = [store for _, store in self._embeddings.values()]

        return self.size * MEMORY_FACTOR + sum(store.nbytes for store in stores)


def _decode(
    data: Mapping[str, bytes], folder: bool, limits: Limits
) -> tuple[Source, Casebase[FileKey, Any], int]:
    size = 0

    for name, content in data.items():
        size += decoded_size(name, content)
        limits.check_bytes(size)

    source, decoded = load_detected(data, folder=folder, limits=limits)

    if isinstance(decoded, Polars):
        size = max(size, int(decoded.df.estimated_size()))

    return source, decoded, size


def load(
    files: Files,
    *,
    folder: bool = False,
    limits: Limits = Limits(),
    embedder: str | None = None,
    cache: CaseBaseCache | None = None,
    key: Hashable | None = None,
    executor: Executor | None = None,
) -> Loaded[Any]:
    """Loads the files and infers a configuration, or takes the case base that the cache holds for the key, which the limits bound as well.

    A host that needs the cases builds its system from the result with `cbrkit.system.System.from_loaded`.

    Args:
        files: The content of the files, or a function that reads them on a cache miss.
        folder: Whether the files are the members of a folder case base.
        limits: Bounds on the decoded size of the files and the number of cases, see `cbrkit.limits.Limits`.
        embedder: Name of the embedder that the inferred configuration compares long texts with.
        cache: Keeps loaded case bases.
        key: What identifies the content of the files in the cache, such as a path with the stats of the files.
            Without it nothing is cached.
        executor: Decodes an xlsx file on a cache miss. Use a memory-limited process for untrusted workbooks.
            Other formats and configuration inference run in the caller.

    Raises:
        cbrkit.errors.Refused: If the files are no case base or exceed the limits.

    Examples:
        >>> loaded = load({"cars.json": b'[{"price": 1.0}, {"price": 2.0}]'})
        >>> len(loaded.cases), loaded.size
        (2, 32)
    """
    cached = (key, folder, embedder)

    if cache is not None and key is not None and (kept := cache.get(cached)):
        limits.check_bytes(kept.size)
        limits.check_cases(len(kept.cases))

        return kept

    data = files if isinstance(files, Mapping) else files()

    if executor is not None and not folder and any(
        PurePath(name).suffix.lower() == ".xlsx" for name in data
    ):
        limits.check_bytes(sum(map(len, data.values())))
        source, decoded, size = executor.submit(
            _decode, dict(data), folder, limits
        ).result()
    else:
        source, decoded, size = _decode(data, folder, limits)

    cases = frozendict(decoded)
    config = infer(cases, source, embedder=embedder)
    loaded = Loaded(
        config=config,
        cases=cases,
        size=size,
    )

    if cache is not None and key is not None:
        cache.put(cached, loaded)

    return loaded


@dataclass(slots=True)
class CaseBaseCache:
    """The most recently used loaded case bases, which a host shares between its requests.

    A case base weighs the size of its decoded files times an estimate of their size in memory plus the vectors of its texts,
    as of the moment that a case base is kept and whenever its vectors grow,
    and the least recently used ones are dropped beyond `max_bytes` or `max_entries`,
    while one heavier than `max_bytes` is not kept.
    It is safe to share between threads.

    Args:
        max_bytes: Most bytes the kept case bases are estimated to weigh in memory together.
        max_entries: Most case bases kept.

    Examples:
        >>> cache = CaseBaseCache(max_entries=1)
        >>> first = load({"a.json": b'[{"a": 1}]'}, cache=cache, key="a")
        >>> load({"a.json": b"changed"}, cache=cache, key="a") is first
        True
    """

    max_bytes: int = 256 * 1024 * 1024
    max_entries: int = 8
    _entries: OrderedDict[Hashable, Loaded[Any]] = field(
        default_factory=OrderedDict, init=False, repr=False
    )
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def get(self, key: Hashable) -> Loaded[Any] | None:
        """The case base kept for a key, which is then the most recently used."""
        with self._lock:
            loaded = self._entries.get(key)

            if loaded is not None:
                self._entries.move_to_end(key)

        return loaded

    def put(self, key: Hashable, loaded: Loaded[Any]) -> None:
        """Keeps a case base for a key, unless it weighs more than the whole cache, and trims the cache as it grows."""
        if loaded.weight > self.max_bytes:
            return

        loaded.on_grow = self.trim

        with self._lock:
            self._entries[key] = loaded
            self._entries.move_to_end(key)

        self.trim()

    def trim(self) -> None:
        """Drops the least recently used case bases while the cache exceeds its budget."""
        with self._lock:
            while len(self._entries) > self.max_entries or (
                sum(entry.weight for entry in self._entries.values()) > self.max_bytes
            ):
                self._entries.popitem(last=False)
