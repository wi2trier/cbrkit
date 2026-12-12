"""Core embedding combinators: build, cache, concat."""

import operator
import sqlite3
import threading
from abc import ABC, abstractmethod
from collections.abc import (
    Generator,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Literal,
    Protocol,
    Self,
    override,
)

import anyio.to_thread
import numpy as np
from pydantic_core import to_json

from ...aio import gather, run_sync
from ...helpers import BatchFunc, batchify
from ...schema import HostFunction, SerializedAs, serializable
from ...typing import (
    EmbeddingFunc,
    NumpyArray,
    QueryEmbeddingFunc,
    SimFunc,
    SimSeq,
)
from .metrics import VECTOR_METRICS


@dataclass(slots=True, frozen=True, kw_only=True)
class Asymmetric:
    """The input type and prefixes every embedder of queries and documents shares, so local and remote ones are exchangeable.

    An embedder embeds documents, and its `queries`, which `for_queries` returns, embed queries.
    A local model applies its own prompts where a prefix is empty,
    while a remote one sends the texts as they are, since OpenAI-compatible servers apply none.

    Args:
        input_type: Whether the texts are queries or documents.
        query_prefix: Prepended to every query, such as `"query: "` for e5 models
            or `"Instruct: <task>\\nQuery:"` for Qwen3-Embedding models.
        document_prefix: Prepended to every document, such as `"passage: "` for e5 models.
    """

    input_type: Literal["query", "document"] = "document"
    query_prefix: str = ""
    document_prefix: str = ""

    @property
    def prefix(self) -> str:
        """The prefix of the input type."""
        return self.query_prefix if self.input_type == "query" else self.document_prefix

    @property
    def queries(self) -> Self:
        """The embedder of queries, sharing the model of this one."""
        return self if self.input_type == "query" else replace(self, input_type="query")


def for_queries[V, E](embedder: EmbeddingFunc[V, E]) -> EmbeddingFunc[V, E]:
    """The function that embeds queries, which keeps them out of the store if `embedder` is an `EmbeddingCache`.

    Args:
        embedder: Embeds the queries, possibly an `EmbeddingCache` or an `Embedder` bound to one.
    """
    return embedder.queries if isinstance(embedder, QueryEmbeddingFunc) else embedder


async def embed_pairs[V, E](
    embedder: EmbeddingFunc[V, E],
    query_embedder: EmbeddingFunc[V, E] | None,
    case_texts: Sequence[V],
    query_texts: Sequence[V],
) -> tuple[Sequence[E], Sequence[E]]:
    """Embed case and query texts, returning their vector sequences.

    The queries are embedded with `for_queries` of `query_embedder`, or of `embedder` if it is None.
    If that is `embedder` itself, one batched call embeds both,
    otherwise the queries are embedded concurrently.
    Every distinct text is embedded only once per function.
    """
    requests = _requests(embedder, query_embedder, case_texts, query_texts)

    return _assign(requests, await _embed(requests), case_texts, query_texts)


def _requests[V, E](
    embedder: EmbeddingFunc[V, E],
    query_embedder: EmbeddingFunc[V, E] | None,
    case_texts: Sequence[V],
    query_texts: Sequence[V],
) -> list[tuple[EmbeddingFunc[V, E], list[V]]]:
    """The functions that embed the cases and the queries, each with its distinct texts, the cases first."""
    queries = for_queries(query_embedder or embedder)

    if queries is embedder:
        return [(embedder, list(dict.fromkeys([*case_texts, *query_texts])))]

    return [
        (embedder, list(dict.fromkeys(case_texts))),
        (queries, list(dict.fromkeys(query_texts))),
    ]


async def _embed[V, E](
    requests: Sequence[tuple[EmbeddingFunc[V, E], Sequence[V]]],
) -> list[Sequence[E]]:
    """The vectors of the `_requests`, embedded concurrently."""
    return await gather(lambda request: request[0](request[1]), requests)


def _assign[V, E](
    requests: Sequence[tuple[EmbeddingFunc[V, E], Sequence[V]]],
    vectors: Sequence[Sequence[E]],
    case_texts: Sequence[V],
    query_texts: Sequence[V],
) -> tuple[Sequence[E], Sequence[E]]:
    """The vectors of the case and query texts, given the vectors of the `_requests`."""
    lookups = [
        dict(zip(texts, embedded, strict=True))
        for (_, texts), embedded in zip(requests, vectors, strict=True)
    ]

    return [lookups[0][text] for text in case_texts], [
        lookups[-1][text] for text in query_texts
    ]


@dataclass(slots=True, frozen=True)
class Embedder[E = Any](HostFunction[EmbeddingFunc[str, E]], EmbeddingFunc[str, E]):
    """Embedding function of the host, serialized by its name only, see `cbrkit.schema.HostFunction`.

    The `embedders` of the providers section of `cbrkit.spec` name the embedding functions.
    It is generic over the embeddings `E` of the bound function, such as `NumpyArray` or `SparseVector`.
    """

    @property
    def queries(self) -> EmbeddingFunc[str, E]:
        """The `for_queries` function of the bound function, itself if that has none."""
        func = self.bound()

        return func.queries if isinstance(func, QueryEmbeddingFunc) else self

    @override
    async def __call__(self, values: Sequence[str], /) -> Sequence[E]:
        return await self.bound()(values)


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Embedding[E](BatchFunc[str, float]):
    """Semantic similarity of the embeddings of two texts.

    Generic over the embedding type `E` of the metric,
    dense (`NumpyArray`) or sparse (`SparseVector`) embeddings.
    The measure is synchronous like every measure, so it waits for the embedder with `cbrkit.aio.run_sync`,
    on the event loop of `cbrkit.cycle.run` inside a run.

    Args:
        embedder: Embeds the texts, and the queries if `query_embedder` is None.
            Any `cbrkit.typing.EmbeddingFunc` in Python and an `Embedder`, its name, when serialized.
        metric: Similarity of two embeddings, such as `Cosine` for dense ones
            or `SparseCosine` for sparse ones.
        query_embedder: Embeds the queries, if they need another model or input type.
    """

    embedder: Annotated[EmbeddingFunc[str, E], SerializedAs(Embedder)]
    metric: Annotated[SimFunc[E, float], VECTOR_METRICS]
    query_embedder: Annotated[EmbeddingFunc[str, E], SerializedAs(Embedder)] | None = (
        None
    )

    @override
    def batch(self, pairs: Sequence[tuple[str, str]], /) -> SimSeq[float]:
        if not pairs:
            return []

        case_texts, query_texts = zip(*pairs, strict=True)
        requests = _requests(
            self.embedder, self.query_embedder, case_texts, query_texts
        )
        vectors = run_sync(_embed(requests))
        case_vecs, query_vecs = _assign(requests, vectors, case_texts, query_texts)

        return batchify(self.metric)(list(zip(case_vecs, query_vecs, strict=True)))


class Keyed(Protocol):
    """Embeddings by text that `dict` accepts, such as a mapping."""

    def keys(self) -> Iterable[str]: ...

    def __getitem__(self, text: str, /) -> NumpyArray: ...


class _Embeddings[E](MutableMapping[str, E], ABC):
    """Embeddings by text of a store that reads many at once, such as in one query."""

    __slots__ = ()

    @abstractmethod
    def get_many(self, texts: Sequence[str], /) -> dict[str, E]:
        """The stored embeddings of the texts, skipping missing ones."""


def _get_many[E](store: Mapping[str, E], texts: Sequence[str]) -> dict[str, E]:
    """The stored embeddings of the texts, skipping missing ones, read at once where the store can."""
    if isinstance(store, _Embeddings):
        return store.get_many(texts)

    return {text: vector for text in texts if (vector := store.get(text)) is not None}


def _quote(identifier: str) -> str:
    """Quotes an SQL identifier, so any table name is safe in a statement."""
    return '"' + identifier.replace('"', '""') + '"'


def _create_table(con: sqlite3.Connection, table: str) -> None:
    """Creates the table unless it exists, so a database that was deleted or is new works, and reads issue no DDL."""
    if con.execute(f"PRAGMA table_info({_quote(table)})").fetchone():
        return

    # the mode persists, so losing the race to switch a new database to it is harmless
    with suppress(sqlite3.OperationalError):
        con.execute("PRAGMA journal_mode=WAL")

    with con:
        con.execute(
            f"CREATE TABLE IF NOT EXISTS {_quote(table)}"
            " (model TEXT NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL,"
            " PRIMARY KEY (model, text)) STRICT"
        )


@dataclass(slots=True, frozen=True)
class SQLiteStore(_Embeddings[NumpyArray]):
    """Embeddings of one model by text in a table of a SQLite database, a persistent store of an `EmbeddingCache`.

    Every access opens the database, which creates the file and the table when they are missing,
    so creating the store does no I/O, and `update` writes many embeddings in one transaction.
    The database is in WAL mode and waits for the locks of other processes, so they can share it.
    Several models can share one table without mixing their vectors,
    but the vectors are keyed by the model identifier only,
    so another model served under the same identifier needs another store or table.

    Args:
        path: Path of the SQLite database.
        model: Identifier of the embedding model.
        table: Table of the database.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> path = Path(tempfile.mkdtemp()) / "cache.sqlite"
        >>> SQLiteStore(path, "model").update({"text": np.ones(2)})
        >>> SQLiteStore(path, "model")["text"].tolist(), len(SQLiteStore(path, "other"))
        ([1.0, 1.0], 0)
    """

    path: Path
    model: str
    table: str = "embeddings"

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path, timeout=30)

        try:
            _create_table(con, self.table)

            with con:
                yield con
        finally:
            con.close()

    def __getitem__(self, text: str) -> NumpyArray:
        with self._connect() as con:
            row = con.execute(
                f"SELECT vector FROM {_quote(self.table)} WHERE model = ? AND text = ?",
                (self.model, text),
            ).fetchone()

        if row is None:
            raise KeyError(text)

        return np.frombuffer(row[0], dtype=np.float64)

    @override
    def get_many(self, texts: Sequence[str], /) -> dict[str, NumpyArray]:
        """Reads the stored embeddings of the given texts in one query, skipping missing ones."""
        with self._connect() as con:
            rows = con.execute(
                f"SELECT text, vector FROM {_quote(self.table)}"
                " WHERE model = ? AND text IN (SELECT value FROM json_each(?))",
                (self.model, to_json(list(texts)).decode()),
            ).fetchall()

        return {text: np.frombuffer(vector, dtype=np.float64) for text, vector in rows}

    def __setitem__(self, text: str, vector: NumpyArray) -> None:
        self.update({text: vector})

    @override
    def update(
        self,
        other: Keyed | Iterable[tuple[str, NumpyArray]] = (),
        /,
        **kwargs: NumpyArray,
    ) -> None:
        """Writes embeddings in one transaction."""
        vectors = dict(other, **kwargs)

        with self._connect() as con:
            con.executemany(
                f"INSERT OR REPLACE INTO {_quote(self.table)} (model, text, vector) VALUES (?, ?, ?)",
                [
                    (self.model, text, np.asarray(vector, dtype=np.float64).tobytes())
                    for text, vector in vectors.items()
                ],
            )

    def __delitem__(self, text: str) -> None:
        with self._connect() as con:
            deleted = con.execute(
                f"DELETE FROM {_quote(self.table)} WHERE model = ? AND text = ?",
                (self.model, text),
            ).rowcount

        if not deleted:
            raise KeyError(text)

    def __iter__(self) -> Iterator[str]:
        with self._connect() as con:
            texts = [
                row[0]
                for row in con.execute(
                    f"SELECT text FROM {_quote(self.table)} WHERE model = ?",
                    (self.model,),
                )
            ]

        return iter(texts)

    def __len__(self) -> int:
        with self._connect() as con:
            return con.execute(
                f"SELECT COUNT(*) FROM {_quote(self.table)} WHERE model = ?",
                (self.model,),
            ).fetchone()[0]


_SCRATCH_LOCK = threading.Lock()
"""Guards the memory of every `Scratch`, whose operations are short, so instances stay picklable."""


@dataclass(slots=True, frozen=True)
class Scratch[E](_Embeddings[E]):
    """Embeddings that read through to a store but write only to a bounded memory, least recently used first out.

    As the store of an `EmbeddingCache`, it keeps new texts, such as queries, out of a persistent store.

    It is safe to share between threads, as the store of an `EmbeddingCache` is read in worker threads.

    Args:
        base: Embeddings by text that are only read, such as a `SQLiteStore`.
        max_size: Most embeddings kept in memory.
        memory: The embeddings written, which instances share, such as those made by `dataclasses.replace`.
    """

    base: Mapping[str, E] = field(repr=False)
    max_size: int = 1024
    memory: dict[str, E] = field(default_factory=dict, repr=False, compare=False)

    def _remembered(self, text: str) -> E:
        """The written embedding of a text, which is then the most recently used, raising a `KeyError` if there is none."""
        with _SCRATCH_LOCK:
            vector = self.memory.pop(text)
            self.memory[text] = vector

        return vector

    @override
    def __getitem__(self, text: str, /) -> E:
        try:
            return self._remembered(text)
        except KeyError:
            return self.base[text]

    @override
    def get_many(self, texts: Sequence[str], /) -> dict[str, E]:
        """Reads the known embeddings of the given texts, the missing ones from the base in one go."""
        known: dict[str, E] = {}

        for text in texts:
            with suppress(KeyError):
                known[text] = self._remembered(text)

        known |= _get_many(self.base, [text for text in texts if text not in known])

        return known

    @override
    def __setitem__(self, text: str, vector: E, /) -> None:
        with _SCRATCH_LOCK:
            self.memory.pop(text, None)
            self.memory[text] = vector

            if len(self.memory) > self.max_size:
                del self.memory[next(iter(self.memory))]

    @override
    def __delitem__(self, text: str, /) -> None:
        with _SCRATCH_LOCK:
            del self.memory[text]

    @override
    def __iter__(self) -> Iterator[str]:
        with _SCRATCH_LOCK:
            return iter(list(self.memory))

    @override
    def __len__(self) -> int:
        return len(self.memory)


@dataclass(slots=True, frozen=True, kw_only=True)
class EmbeddingCache[E](EmbeddingFunc[str, E]):
    """Keeps the embeddings of texts in an explicit store to avoid computing them again.

    Every new text is embedded once and written to the store, so calling the cache prewarms it.
    The `queries` of the cache read the store but keep new texts only in a bounded memory,
    so `for_queries` neither grows a persistent store with queries nor discloses them.
    The store is read and written in a worker thread, since it may be a file such as a `SQLiteStore`.
    It is generic over the embeddings `E` of the store, such as `NumpyArray` or `SparseVector` in a dict.

    Args:
        embedder: Embeds the texts that are not in the store yet.
        store: Embeddings by text, which the caller owns and may share or persist, such as a `SQLiteStore`.
        scratch: The bounded memory that the `queries` keep their new texts in, shared by every call of `queries`.

    Examples:
        >>> import asyncio
        >>> calls = []
        >>> async def embed(texts):
        ...     calls.append(list(texts))
        ...     return [np.full(2, len(text), dtype=np.float64) for text in texts]
        >>> store = {}
        >>> cache = EmbeddingCache(embedder=embed, store=store)
        >>> [vector.tolist() for vector in asyncio.run(cache(["a", "bb", "a"]))]
        [[1.0, 1.0], [2.0, 2.0], [1.0, 1.0]]
        >>> _ = asyncio.run(cache(["bb"]))
        >>> _ = asyncio.run(for_queries(cache)(["bb", "q", "q"]))
        >>> _ = asyncio.run(for_queries(cache)(["q"]))
        >>> calls, list(store)
        ([['a', 'bb'], ['q']], ['a', 'bb'])
    """

    embedder: EmbeddingFunc[str, E]
    store: MutableMapping[str, E] = field(repr=False, compare=False)
    scratch: Scratch[E] = field(
        default_factory=lambda: Scratch({}), repr=False, compare=False
    )

    @property
    def queries(self) -> EmbeddingFunc[str, E]:
        """The cache of the queries, which keeps them in memory beside the store."""
        queries = for_queries(self.embedder)

        # Queries embedded otherwise than documents never read their vectors.
        base = self.store if queries is self.embedder else {}

        return EmbeddingCache(embedder=queries, store=replace(self.scratch, base=base))

    @override
    async def __call__(self, values: Sequence[str], /) -> Sequence[E]:
        unique = list(dict.fromkeys(values))
        known = await anyio.to_thread.run_sync(self._lookup, unique)
        missing = [text for text in unique if text not in known]

        if missing:
            vectors = dict(zip(missing, await self.embedder(missing), strict=True))
            known |= vectors
            await anyio.to_thread.run_sync(self.store.update, vectors)

        return [known[text] for text in values]

    def _lookup(self, texts: Sequence[str]) -> dict[str, E]:
        if not texts:
            return {}

        return _get_many(self.store, texts)


@dataclass(slots=True, frozen=True, kw_only=True)
class Concat[V](EmbeddingFunc[V, NumpyArray]):
    """Concatenated embeddings of multiple models, which embed concurrently.

    Args:
        embedders: Embedding functions whose vectors are concatenated in order.
    """

    embedders: Sequence[EmbeddingFunc[V, NumpyArray]]

    @property
    def queries(self) -> Concat[V]:
        """The concatenation of the `for_queries` of every embedder, itself if none embeds queries otherwise."""
        embedders = [for_queries(embedder) for embedder in self.embedders]

        if all(map(operator.is_, embedders, self.embedders)):
            return self

        return Concat(embedders=embedders)

    @override
    async def __call__(self, values: Sequence[V], /) -> Sequence[NumpyArray]:
        nested_vecs = await gather(lambda func: func(values), self.embedders)

        return [np.concatenate(vecs, axis=0) for vecs in zip(*nested_vecs, strict=True)]


__all__ = [
    "Asymmetric",
    "Concat",
    "Embedder",
    "Embedding",
    "EmbeddingCache",
    "Keyed",
    "SQLiteStore",
    "Scratch",
    "embed_pairs",
    "for_queries",
]
