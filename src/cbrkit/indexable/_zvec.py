"""zvec storage backend."""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from itertools import batched
from pathlib import Path
from threading import Lock
from types import NoneType, UnionType
from typing import Any, Self, get_args, get_origin, get_type_hints, override
from uuid import UUID

import anyio.to_thread
import numpy as np
import zvec as zv
from pydantic import TypeAdapter

from .._patch import footprint, merge_patch, plan_patch
from .._shared.keys import new_keys
from .._shared.models import derive
from .._util import identity
from ..helpers import dist2sim
from ..sim.embed.metrics import Cosine, Dot, Euclidean
from ..typing import (
    Casebase,
    EmbeddingFunc,
    NumpyArray,
    Patch,
    SimMap,
)
from ._common import RowCodec, VectorMetric, model_columns
from ._retriever import (
    Dense,
    Keys,
    Ranked,
    Search,
    VectorStorageRetriever,
    check_embedder,
    dense_embedder,
    embed_texts,
    has_sparse,
)

_BATCH = 1024
"""Most documents that zvec writes in one call."""

_METRICS: Mapping[
    type[VectorMetric], tuple[zv.MetricType, Callable[[float], float]]
] = {
    Cosine: (zv.MetricType.COSINE, dist2sim),
    # the score of the inner product is the product itself
    Dot: (zv.MetricType.IP, identity),
    Euclidean: (zv.MetricType.L2, dist2sim),
}


_FIELD_TYPES: Mapping[type, zv.DataType] = {
    bool: zv.DataType.BOOL,
    int: zv.DataType.INT64,
    float: zv.DataType.DOUBLE,
    str: zv.DataType.STRING,
}


def _field_type(annotation: Any) -> zv.DataType:
    """The zvec type of a field annotated as a scalar, optionally `None`, and `STRING` for any other annotation."""
    kinds = (
        [kind for kind in get_args(annotation) if kind is not NoneType]
        if get_origin(annotation) is UnionType
        else [annotation]
    )

    return (
        _FIELD_TYPES.get(kinds[0], zv.DataType.STRING)
        if len(kinds) == 1
        else zv.DataType.STRING
    )


def _score(doc: zv.Doc) -> float:
    """The score of a hit, which every search of zvec returns."""
    if doc.score is None:
        raise ValueError(f"zvec returned no score for the document {doc.id!r}")

    return doc.score


def _text(doc: zv.Doc, field: str) -> str:
    """The text of a field that a search returns of a document."""
    text = doc.field(field)

    if not isinstance(text, str):
        raise TypeError(
            f"zvec returned no text in {field!r} for the document {doc.id!r}"
        )

    return text


@dataclass(slots=True, eq=False)
class ZvecHandle:
    """The zvec collection at a path, opened on first use, and the lock of its operations.

    zvec locks a collection for one open handle per process, so a path has one handle,
    which every `Zvec` storage of the collection shares.
    The host owns it, as an async context manager that closes the collection on exit,
    and the handle does no I/O until it is used.

    Args:
        path: Directory path of the zvec collection.

    Examples:
        >>> import asyncio, tempfile
        >>> async def main() -> str:
        ...     async with ZvecHandle(Path(tempfile.mkdtemp()) / "cases") as handle:
        ...         return await handle.use(lambda _: "open", lambda: "missing")
        >>> asyncio.run(main())
        'missing'
    """

    path: Path
    collection: zv.Collection | None = field(default=None, init=False, repr=False)
    lock: Lock = field(default_factory=Lock, init=False, repr=False)

    async def use[T](
        self, op: Callable[[zv.Collection], T], empty: Callable[[], T]
    ) -> T:
        """Run a blocking operation on the collection in a worker thread, under the lock of the handle.

        The collection is opened first if it exists, and `empty` runs instead of the operation if it does not exist,
        which may create it, see `create`.
        """

        def run() -> T:
            with self.lock:
                if self.collection is None and self.path.exists():
                    self.collection = zv.open(str(self.path))

                return empty() if self.collection is None else op(self.collection)

        return await anyio.to_thread.run_sync(run)

    def create(
        self, schema: zv.CollectionSchema, setup: Callable[[zv.Collection], None]
    ) -> zv.Collection:
        """Create and open the collection and set it up, for the `empty` operation of `use`, which holds the lock."""
        collection = zv.create_and_open(str(self.path), schema)
        setup(collection)
        self.collection = collection

        return collection

    async def aclose(self) -> None:
        """Close the open collection, which the next operation opens again."""

        def run() -> None:
            with self.lock:
                if self.collection is not None:
                    self.collection.close()
                    self.collection = None

        await anyio.to_thread.run_sync(run)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


@dataclass(slots=True, frozen=True)
class Zvec[K: str | UUID, V = str]:
    """Zvec storage backend.

    Stores the cases in an embedded zvec collection on disk.  Supports dense
    (vector), sparse (full-text search), and hybrid index types which
    control what data is stored and what indices are built.  The
    `"sparse"` and `"hybrid"` types attach a native full-text-search
    (FTS) index to `value_column`, so lexical retrieval needs
    no sparse embedding model, only the text itself.

    zvec locks a collection for one open handle per process,
    so the storage runs every operation on the `ZvecHandle` of its collection in a worker thread under its lock,
    which opens the collection on first use and does no I/O until then.
    The first write creates the collection with a schema inferred from its cases.
    Storages of one path share its handle, and the host closes the handle to release the collection.

    Warning:
        Persisted dense vectors are tied to the `embedder` used when they were written.
        Reopening a collection backed by a different embedding
        model silently returns wrong results when the new model
        has the same dimension, and raises when it does not,
        since `cbrkit.indexable.put_index` only re-embeds entries whose text changed.
        Drop the collection (or use a fresh `path`) when changing models.

    Args:
        handle: The collection, see `ZvecHandle`.
        key_type: The type of the keys, `str` or `UUID`, which a zvec id stores as text and which decides the keys of added cases.
        table_name: Name of the collection in its schema.
        index: Determines what data is stored and which
            indices are created, and the search that its retrievers run by default.
            `Dense` stores dense embeddings, `Sparse` builds an FTS index on
            `value_column`, `Hybrid` does both.
        embedder: Dense embedding function, required for a `Dense` and `Hybrid` index.
        metric: Distance metric for dense vector search.
        value_column: Field holding the embeddable and full-text text.
            With the default `V = str` the casebase value is this
            field, with a `model` it names the model field to embed and index.
        vector_column: Name for the dense vector field.
        fts_tokenizer: Tokenizer used by the FTS index (e.g.
            `"standard"`, or `"jieba"` for Chinese).
        fts_filters: Token filters applied after tokenization (e.g.
            `("lowercase",)`).
        model: A dataclass or pydantic `pydantic.BaseModel`
            describing documents richer than plain text.  When set, `V` is
            the model type: every field becomes a stored scalar field,
            `value_column` names the embeddable field, and reads
            reconstruct model instances.

    Examples:
        >>> import asyncio, tempfile
        >>> from cbrkit.indexable import Sparse, put_index
        >>> async def main() -> list[tuple[str, str]]:
        ...     async with ZvecHandle(Path(tempfile.mkdtemp()) / "cases") as handle:
        ...         storage = Zvec[str, str](handle, key_type=str, index=Sparse())
        ...         await put_index(storage, {"a": "hello world", "b": "foo bar"})
        ...         return sorted((await storage.get_index()).items())
        >>> asyncio.run(main())
        [('a', 'hello world'), ('b', 'foo bar')]
    """

    handle: ZvecHandle
    _: KW_ONLY
    key_type: type[K]
    table_name: str = "cases"
    index: Search = field(default_factory=Dense)
    embedder: EmbeddingFunc[str, NumpyArray] | None = None
    metric: VectorMetric = field(default_factory=Cosine)
    value_column: str = "value"
    vector_column: str = "vector"
    fts_tokenizer: str = "standard"
    fts_filters: tuple[str, ...] = ("lowercase",)
    model: type[V] | None = None
    _keys: TypeAdapter[K] = field(init=False, repr=False, compare=False)
    _codec: RowCodec[V] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.key_type not in (str, UUID):
            raise ValueError(
                f"key_type must be str or UUID, not {self.key_type!r}, since a zvec id is text"
            )

        check_embedder(self.index, self.embedder)
        derive(
            self,
            _keys=TypeAdapter(self.key_type),
            _codec=RowCodec.build(
                model=self.model,
                columns=(self.value_column,)
                if self.model is None
                else model_columns(self.model),
            ),
        )

    def parse_key(self, id: str) -> K:
        """The key of a zvec id."""
        return self._keys.validate_python(id)

    def _fields(self) -> list[zv.FieldSchema]:
        """The text field and a nullable field for every other column of the model, typed by its annotation."""
        hints = get_type_hints(self.model) if self.model is not None else {}

        return [
            zv.FieldSchema(self.value_column, zv.DataType.STRING),
            *(
                zv.FieldSchema(name, _field_type(hints[name]), nullable=True)
                for name in self._codec.columns
                if name != self.value_column
            ),
        ]

    def _setup_indices(self, collection: zv.Collection) -> None:
        """Attach the FTS index to `value_column` for sparse/hybrid types."""
        if has_sparse(self.index):
            collection.create_index(
                self.value_column,
                zv.FtsIndexParam(
                    tokenizer_name=self.fts_tokenizer,
                    filters=list(self.fts_filters),
                ),
            )

    async def _build_docs(
        self, data: Casebase[K, V]
    ) -> tuple[list[zv.Doc], zv.CollectionSchema]:
        """Build the documents of `data` and the schema of a collection holding them."""
        payloads = [self._codec.encode(value) for value in data.values()]
        vectors: list[dict[str, Any]] = [{} for _ in payloads]
        vector_schemas: list[zv.VectorSchema] = []

        if (embedder := dense_embedder(self.index, self.embedder)) is not None:
            metric, _ = _METRICS[type(self.metric)]
            texts = [payload[self.value_column] for payload in payloads]
            embeddings = await embed_texts(embedder, texts)

            for doc_vectors, embedding in zip(vectors, embeddings, strict=True):
                doc_vectors[self.vector_column] = embedding.tolist()

            vector_schemas.append(
                zv.VectorSchema(
                    self.vector_column,
                    zv.DataType.VECTOR_FP32,
                    len(embeddings[0]),
                    index_param=zv.HnswIndexParam(metric_type=metric),
                )
            )

        docs = [
            zv.Doc(id=str(key), vectors=doc_vectors, fields=payload)
            for key, payload, doc_vectors in zip(data, payloads, vectors, strict=True)
        ]
        schema = zv.CollectionSchema(
            self.table_name, fields=self._fields(), vectors=vector_schemas
        )

        return docs, schema

    def _decode(self, doc: zv.Doc) -> V:
        columns = self._codec.columns

        return self._codec.decode(
            {c: doc.field(c) for c in columns if doc.has_field(c)}
        )

    def _read(self, collection: zv.Collection) -> dict[K, V]:
        """Read every document of the collection."""
        with collection.iter_docs(
            output_fields=list(self._codec.columns), include_vector=False
        ) as docs:
            return {self.parse_key(doc.id): self._decode(doc) for doc in docs}

    async def get_index(self) -> Casebase[K, V]:
        """Return the cases of the collection."""
        return await self.handle.use(self._read, dict)

    async def get_keys(self) -> list[K]:
        """Return the keys of the cases of the collection."""

        def keys(collection: zv.Collection) -> list[K]:
            with collection.iter_docs(output_fields=[], include_vector=False) as docs:
                return [self.parse_key(doc.id) for doc in docs]

        return await self.handle.use(keys, list)

    def _fetch(self, collection: zv.Collection, keys: Collection[K]) -> dict[K, V]:
        """Read the cases of the keys."""
        cases: dict[K, V] = {}

        for chunk in batched((str(key) for key in keys), _BATCH):
            docs = collection.fetch(
                list(chunk),
                output_fields=list(self._codec.columns),
                include_vector=False,
            )
            cases |= {self.parse_key(id): self._decode(doc) for id, doc in docs.items()}

        return cases

    async def get_cases(self, keys: Collection[K], /) -> Casebase[K, V]:
        """Return the cases of the keys, leaving out the keys that hold no case."""
        return await self.handle.use(
            lambda collection: self._fetch(collection, keys), dict
        )

    async def patch_index(self, patch: Patch[K, V], /) -> Sequence[K]:
        """Apply inserts, replacements, deletes, and additions under new UUIDv7 keys, as strings for `str` keys.

        The documents are embedded before the mutation, which then runs under the lock of the storage
        and checks the cases that it needs before it creates the collection or changes a document.
        Since zvec has no transactions, a failure while it writes can leave the changes of earlier batches in place.
        """
        if patch.empty and patch.expected is None:
            return []

        written, _ = merge_patch(patch)
        keys = new_keys(self.key_type, (), len(patch.add))
        written |= dict(zip(keys, patch.add, strict=True))

        docs, schema = await self._build_docs(written) if written else ([], None)
        needed = footprint(patch)

        def apply(collection: zv.Collection, deleted: Collection[K] = ()) -> None:
            for chunk in batched((str(key) for key in deleted), _BATCH):
                collection.delete(list(chunk))

            for chunk in batched(docs, _BATCH):
                collection.upsert(list(chunk))

            # builds the pending writes into the vector and FTS indices
            collection.optimize()

        def write(collection: zv.Collection) -> None:
            stored = (
                self._read(collection)
                if needed is None
                else self._fetch(collection, needed)
            )
            writes = plan_patch(stored, patch, lambda *_: keys)

            if not patch.empty:
                apply(collection, writes.deleted)

        def create() -> None:
            _ = plan_patch({}, patch, lambda *_: keys)

            if schema is not None:
                apply(self.handle.create(schema, self._setup_indices))

        await self.handle.use(write, create)

        return keys


@dataclass(slots=True, frozen=True, kw_only=True)
class ZvecRetriever[K: str | UUID](VectorStorageRetriever[K, Zvec[K, Any]]):
    """Search of a `Zvec` storage.

    Several retrievers can share one storage to search it with different settings.
    Sparse search uses the native full-text search over `value_column`,
    and hybrid search fuses both by weighted reciprocal rank fusion.

    Args:
        where: Filter expression applied to every search, which may constrain scalar fields other than `value_column`.
    """

    where: str | None = None

    async def _run(
        self,
        queries: Sequence[str],
        keys: Keys[K],
        build: Callable[[str, NumpyArray | None], zv.Query],
        score: Callable[[float], float],
        embed: bool,
    ) -> Ranked[K]:
        """Run one zvec query per query text in one operation of the storage."""
        vectors = await self._embed(queries) if embed else [None] * len(queries)
        vc = self.storage.value_column
        parse = self.storage.parse_key

        def run(collection: zv.Collection) -> Ranked[K]:
            count = collection.stats.doc_count
            # zvec needs a finite and positive topk
            topk = max(1, count if self.limit is None else min(self.limit, count))
            results: list[tuple[Casebase[K, str], SimMap[K, float]]] = []

            for query, vector, scope in zip(queries, vectors, keys, strict=True):
                # zvec cannot filter by id, so a restriction to keys searches every document
                docs = collection.query(
                    build(query, vector),
                    topk=topk if scope is None else max(1, count),
                    filter=self.where,
                    output_fields=[vc],
                )

                if scope is not None:
                    docs = [doc for doc in docs if parse(doc.id) in scope][:topk]

                results.append(
                    (
                        {parse(doc.id): _text(doc, vc) for doc in docs},
                        {parse(doc.id): score(_score(doc)) for doc in docs},
                    )
                )

            return results

        return await self.storage.handle.use(run, lambda: [({}, {}) for _ in queries])

    def _dense_query(self, vector: NumpyArray | None) -> zv.Query:
        return zv.Query(self.storage.vector_column, vector=np.asarray(vector))

    def _fts_query(self, text: str) -> zv.Query:
        return zv.Query(self.storage.value_column, fts=zv.Fts(match_string=text))

    @override
    async def _search_dense(self, queries: Sequence[str], keys: Keys[K]) -> Ranked[K]:
        _, score = _METRICS[type(self.storage.metric)]

        return await self._run(
            queries,
            keys,
            lambda _, vector: self._dense_query(vector),
            score,
            embed=True,
        )

    @override
    async def _search_sparse(self, queries: Sequence[str], keys: Keys[K]) -> Ranked[K]:
        # FTS scores are relevance-ordered (higher = better)
        return await self._run(
            queries,
            keys,
            lambda query, _: self._fts_query(query),
            identity,
            embed=False,
        )


__all__ = [
    "Zvec",
    "ZvecHandle",
    "ZvecRetriever",
]
