"""Storage backends for indexable retrieval.

Each storage implements `cbrkit.typing.Index` asynchronously, since it does I/O.
A storage declares the type of its keys, `int`, `str`, or `UUID`, as `key_type`, which the interfaces that parse keys from text validate against.
A storage is configuration, it does no I/O until it is used,
and the host opens and closes the resources it takes:
the SQL storages `Pgvector` and `SQLiteVec` take an SQLAlchemy `AsyncEngine`,
and `Zvec` takes a `ZvecHandle` that opens the collection at its path on first use and keeps it open until `aclose`.
`SQLiteVec.open` and `ZvecHandle` are async context managers that own such a resource,
and an engine of the host loads the extension of `SQLiteVec` with `enable_sqlite_vec`.
That resource is the only positional argument, the others are keywords,
and the storages share their defaults, such as the table `"cases"` with the columns `"key"` and `"value"`.
The SQL storages create the schema objects that cbrkit owns with `create`,
and `reconcile` fits their search index to its declaration and rebuilds it from the stored rows once its fingerprint changed, such as after the embedder.
Their required `scope` restricts them to the rows matching an expression, so one table backs many storages, such as one per user,
and only an indexer that writes every scope's rows holds one of `Unscoped.TABLE`.
For a host table, `reader(scope=...)` hands out only scoped lookups and retrieval.
`writer(scope=...)` adds scoped mutations, and `narrow` intersects a grant with another predicate.
Storages with a search index are searched by their retrievers, such as `PgvectorRetriever(storage=...)`,
so several retrievers with different settings can share one storage,
and such a retriever comes first in a run without a source.
A storage takes its `Dense`, `Sparse` or `Hybrid` `index`, which a retriever runs as its search by default.
Any storage is also the source of a run, `cbrkit.cycle.run_query(storage, query, ...)` reads its current cases once,
for instance those that `InMemory` keeps in memory.
Every one of them stores the changes of `cbrkit.retain.Retainer` and `cbrkit.maintain.Maintainer` with `cbrkit.model.replan`,
and `put_index` replaces all cases of a storage by writing the difference.
The helpers that plan a `cbrkit.typing.Patch` (`footprint` of the cases it reads, `plan_patch` with its `Writes`, `new_keys`, `retry_conflicts`)
are public, so a storage of your own reuses them,
and so is `SnapshotIndex`, the base of a storage that reads all its cases from `get_index`.

The value type `V` follows the schema source,
and the embeddable text is named by `value_column`:
- Plain text (`V = str`, the default without a `model`) is stored under the text column and read back as a string.
  The SQL storages keep it in a table they build or in a `table` of the host,
  whose other columns keep their defaults on writes and may be tested by the `scope`.
- A typed model is given as `model`, a dataclass or Pydantic model for `Zvec`,
  or a SQLAlchemy mapped class for `Pgvector` and `SQLiteVec` (declare its vector column
  with `PGVECTOR` or `HALFVEC`), and reads reconstruct model instances.

The retrievers of the storages search by the text column and return `Casebase[K, str]`,
so a retrieve and retain round trip lines up only for plain text.
For typed values, retrieve from `get_index()` with a value-based retriever such as `cbrkit.retrieve.Retriever`,
or read the full rows of the hits by key with `get_cases`.

Example:
    >>> import asyncio
    >>> import tempfile
    >>> import cbrkit
    >>> async def main() -> tuple[str, ...]:
    ...     async with cbrkit.indexable.SQLiteVec[str, str].open(
    ...         f"{tempfile.mkdtemp()}/cases.db",
    ...         key_type=str,
    ...         value_column="text",
    ...         index=cbrkit.indexable.Sparse(),
    ...         scope=cbrkit.indexable.Unscoped.TABLE,
    ...     ) as storage:
    ...         await cbrkit.indexable.put_index(storage, {"a": "hello world", "b": "foo bar"})
    ...         retriever = cbrkit.indexable.SQLiteVecRetriever(storage=storage)
    ...         result = await cbrkit.cycle.run_query(None, "hello", retriever)
    ...         return result.ranking
    >>> asyncio.run(main())
    ('a',)
"""

from typing import TYPE_CHECKING

from .._lazy import EXTRAS
from .._patch import (
    RETRIES,
    NewKeys,
    SnapshotIndex,
    Writes,
    footprint,
    plan_patch,
    put_index,
    retry_conflicts,
)
from .._shared.keys import new_keys

if TYPE_CHECKING:
    from ._memory import InMemory
    from ._pgvector import (
        HALFVEC,
        PGVECTOR,
        TSVECTOR,
        Pgvector,
        PgvectorRetriever,
        tsvector_computed,
    )
    from ._retriever import Dense, Hybrid, Search, Sparse, VectorStorage
    from ._sql import Prepared, SQLReader, SQLWriter, StorageScope, Unscoped
    from ._sqlite_vec import SQLiteVec, SQLiteVecRetriever, enable_sqlite_vec
    from ._zvec import Zvec, ZvecHandle, ZvecRetriever

__all__ = [
    "HALFVEC",
    "PGVECTOR",
    "RETRIES",
    "TSVECTOR",
    "Dense",
    "Hybrid",
    "InMemory",
    "NewKeys",
    "Pgvector",
    "PgvectorRetriever",
    "Prepared",
    "SQLReader",
    "SQLWriter",
    "SQLiteVec",
    "SQLiteVecRetriever",
    "Search",
    "SnapshotIndex",
    "Sparse",
    "StorageScope",
    "Unscoped",
    "VectorStorage",
    "Writes",
    "Zvec",
    "ZvecHandle",
    "ZvecRetriever",
    "enable_sqlite_vec",
    "footprint",
    "new_keys",
    "plan_patch",
    "put_index",
    "retry_conflicts",
    "tsvector_computed",
]

if not TYPE_CHECKING:
    __getattr__ = EXTRAS.lazy(
        __name__,
        {
            "InMemory": "._memory",
            "HALFVEC": "._pgvector",
            "PGVECTOR": "._pgvector",
            "TSVECTOR": "._pgvector",
            "Pgvector": "._pgvector",
            "PgvectorRetriever": "._pgvector",
            "tsvector_computed": "._pgvector",
            "Dense": "._retriever",
            "Hybrid": "._retriever",
            "Search": "._retriever",
            "Sparse": "._retriever",
            "VectorStorage": "._retriever",
            "Prepared": "._sql",
            "SQLReader": "._sql",
            "SQLWriter": "._sql",
            "StorageScope": "._sql",
            "Unscoped": "._sql",
            "SQLiteVec": "._sqlite_vec",
            "SQLiteVecRetriever": "._sqlite_vec",
            "enable_sqlite_vec": "._sqlite_vec",
            "Zvec": "._zvec",
            "ZvecHandle": "._zvec",
            "ZvecRetriever": "._zvec",
        },
    )
