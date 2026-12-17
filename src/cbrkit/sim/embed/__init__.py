"""Embedding-based similarity: metrics, builder, cache, and providers.

`Embedding` compares two texts by the vectors of an `Embedder` with a metric such as `Cosine`,
where the `Embedder` names an embedding function, the one it is bound to in Python or by `cbrkit.spec.bind`,
and `EmbeddingCache` keeps the vectors of an embedding function in a store the caller owns,
a dict in memory or a `SQLiteStore` on disk, which needs the `sql` extra.
Local embedding functions are `SentenceTransformers`, `SparseEncoder` and `BM25Encoder`,
and `PydanticAI` reaches every remote provider that Pydantic AI supports, with the `pydantic-ai` extra.
The embedders of queries and documents share the fields of `Asymmetric`, so a local and a remote one are exchangeable,
and `for_queries` returns the embedder of queries of any of them.
A specification names its embedders, which `cbrkit.spec.bind` binds, so it holds no provider settings.
Embedding functions (`cbrkit.typing.EmbeddingFunc`) are asynchronous,
those of local models load their weights on the first call and encode in a worker thread,
and the synchronous `Embedding` measure waits for any of them with `cbrkit.aio.run_sync`.

Example:
    >>> from pathlib import Path
    >>> embedder = EmbeddingCache(embedder=SentenceTransformers("all-MiniLM-L6-v2"), store={})  # doctest: +SKIP
    >>> persistent = EmbeddingCache(  # doctest: +SKIP
    ...     embedder=SentenceTransformers("all-MiniLM-L6-v2"),
    ...     store=SQLiteStore(Path("embeddings.sqlite3"), "all-MiniLM-L6-v2"),
    ... )
    >>> measure = Embedding(embedder=Embedder("minilm", func=embedder), metric=Cosine())  # doctest: +SKIP
"""

from typing import TYPE_CHECKING

from ..._lazy import EXTRAS
from . import core, metrics
from .core import (
    Asymmetric,
    Concat,
    Embedder,
    Embedding,
    EmbeddingCache,
    InputType,
    Scratch,
    embed_pairs,
    for_queries,
)
from .metrics import (
    Angular,
    Cosine,
    Dot,
    Euclidean,
    Manhattan,
    SparseCosine,
    SparseDot,
)

if TYPE_CHECKING:
    from . import models, providers
    from ._sqlite import SQLiteStore
    from .providers.bm25 import BM25Encoder
    from .providers.pydantic_ai import PydanticAI
    from .providers.sentence_transformers import SentenceTransformers
    from .providers.sparse_encoder import SparseEncoder

__all__ = [
    "Angular",
    "Asymmetric",
    "BM25Encoder",
    "Concat",
    "Cosine",
    "Dot",
    "Embedder",
    "Embedding",
    "EmbeddingCache",
    "Euclidean",
    "InputType",
    "Manhattan",
    "PydanticAI",
    "SQLiteStore",
    "Scratch",
    "SentenceTransformers",
    "SparseCosine",
    "SparseDot",
    "SparseEncoder",
    "core",
    "embed_pairs",
    "for_queries",
    "metrics",
    "models",
    "providers",
]

if not TYPE_CHECKING:
    __getattr__ = EXTRAS.lazy(
        __name__,
        {
            "SQLiteStore": "._sqlite",
            "BM25Encoder": ".providers.bm25",
            "PydanticAI": ".providers.pydantic_ai",
            "SentenceTransformers": ".providers.sentence_transformers",
            "SparseEncoder": ".providers.sparse_encoder",
        },
        submodules=("models", "providers"),
    )
