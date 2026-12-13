"""Case retrieval with similarity-based, sparse, and embedding-based methods.

This module provides the retrievers, which `cbrkit.cycle` applies to queries.
The retrievers that a specification can hold serialize by their `kind` as members of the family `RETRIEVERS`,
and `Fuse` and `Blend` nest them.
The rerankers and storage retrievers hold callables or connections, so they are built in Python.
Retrievers compute similarity scores between a query and cases in a casebase,
then return ranked results.
Multiple retrievers can be composed sequentially (MAC/FAC pattern) or combined
in parallel with score aggregation or rank fusion.

Building Retrievers:
- `Retriever`: Creates a retriever from a similarity function.
  Flattens all batches into pairwise comparisons and optionally parallelizes
  the similarity computations within batches.
- `Semantic`: Retrieves by the similarity of embeddings, embedding every case once per call.
- `BM25`: Retrieves by BM25 text relevance (requires `bm25` extra).
- `fuse`: Merges several rankings of hits into one by reciprocal rank fusion,
  for instance the results of several queries.

Wrappers:
- `Blend`: Merges results from multiple retrievers using an aggregator.
- `Fuse`: Merges the rankings of multiple retrievers by reciprocal rank fusion.
- `Distribute`: Parallelizes retrieval across batches by calling the wrapped
  retriever separately for each (casebase, query) pair.
- `Transpose`: Transforms cases/queries before retrieval.

The wrappers are asynchronous like every function of the cycle and await the functions they wrap.

Grouped Retrieval (scoring a relation over several cases at once, e.g. whether a
query lies between a pair of cases):
- `as_groups`: Views a casebase as single-case groups, the entry point.
- `Group`: Combines those cases into wider groups inside a retriever
  chain, so a cheap retriever can narrow down the cases before the expansion.

Queries are single-case groups too.
A `value_getter` of `cbrkit.sim.AttributeValue` that reads an attribute from every case of a group
compares the tuple of values of a group with the query value per attribute,
`cbrkit.sim.collections.IsolatedMapping` compares a query with the closest group member,
and a `cbrkit.sim.Transpose` that unwraps the single case of a group runs a classical measure on single-case groups,
for instance in a first retriever that narrows down the cases before `Group` expands them.
Relations such as betweenness or analogical proportions are domain-specific measures of a group.
Later phases treat a group as an ordinary case, and tuple keys need a conversion before JSON serialization.

`Blend` aggregates similarities and thus assumes them comparable,
while `Fuse` and `fuse` merge rankings, for instance of a dense and a sparse retriever or of several phrasings of one question.
`Retriever` runs chunks of pairs in worker threads, such as on free-threaded Python,
or on a `concurrent.futures.Executor` that the caller owns, such as a `ProcessPoolExecutor` or an `InterpreterPoolExecutor`,
and `Distribute` runs every (casebase, query) batch of a wrapped retriever as a task of its own.

Every ranking function, such as `Retriever`, `Semantic`, `BM25`, `Blend`, `Fuse`, the rerankers,
the storage retrievers, `cbrkit.reuse.Reuser` and `cbrkit.revise.Reviser`,
is a `Ranking` that keeps the best cases by its `limit` and `min_similarity`, after normalizing them if `normalize_scores` is set.

Storage Retrieval:
- The storages of `cbrkit.indexable` (pgvector, sqlite-vec, zvec) are searched
  by their own retrievers, such as `cbrkit.indexable.PgvectorRetriever(storage=...)`.

Re-ranking (`cbrkit.retrieve.rerank`, chain after a retriever):
- `rerank.CrossEncoder`: sentence-transformers cross-encoder (requires `transformers` extra).
- `rerank.HTTP`: HTTP `/rerank` endpoint, e.g. vLLM (requires `http` extra).

Example:
    >>> from cbrkit.cycle import run_query_sync
    >>> from cbrkit.sim.generic import Equality
    >>> retriever = Retriever(measure=Equality(), limit=1)
    >>> result = run_query_sync({"a": "hello", "b": "world"}, "hello", retriever)
    >>> result.ranking[0]
    'a'
"""

from .._phase import Ranking
from ..schema import Family
from . import fusion, rerank, wrappers
from ._bm25 import BM25
from ._embedding import Semantic
from ._nested import NestedRetriever
from ._retriever import Retriever
from .fusion import Fuse, fuse
from .wrappers import (
    Blend,
    Distribute,
    Group,
    GroupCasebase,
    Transpose,
    as_groups,
)

RETRIEVERS = Family("retrieval", (Retriever, Semantic, BM25, Fuse, Blend))
"""The retrievers that a specification holds, which serialize by their kind."""

__all__ = [
    "BM25",
    "RETRIEVERS",
    "Blend",
    "Distribute",
    "Fuse",
    "Group",
    "GroupCasebase",
    "NestedRetriever",
    "Ranking",
    "Retriever",
    "Semantic",
    "Transpose",
    "as_groups",
    "fuse",
    "fusion",
    "rerank",
    "wrappers",
]
