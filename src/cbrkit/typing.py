"""The contract of cbrkit: the protocols that every part of it plugs into and the records they exchange.

Everything here depends on the standard library, numpy, and the shared infrastructure of `cbrkit._shared` only,
and every protocol can be implemented by a class or function of your own, which then works exactly like a built-in one.
Building blocks depend on these protocols, never on concrete implementations,
how configurations and results serialize is up to `cbrkit.schema` and `cbrkit.model`.
A protocol lives here if a host plausibly implements it to plug in behavior and library code depends on it at runtime.
Capabilities that only the serialized reference configurations of `cbrkit.spec` and `cbrkit.system` probe
live beside them and probe the concrete reference classes, such as `cbrkit.spec.ValueTypedFunc`.

Cases and queries are always of the same type `V`, any value is its own problem and solution,
and `Case` splits a case into a problem and a solution.

- Similarities: `Float` is the bound of every similarity, a float or a `Sim` with details.
- Pairs: `PairFunc` is the shape of every measure and adaptation, a function of a case and a query,
  with `SimFunc` and `AdaptationFunc` as its two uses.
  Optional capabilities that building blocks probe with `isinstance`:
  `BatchPairFunc` scores many pairs at once, `ColumnSimFunc` and `MatrixSimFunc` do so with numpy,
  and `Explainable` breaks a similarity down.
- Aggregation: `PoolingFunc` pools floats and `AggregatorFunc` aggregates the similarities of a case,
  with the capabilities `WeightedPoolingFunc`, `ColumnPoolingFunc`, and `WeightedAggregatorFunc`.
- The cycle: `CbrFunc` is every phase, a function of `Batch`es that returns `Selection`s,
  run on a `CaseSource`.
  A `StorageSearch` can search its own storage.
- Storage: `Index` and `Storage` hold the cases,
  `Patch` is one mutation of a `Storage`,
  and `Add`, `Update`, and `Remove` are the changes with their reasons that planners turn into patches, any of them an `Edit`.
- Effects: `EmbeddingFunc`, `GenerationFunc`, and `RerankFunc` are the models of the host.
  Like `CbrFunc` and the storages, they are asynchronous, implemented with `async def` and awaited by the library,
  while the pure protocols above are synchronous, see `cbrkit.aio`.
- Evaluation: `EvalMetricFunc` scores a ranking and `ScoreMetricFunc` compares scores.
- Data: `Case`, `Casebase`, `SimMap`, `Explanation`, and the other aliases and records.
"""

from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterator,
    Mapping,
    Sequence,
)
from copy import replace
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import (
    Any,
    Literal,
    NamedTuple,
    Protocol,
    SupportsFloat,
    final,
    overload,
    runtime_checkable,
)

import numpy as np
import numpy.typing as npt

from ._shared.changes import Add, Change, Edit, JsonEntry, Remove, Rule, Update

__all__ = [
    "AdaptationFunc",
    "Add",
    "AggregatorFunc",
    "AttributeGetter",
    "Batch",
    "BatchPairFunc",
    "Case",
    "CaseSource",
    "Casebase",
    "CbrFunc",
    "Change",
    "ColumnPoolingFunc",
    "ColumnSimFunc",
    "ConversionFunc",
    "Edit",
    "Effect",
    "EmbeddingFunc",
    "EvalMetricFunc",
    "Explainable",
    "Explanation",
    "FilePath",
    "Float",
    "GenerationFunc",
    "GraphExplanation",
    "Index",
    "JsonEntry",
    "MatrixSimFunc",
    "Number",
    "NumpyArray",
    "PairFunc",
    "Patch",
    "PoolingFunc",
    "QueryEmbeddingFunc",
    "Remove",
    "RerankFunc",
    "Rule",
    "ScoreMetricFunc",
    "Selection",
    "Sim",
    "SimFunc",
    "SimMap",
    "SimSeq",
    "SparseVector",
    "Storage",
    "StorageSearch",
    "Unbounded",
    "Update",
    "WeightedAggregatorFunc",
    "WeightedPoolingFunc",
    "problem",
    "searches_storage",
    "solution",
    "with_solution",
]

type Number = float | int

type NumpyArray = npt.NDArray[np.float64]
"""A numpy array of floats, such as an embedding."""
type SparseVector = dict[int, float]
"""A sparse vector of its nonzero values by dimension, such as a BM25 or SPLADE embedding."""
type FilePath = str | Path
"""A path of a file or folder, as a string or a `pathlib.Path`."""


@dataclass(slots=True, frozen=True, kw_only=True)
class Sim:
    """Similarity value with details, usable wherever a float is expected.

    `float(sim)` returns the value and comparisons with numbers use it,
    while equality also compares the details.
    Subclasses such as `cbrkit.model.AttributeValueSim` add details,
    which results keep through JSON by their kind, see `cbrkit.model.SerializedFloat`.
    `copy.replace(sim, value=...)` rescales a similarity and keeps its details.

    Args:
        value: The similarity.

    Examples:
        >>> sim = Sim(value=0.5)
        >>> float(sim), sim < 0.75, sorted([1.0, sim])
        (0.5, True, [Sim(value=0.5), 1.0])
    """

    value: float

    def __float__(self) -> float:
        return self.value

    def __lt__(self, other: SupportsFloat) -> bool:
        return self.value < float(other)

    def __le__(self, other: SupportsFloat) -> bool:
        return self.value <= float(other)

    def __gt__(self, other: SupportsFloat) -> bool:
        return self.value > float(other)

    def __ge__(self, other: SupportsFloat) -> bool:
        return self.value >= float(other)


type Float = float | Sim
"""A plain or a detailed similarity, the bound of every similarity type.

`float(sim)` gives the number of both.
"""

type Casebase[K, V] = Mapping[K, V]
"""The cases by their keys, split into problem and solution if they are `Case`s."""
type SimMap[K, S: Float = float] = Mapping[K, S]
"""The similarities of the cases by their keys."""
type SimSeq[S: Float = float] = Sequence[S]
"""The similarities of a sequence of pairs, in their order."""
type ConversionFunc[U, V] = Callable[[U], V]
"""Converts a single value from type U to type V."""
type AttributeGetter = Callable[[Any, str], Any]
"""Reads an attribute of a value by its name, raising a `LookupError` if it is missing."""


@dataclass(slots=True, frozen=True, kw_only=True)
class Case[P, R]:
    """A case split into the description of its problem and its solution.

    Cases and queries are always of the same type.
    Any other value is an unsplit case, its own problem and solution, as are the queries of its casebase.
    In a casebase of split cases, a query is a `Case` without a solution,
    and the phases of the cycle compare what fits:
    retrievers and retainers compare problems,
    reusers adapt the case and reuse its solution for the problem of the query,
    revisers assess the whole case for the query,
    and maintainers compare problems and, for the consistency of the cases, solutions.
    Split cases are built by the host,
    while the case base files of `cbrkit.io` and `cbrkit.spec` hold unsplit cases.

    Args:
        problem: Description of the problem.
        solution: The solution of the problem, None for a query.

    Examples:
        >>> from cbrkit.cycle import run_query_sync
        >>> from cbrkit.retrieve import Retriever
        >>> from cbrkit.sim.numbers import Linear
        >>> casebase = {0: Case(problem=10.0, solution="small"), 1: Case(problem=90.0, solution="large")}
        >>> run_query_sync(casebase, Case(problem=80.0), Retriever(measure=Linear(max_distance=100), limit=1)).casebase
        {1: Case(problem=90.0, solution='large')}
    """

    problem: P
    solution: R | None = None


def problem[P, V](case: Case[P, Any] | V, /) -> P | V:
    """The problem of a split case, an unsplit case itself.

    Examples:
        >>> problem(Case(problem="flat tire", solution="patch it")), problem("flat tire")
        ('flat tire', 'flat tire')
    """
    return case.problem if isinstance(case, Case) else case


def solution[R, V](case: Case[Any, R] | V, /) -> R | None | V:
    """The solution of a split case, an unsplit case itself.

    Examples:
        >>> solution(Case(problem="flat tire", solution="patch it")), solution("flat tire")
        ('patch it', 'flat tire')
    """
    return case.solution if isinstance(case, Case) else case


@overload
def with_solution[P, R](case: Case[P, Any], solution: R, /) -> Case[P, R]: ...
@overload
def with_solution[R](case: R, solution: R, /) -> R: ...
def with_solution[P, R](case: Case[P, Any] | R, solution: R, /) -> Case[P, R] | R:
    """A split case with another solution, the solution itself for an unsplit case, such as in an adaptation.

    Examples:
        >>> with_solution(Case(problem="flat tire", solution="patch it"), "replace it"), with_solution("flat", "fixed")
        (Case(problem='flat tire', solution='replace it'), 'fixed')
    """
    return replace(case, solution=solution) if isinstance(case, Case) else solution


class PairFunc[V, R](Protocol):
    """A function of a case and a query, the shape of every measure and adaptation."""

    def __call__(self, case: V, query: V, /) -> R:
        """Computes the result for the case and the query."""
        ...


type SimFunc[V, S: Float = float] = PairFunc[V, S]
"""Computes the similarity of a case to a query."""
type AdaptationFunc[V] = PairFunc[V, V]
"""Adapts a case to match a query."""


@runtime_checkable
class BatchPairFunc[V, R](PairFunc[V, R], Protocol):
    """A pair function that also computes the results of many pairs at once, such as an embedding or a language model.

    It is called with a single pair like any pair function,
    while `cbrkit.helpers.batchify` calls `batch` for many pairs instead of looping.
    Natively batched classes derive from `cbrkit.helpers.BatchFunc` to get the pair call from `batch`.
    """

    def batch(self, pairs: Sequence[tuple[V, V]], /) -> Sequence[R]:
        """Computes the result of every (case, query) pair, in their order."""
        ...


@runtime_checkable
class ColumnSimFunc[V](PairFunc[V, float], Protocol):
    """A similarity function that also scores whole columns of value pairs at once.

    The built-in numeric, date, string and generic measures implement it with numpy or rapidfuzz,
    and `cbrkit.helpers.batchify` calls `columns` instead of the pair function for every pair.
    The pair function stays the reference, `columns` returns the same similarities within float tolerance.
    """

    def columns(
        self,
        cases: Sequence[V],
        queries: Sequence[V],
        /,
    ) -> NumpyArray:
        """Return the similarity of every case to the query at the same position."""
        ...


@runtime_checkable
class MatrixSimFunc(PairFunc[NumpyArray, float], Protocol):
    """A similarity function of vectors that also scores every case against every query at once.

    The dense metrics of `cbrkit.sim.embed` implement it,
    and `cbrkit.retrieve.Semantic` scores a whole case base with it.
    """

    def matrix(
        self,
        cases: NumpyArray,
        queries: NumpyArray,
        /,
    ) -> NumpyArray:
        """Return the similarities of the rows of `cases` (n, d) to the rows of `queries` (m, d) as (n, m)."""
        ...


@dataclass(slots=True, frozen=True, kw_only=True)
class GraphExplanation:
    """Mapping of a graph similarity in the order of the query elements.

    Args:
        exact: Whether the mapping is proven optimal.
        nodes: The mapped query nodes, with the node keys as query and case.
        edges: The mapped query edges, with the edge keys as query and case.
        unmapped_nodes: Keys of the query nodes without a counterpart.
        unmapped_edges: Keys of the query edges without a counterpart.
        node_coverage: Share of query nodes that are mapped.
        edge_coverage: Share of query edges that are mapped.
    """

    exact: bool
    nodes: Sequence[Explanation]
    edges: Sequence[Explanation]
    unmapped_nodes: Sequence[Any]
    unmapped_edges: Sequence[Any]
    node_coverage: float
    edge_coverage: float


@dataclass(slots=True, frozen=True, kw_only=True)
class Explanation:
    """Breakdown of a similarity, by attribute for records and by mapping for graphs.

    Args:
        similarity: The similarity.
        query: The compared query value, or the key of a query node or edge.
        case: The compared case value, or the key of a case node or edge.
        weight: Relative importance within the parent attribute-value similarity.
        contribution: Share of the parent similarity, only defined for mean pooling.
        attributes: Breakdown of an attribute-value similarity by attribute.
        graph: Breakdown of a graph similarity by mapped element.
    """

    similarity: float
    query: Any = None
    case: Any = None
    weight: float | None = None
    contribution: float | None = None
    attributes: Mapping[str, Explanation] = field(default_factory=dict)
    graph: GraphExplanation | None = None


@runtime_checkable
class Explainable[V](Protocol):
    """A measure that breaks its similarities down for user interfaces, see `cbrkit.sim.explain`.

    `cbrkit.sim.AttributeValue`, `cbrkit.sim.Combine`, and the graph measures implement it,
    and the wrappers such as `cbrkit.sim.Transpose` delegate to the measure they wrap.
    """

    def explain(self, case: V, query: V, similarity: Float, /) -> Explanation:
        """Explains the similarity of the case to the query, a flat explanation if the measure did not compute it."""
        ...


class PoolingFunc(Protocol):
    """Pools multiple floats into a single representative value."""

    def __call__(self, values: Sequence[float], /) -> float:
        """Pools the values into one."""
        ...


@runtime_checkable
class WeightedPoolingFunc(PoolingFunc, Protocol):
    """A pooling function with a weighted variant, which `cbrkit.sim.Aggregator` calls with weights.

    Pooling functions without it receive the values multiplied by their weights.
    """

    def weighted(self, values: Sequence[float], weights: Sequence[float], /) -> float:
        """Pool the values with positive weights normalized to a mean of 1.

        Uniform weights give the same result as the unweighted pooling function.
        """
        ...


@runtime_checkable
class ColumnPoolingFunc(WeightedPoolingFunc, Protocol):
    """A weighted pooling function that also pools every row of a matrix at once with numpy."""

    def columns(
        self, values: NumpyArray, weights: NumpyArray, kept: npt.NDArray[np.bool_], /
    ) -> NumpyArray:
        """Pool the kept values of every row with their weights, normalized to a mean of 1 per row.

        Values and weights that are not kept are 0, a row without kept values may give any result.
        """
        ...


class AggregatorFunc[K = str](Protocol):
    """Aggregates the local similarities of a case, by key or by position, to a global one.

    It is the aggregation of `cbrkit.sim.AttributeValue`, `cbrkit.sim.Combine`, and `cbrkit.retrieve.Blend`,
    for instance `cbrkit.sim.Aggregator` with a pooling function and weights.
    """

    def __call__(self, similarities: SimMap[K, Float] | SimSeq[Float], /) -> float:
        """Aggregates the similarities into one."""
        ...


@runtime_checkable
class WeightedAggregatorFunc[K = str](AggregatorFunc[K], Protocol):
    """An aggregator that weights its similarities and may split its result into their shares, which `cbrkit.sim.explain` shows."""

    def weight(self, key: K, /) -> float:
        """The weight of the similarity of a key."""
        ...

    def contributions(self, similarities: SimMap[K, Float], /) -> Mapping[K, float]:
        """The share that every similarity has in the aggregated result, empty if the aggregation is no such sum."""
        ...


type ScoreMetricFunc = Callable[[Sequence[float], Sequence[float]], float]
"""Compares the expected and the actual scores of the same cases, such as a correlation or an error, see `cbrkit.eval.compute_score_metrics`."""


class EvalMetricFunc(Hashable, Protocol):
    """Evaluates the retrieved cases of one query against its relevance judgments, such as `cbrkit.eval.Metric`.

    Cases are given by their text,
    and a metric is hashable since it keys the results of `cbrkit.eval.compute`, which aggregates it over the queries.
    """

    def __call__(
        self, qrel: Mapping[str, int], run: Mapping[str, float], /
    ) -> float | None:
        """Computes the metric of the retrieved cases against the relevance judgments, None if it is undefined."""
        ...


class EmbeddingFunc[V, E](Protocol):
    """Embeds many values at once, such as the texts of a provider request.

    A local model runs its blocking work with `anyio.to_thread.run_sync`, not `cbrkit.aio.to_thread`, since it is an effect.
    Measures that embed, such as `cbrkit.sim.embed.Embedding`, wait for it with `cbrkit.aio.run_sync`.
    """

    async def __call__(
        self,
        values: Sequence[V],
        /,
    ) -> Sequence[E]:
        """Embeds the values, in their order."""
        ...


@runtime_checkable
class QueryEmbeddingFunc[V, E](Protocol):
    """An embedding function with another function for queries, such as an `cbrkit.sim.embed.EmbeddingCache`.

    Retrievers embed their queries with it, so queries stay out of a persistent store.
    """

    @property
    def queries(self) -> EmbeddingFunc[V, E]:
        """The function that embeds queries."""
        ...


class GenerationFunc(Protocol):
    """Generates a structured response for every prompt, such as a language model of the host.

    Measures and adaptations that generate, such as `cbrkit.sim.llm.Critique`, wait for it with `cbrkit.aio.run_sync`.
    """

    async def __call__[T](
        self,
        prompts: Sequence[str],
        response_type: type[T],
        /,
    ) -> Sequence[T]:
        """Generates a response of the type for every prompt, in their order."""
        ...


class RerankFunc(Protocol):
    """Scores documents for a query with a rerank model, such as a cross-encoder of the host.

    It returns the scores by the positions of the documents and may leave out documents,
    such as those beyond the `limit` best ones that an endpoint returns.
    """

    async def __call__(
        self,
        query: str,
        documents: Sequence[str],
        /,
        limit: int | None = None,
    ) -> Mapping[int, float]:
        """Scores the documents for the query by their positions, at least the `limit` best ones, all if None."""
        ...


class Batch[K, V](NamedTuple):
    """The input of a phase for one query: the cases to work on and the query.

    Args:
        casebase: The cases.
        query: The query, a `Case` without a solution for split cases.
    """

    casebase: Casebase[K, V]
    query: V


class Selection[K, V, S: Float = float](NamedTuple):
    """The output of a phase for one query: the cases that it keeps with their scores.

    The cases may differ from those of the batch, for instance adapted cases in reuse.

    Args:
        casebase: The kept cases.
        similarities: The score of every kept case.
    """

    casebase: Casebase[K, V]
    similarities: SimMap[K, S]


class CbrFunc[K, V, S: Float = float](Protocol):
    """A function of the CBR cycle: a retriever, reuser, or reviser, or any function that keeps cases, such as a reranker.

    It takes a `Batch` per query, a casebase with the query, and returns the `Selection` of every one,
    the cases it keeps with their scores, in the order of the batches.
    Every function of the cycle is asynchronous, since a retriever of a database or a reranker has effects,
    and the pure phases of cbrkit, such as `cbrkit.retrieve.Retriever`, compute in a worker thread, see `cbrkit.aio.to_thread`.
    Queries are of the type of the cases, `Case`s without a solution for split cases.
    A function that is generic over the keys declares the key type on its `__call__`,
    such as `cbrkit.retrieve.Retriever`, so it is typed without a casebase.
    """

    async def __call__(
        self, batches: Sequence[Batch[K, V]], /
    ) -> Sequence[Selection[K, V, S]]:
        """Returns the cases that the function keeps for every batch with their scores, in the order of the batches."""
        ...


@runtime_checkable
class StorageSearch(Protocol):
    """A retriever that can search its own storage given an `Unbounded` case base."""

    @property
    def searches_storage(self) -> bool:
        """Whether the retriever can find cases without receiving them in the batch."""
        ...


def searches_storage[K, V, S: Float](retriever: CbrFunc[K, V, S]) -> bool:
    """Whether a system can pass `Unbounded` and fetch just the hits of the retriever."""
    return isinstance(retriever, StorageSearch) and retriever.searches_storage


type Effect = Literal["read", "write"]
"""The access an operation needs on the case base."""


class Index[K, V](Protocol):
    """Cases that are read, asynchronously since a storage does I/O.

    It holds the cases of a database, the index of a retriever, or the cases that a run reads once.
    Every storage of `cbrkit.indexable` implements it, those that add cases with keys they allocate
    implement `Storage` as well.
    A storage with a scope, such as a `Pgvector` storage, holds only the cases in it, which every method respects.
    It declares the type of its keys, so interfaces that receive keys as text, such as JSON, parse them into that type once.
    """

    @property
    def key_type(self) -> type[K]:
        """The type of the keys, `int`, `str`, or `UUID`."""
        ...

    async def get_index(self) -> Casebase[K, V]:
        """Return the current cases."""
        ...

    async def get_keys(self) -> Collection[K]:
        """Return the keys of the current cases, without reading the cases."""
        ...

    async def get_cases(self, keys: Collection[K], /) -> Casebase[K, V]:
        """Return the current cases of the keys, leaving out the keys that hold no case."""
        ...


type CaseSource[K, V] = Casebase[K, V] | Index[K, V] | None
"""The cases of a run: a casebase, a storage whose current cases are read once,
or None if the first function searches its own storage."""


@final
class Unbounded[K, V](Mapping[K, V]):
    """The casebase of a run without a source, which a retriever of its own storage searches unrestricted.

    It is a sentinel and holds no cases to read, so any access to its cases raises `TypeError`
    instead of looking like an empty casebase, which holds none and is never searched unrestricted.

    Examples:
        >>> Unbounded()
        Unbounded()
        >>> len(Unbounded())
        Traceback (most recent call last):
        ...
        TypeError: A run without a source has no casebase to read
    """

    __slots__ = ()

    def __getitem__(self, key: K) -> V:
        raise TypeError("A run without a source has no casebase to read")

    def __iter__(self) -> Iterator[K]:
        raise TypeError("A run without a source has no casebase to read")

    def __len__(self) -> int:
        raise TypeError("A run without a source has no casebase to read")

    def __repr__(self) -> str:
        return "Unbounded()"


@dataclass(slots=True, frozen=True, kw_only=True)
class Patch[K, V]:
    """One mutation of a `Storage`: cases to write, delete, and add, with the cases it was planned on.

    The helpers of `cbrkit.indexable` plan and check it, so a storage of your own reuses them.

    Args:
        upsert: Cases to insert or replace under their keys.
        delete: Keys of the cases to delete.
        add: Cases to add under new keys.
        insert: Cases to add under their keys, which no stored case may have.
        expected: The cases that the mutation was planned on, which the storage must hold exactly unless `partial`.
            None opts out of the check, so a caller states that it plans on nothing.
        partial: Whether `expected` holds only the cases that the mutation read, such as those of a few keys,
            so cases stored since under other keys do not conflict,
            but every expected case must be unchanged and a key that the mutation changes without having read it must hold no case.
    """

    upsert: Casebase[K, V] = MappingProxyType({})
    delete: Collection[K] = ()
    add: Sequence[V] = ()
    insert: Casebase[K, V] = MappingProxyType({})
    expected: Casebase[K, V] | None
    partial: bool = False

    @property
    def empty(self) -> bool:
        """Whether the patch changes nothing. The storage must still check any expected cases."""
        return not (self.upsert or self.delete or self.add or self.insert)


@runtime_checkable
class Storage[K, V](Index[K, V], Protocol):
    """A storage of cases that allocates the keys of new cases, such as those that `cbrkit.retain` stores.

    Allocating the keys, checking the expected and inserted cases, and writing the cases is one mutation
    under the lock or transaction of the storage,
    so concurrent writers never receive the same key or overwrite each other's changes.
    """

    async def patch_index(self, patch: Patch[K, V], /) -> Sequence[K]:
        """Insert, replace, delete, and add cases as one mutation.

        Args:
            patch: The mutation.

        Returns:
            The keys of the added cases in their order, by default
            the integers after the largest key for `int` keys, new UUIDv7 values for `UUID` keys, and their strings for `str` keys.

        Raises:
            ValueError: If a key is both upserted and inserted, or written and deleted.
            cbrkit.errors.Conflict: If the storage holds other cases than the expected ones
                or a case under a key to insert.
        """
        ...
