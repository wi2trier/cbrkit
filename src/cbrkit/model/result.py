"""Results of running the functions of the CBR cycle, see `cbrkit.cycle`."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import override

from .._util import fuse_rankings, sim_map2ranking
from ..schema import serializable
from ..typing import Casebase, Explanation, GraphExplanation, JsonEntry, SimMap
from .similarity import SerializedFloat

__all__ = ["Hit", "QueryResult", "Result", "Step"]

for _record in (Explanation, GraphExplanation):
    _ = serializable(_record)


# unlike a bound, the default of S also serializes the similarities of unparametrized results by their kind
@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Hit[K, V, S: SerializedFloat = SerializedFloat]:
    """A case with its similarity to a query.

    Pydantic dumps it as plain JSON, with graphs and `cbrkit.helpers.frozendict` cases in their serialized form.

    Args:
        key: Key of the case in the casebase.
        value: The case.
        score: Similarity of the case to the query,
            with details such as the scores of the attributes or the issues of a critique.
        explanation: Breakdown of the similarity by attribute or graph element, if requested.
    """

    key: K
    value: V
    score: S
    explanation: Explanation | None = None


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class QueryResult[K, V, S: SerializedFloat = SerializedFloat]:
    """Cases with their similarities to one query, ranked by similarity.

    Detailed similarities such as `AttributeValueSim` keep their details through JSON.

    Args:
        query: The query.
        casebase: The cases kept for the query.
        similarities: Similarity of every kept case to the query, a subset of the kept cases.

    Raises:
        ValueError: If a similarity belongs to a case that is not kept.
    """

    query: V
    casebase: Casebase[K, V]
    similarities: SimMap[K, S]

    def __post_init__(self) -> None:
        if not self.similarities.keys() <= self.casebase.keys():
            raise ValueError("The similarities belong to cases that are not kept")

    @property
    def ranking(self) -> tuple[K, ...]:
        """Keys of the cases by descending similarity."""
        return tuple(sim_map2ranking(self.similarities))

    def hits(self, limit: int | None = None) -> list[Hit[K, V, S]]:
        """The best cases with their similarities, by descending similarity.

        Args:
            limit: Maximal number of hits, all if None.

        Examples:
            >>> result = QueryResult(query="a", casebase={1: "a", 2: "b"}, similarities={1: 1.0, 2: 0.5})
            >>> result.hits(limit=1)
            [Hit(key=1, value='a', score=1.0, explanation=None)]
        """
        return [
            Hit(key=key, value=self.casebase[key], score=self.similarities[key])
            for key in sim_map2ranking(self.similarities, limit)
        ]


@dataclass(slots=True, frozen=True, kw_only=True)
class Step[Q, T](Mapping[Q, T]):
    """Outputs of one function for every query, a read-only mapping of every query key to its output.

    A function of the cycle yields a `QueryResult` per query.

    Args:
        outputs: Output of every query by its key.
        metadata: Name and configuration of the function.
        duration: Time spent in the function in seconds.

    Examples:
        >>> step = Step(outputs={"q": "response"}, metadata={}, duration=0.0)
        >>> step["q"], len(step)
        ('response', 1)
    """

    outputs: Mapping[Q, T]
    metadata: JsonEntry
    duration: float

    @override
    def __getitem__(self, query: Q) -> T:
        return self.outputs[query]

    @override
    def __iter__(self) -> Iterator[Q]:
        return iter(self.outputs)

    @override
    def __len__(self) -> int:
        return len(self.outputs)


@dataclass(slots=True, frozen=True, kw_only=True)
class Result[Q, K, V, S: SerializedFloat](Mapping[Q, QueryResult[K, V, S]]):
    """Results of every function of the cycle, see `cbrkit.cycle.run`.

    It maps every query key to the result of the last function for that query.

    Args:
        steps: Results of the functions in the order in which they ran, at least one.
        duration: Time spent in all functions in seconds.

    Raises:
        ValueError: If there are no steps.

    Examples:
        >>> result = Result(
        ...     steps=(
        ...         Step(
        ...             outputs={"q": QueryResult(query="a", casebase={1: "a"}, similarities={1: 1.0})},
        ...             metadata={},
        ...             duration=0.0,
        ...         ),
        ...     ),
        ...     duration=0.0,
        ... )
        >>> list(result), len(result), result["q"].ranking
        (['q'], 1, (1,))
    """

    steps: Sequence[Step[Q, QueryResult[K, V, S]]]
    duration: float

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("A result holds the results of at least one function")

    @override
    def __getitem__(self, query: Q) -> QueryResult[K, V, S]:
        return self.steps[-1][query]

    @override
    def __iter__(self) -> Iterator[Q]:
        return iter(self.steps[-1])

    @override
    def __len__(self) -> int:
        return len(self.steps[-1])

    def hits(self, limit: int | None = None) -> list[Hit[K, V, S | float]]:
        """The best cases for all queries as one ranking, such as of a search by several phrasings.

        The ranking of a single query keeps its similarities with their details,
        those of several queries are fused by reciprocal rank fusion, see `cbrkit.retrieve.fuse`,
        so a case that several queries find ranks higher.

        Args:
            limit: Maximal number of hits, all if None.

        Examples:
            >>> step = Step(
            ...     outputs={
            ...         "a": QueryResult(query="a", casebase={1: "a", 2: "b"}, similarities={1: 0.9, 2: 0.1}),
            ...         "b": QueryResult(query="b", casebase={1: "a", 2: "b"}, similarities={1: 0.2, 2: 0.8}),
            ...     },
            ...     metadata={},
            ...     duration=0.0,
            ... )
            >>> [hit.key for hit in Result(steps=(step,), duration=0.0).hits(limit=1)]
            [1]
        """
        if len(self) == 1:
            return [
                Hit(key=hit.key, value=hit.value, score=hit.score)
                for result in self.values()
                for hit in result.hits(limit)
            ]

        casebase, scores = fuse_rankings(
            ((result.casebase, result.similarities) for result in self.values()),
            limit=limit,
        )

        return [
            Hit(key=key, value=casebase[key], score=score)
            for key, score in scores.items()
        ]
