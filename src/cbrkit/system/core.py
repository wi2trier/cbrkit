"""A CBR system built from a specification, see `System`."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, NamedTuple, cast, override

from pydantic import TypeAdapter

from ..aio import to_thread
from ..cycle import run_query
from ..errors import Refused
from ..indexable import InMemory, SnapshotIndex
from ..indexable._retriever import VectorStorageRetriever
from ..io import FileStorage, companion, load
from ..limits import Limits
from ..maintain import Maintainer
from ..model import Changes, Hit, QueryResult, SerializedFloat, apply, replan
from ..model.graph import Graph
from ..retain import Retainer
from ..retrieve import Ranking, Retriever
from ..reuse import Reuser
from ..revise import Reviser
from ..schema import Model
from ..sim import AttributeValue
from ..sim import explain as explain_similarity
from ..sim.embed import EmbeddingCache
from ..spec import (
    Config,
    Embedders,
    Models,
    bind,
    normalize_query,
    providers,
    read,
)
from ..typing import (
    Batch,
    Casebase,
    CbrFunc,
    FilePath,
    Index,
    Remove,
    SimFunc,
    Storage,
    WeightedAggregatorFunc,
)
from ._describe import Description, describe
from ._loaded import Loaded

__all__ = [
    "Outcome",
    "Plan",
    "System",
]


class Outcome[K, V](Model):
    """The typed result of every operation of a system, with the cases as the system holds them.

    `model_dump(mode="json")` gives plain JSON, with graph cases in their serialized form,
    which the REST API, the MCP server, and the command line return.

    Args:
        hits: Cases by descending similarity to the query, such as retrieved cases keyed by their keys in the case base
            or the solutions that revise accepted, keyed by their position in the request.
            The similarity of a hit is its `score`, with the details of its measure.
        changes: Changes of a retain or maintenance run with their reasons
            and the review of the stored cases, None for the other operations.
    """

    hits: Sequence[Hit[K, V, SerializedFloat]] = ()
    changes: Changes[K, V] | None = None


@dataclass(slots=True, frozen=True, eq=False)
class Plan[K, V]:
    """The changes of a run that was planned without writing them, which `System.apply` applies exactly as planned.

    An application attempt claims it permanently, since even a cancelled write may complete.

    Args:
        changes: The planned changes with their reasons, which a person reviews.
        snapshot: The stored cases that the changes were planned on, which `System.apply` expects to be unchanged,
            None if they were planned on none.
        storage: The storage the plan belongs to.
    """

    changes: Changes[K, V]
    snapshot: Casebase[K, V] | None
    storage: Index[K, V] = field(repr=False)
    _claim: Lock = field(default_factory=Lock, init=False, repr=False)

    @property
    def applied(self) -> bool:
        """Whether the plan has been claimed for application."""
        return self._claim.locked()


class _Job[K, V](NamedTuple):
    """Changes that a run plans on the stored cases, which it reads only if it compares them."""

    plan: Callable[[Casebase[K, V]], Changes[K, V]]
    reads: bool = True


@lru_cache
def _key_adapter[T](key_type: type[T]) -> TypeAdapter[T]:
    return TypeAdapter(key_type)


class _Found[K, V](NamedTuple):
    """What a query found: the query, the retrieved cases, and the result of the last phase that ran."""

    query: V
    retrieved: Casebase[K, V]
    result: QueryResult[K, V, Any]


@dataclass(slots=True, frozen=True)
class _Imported[K, V](SnapshotIndex[K, V]):
    """The cases of an imported case base that has no storage to write, such as a folder."""

    cases: Casebase[K, V]
    key_type: type[K]

    @override
    async def get_index(self) -> Casebase[K, V]:
        return self.cases


@dataclass(slots=True, frozen=True, kw_only=True)
class System[K, V]:
    """A CBR system that retrieves, reuses, revises, retains, and maintains the cases of a storage.

    The phases are fields, any `cbrkit.typing.CbrFunc` for retrieve, reuse, and revise,
    so a retriever that fuses a dense and a sparse search or a reranker runs like those that `from_config` builds from a specification.
    A phase without a function is off, so its operation does what the cycle does without it:
    reuse proposes the retrieved cases as they are, revise accepts every solution,
    and retain and maintain change nothing, so the case base is only written with a `cbrkit.retain.Retainer` or a `cbrkit.maintain.Maintainer`, or by `forget`.
    The methods are the four phases after Aamodt and Plaza (1994), the whole cycle,
    and the maintenance and forgetting of the case base outside the cycle,
    take the query first if they need one, and return the same `Outcome`: hits and the changes of a run.
    They are asynchronous, since they read and write the storage and may embed or generate,
    and run the pure phases in a worker thread, see `cbrkit.cycle.run`.
    A request is bounded by `limits`, which cut the final ranking of a request.
    The keys are those of the storage, of its `key_type`, which the REST API, the MCP server, and the command line parse from JSON once.
    They take and return cases as the storage holds them, of any type `V`,
    such as mappings, graphs, or `cbrkit.typing.Case`s of your own records,
    so a system is built directly from its fields with no specification.
    A `config` adds what needs one, the explanation of a similarity by its measure and the operations of
    `cbrkit.system.operations`, which serve as the REST API (`cbrkit.system.api`), the MCP server (`cbrkit.system.mcp`),
    and the command line with the models of the cases, which pydantic validates from and serializes to JSON.

    A retriever that searches the storage itself, such as `cbrkit.indexable.PgvectorRetriever`, compares no case,
    so a system never reads the whole storage for a request, only the cases of the hits with `Index.get_cases`.
    A `cbrkit.indexable.VectorStorageRetriever` is detected, a retriever that wraps one, such as a `cbrkit.retrieve.Fuse` of them, needs `searches_storage`.
    Retain compares a solution with the stored cases only if it looks for duplicates,
    and a `cbrkit.retain.Retainer` with a `partition` looks for them only among the cases of the group of the solution.

    `from_config` builds a system from a specification, `from_path` from files on disk,
    and `from_loaded` from files in memory that `cbrkit.system.load` read, which hosts bound by `Limits` and cache with `CaseBaseCache`.

    Args:
        storage: The cases, such as `cbrkit.indexable.InMemory`.
            Retain, maintain, and forget write them if it is a `cbrkit.typing.Storage`, and the case base is read-only otherwise.
        retriever: Finds the cases for a query, such as a `cbrkit.retrieve.Retriever`, a `cbrkit.retrieve.Fuse`, or a chain with a reranker.
        reuser: Adapts the retrieved cases to the query, the retrieved cases are proposed as they are if None.
        reviser: Repairs and assesses the proposed solutions, every solution is accepted if None.
        retainer: Plans the changes that store the accepted solutions, nothing is stored if None.
        maintainer: Maintains the case base outside the cycle, no maintenance if None.
        searches_storage: Whether the retriever searches the storage itself, so no case is passed to it and the cases of its hits are read instead.
            It is true anyway for a `cbrkit.indexable.VectorStorageRetriever`,
            and is needed for a retriever that wraps one, since only that retriever knows its storage.
            The whole storage is read for every request otherwise.
        limits: Bounds of a request, those of the configuration if built by `from_config`.
        config: The specification that describes the cases and the system, which explanations derive the measures of their similarities from
            and the operations their models of cases, None if built from the fields.
        described: A snapshot and its description, reused while the storage holds that snapshot.

    Examples:
        >>> import asyncio
        >>> from cbrkit.indexable import InMemory
        >>> from cbrkit.io import Source
        >>> from cbrkit.spec import infer
        >>> cases = {0: {"price": 10.0}, 1: {"price": 20.0}, 2: {"price": 40.0}}
        >>> system = System.from_config(infer(cases, Source(format="json")), InMemory(cases, key_type=int))
        >>> outcome = asyncio.run(system.retrieve({"price": 18.0}, limit=2))
        >>> [hit.key for hit in outcome.hits]
        [1, 0]
        >>> outcome.hits[0].value
        {'price': 20.0}
        >>> [hit.key for hit in asyncio.run(system.retrieve(key=0, limit=1)).hits]
        [1]

        Any cases need no specification, such as the assessed runs of an agent that are retained apart by their verdict:

        >>> from cbrkit.retain import Retainer
        >>> from cbrkit.retrieve import Retriever
        >>> from cbrkit.sim.generic import Equality
        >>> from cbrkit.typing import Case
        >>> runs = System(
        ...     storage=InMemory(key_type=int),
        ...     retriever=Retriever(measure=Equality(), limit=3),
        ...     retainer=Retainer(
        ...         measure=Equality(), duplicate=1.0, partition=lambda run: run.solution
        ...     ),
        ... )
        >>> for verdict in ("passed", "failed", "passed"):
        ...     _ = asyncio.run(runs.retain(Case(problem="task"), [Case(problem="task", solution=verdict)]))
        >>> [(hit.key, hit.value.solution) for hit in asyncio.run(runs.retrieve(Case(problem="task"))).hits]
        [(0, 'passed'), (1, 'failed')]
    """

    storage: Index[K, V]
    retriever: CbrFunc[Any, V, Any]
    reuser: CbrFunc[Any, V, Any] | None = None
    reviser: CbrFunc[Any, V, Any] | None = None
    retainer: Retainer[Any, V] | None = None
    maintainer: Maintainer[Any, V] | None = None
    searches_storage: bool = False
    limits: Limits = field(default_factory=Limits)
    config: Config | None = None
    described: tuple[Casebase[K, V], Description] | None = field(default=None, repr=False)

    @classmethod
    def from_config(
        cls,
        config: Config,
        storage: Index[K, V],
        embedders: Embedders | None = None,
        models: Models | None = None,
        limits: Limits | None = None,
    ) -> System[K, V]:
        """Builds a system from a specification, binding the embedders and language models it names.

        Args:
            config: The specification with the similarity and the sections of the cycle.
            storage: The cases.
            embedders: Embedding functions by the names the measures refer to, see `cbrkit.spec.bind`.
                Wrap them in `cbrkit.sim.embed.EmbeddingCache` to embed every text only once.
            models: Language models by the names the measures and adaptations refer to, see `cbrkit.spec.bind`.
            limits: Bounds that hold on top of those of the configuration, whichever is stricter, see `cbrkit.spec.Limits.capped`.

        Raises:
            cbrkit.errors.Unbound: If an embedder or language model of the specification is bound to no function.
        """
        bound = bind(config, embedders, models)
        bounds = bound.limits if limits is None else bound.limits.capped(limits)
        maintainer = bound.maintain

        if maintainer is not None and bounds.max_maintained is not None:
            maintainer = replace(
                maintainer, max_cases=min(maintainer.max_cases, bounds.max_maintained)
            )

        return cls(
            config=config.model_copy(update={"limits": bounds}),
            storage=storage,
            retriever=bound.retrieve,
            reuser=bound.reuse,
            reviser=bound.revise,
            retainer=bound.retain,
            maintainer=maintainer,
            limits=bounds,
        )

    @classmethod
    def from_path(
        cls,
        casebase: FilePath,
        config: FilePath | None = None,
        embedders: Embedders | None = None,
        models: Models | None = None,
    ) -> System[Any, Any]:
        """Imports a case base from disk with its sidecar file and binds the providers of its specification.

        A single file of a writable format is a `cbrkit.io.FileStorage` that retain and maintain write,
        any other case base, such as a folder, is an imported snapshot that is read-only.

        Args:
            casebase: Path of the case base file or folder.
            config: Path of the sidecar, `<casebase>.cbrkit.json` if None.
            embedders: Embedding functions of the host by name, which take precedence over the providers section.
            models: Language models of the host by name, which take precedence over the providers section.
        """
        spec = read(config or companion(casebase, "sidecar"))
        embedders, models = providers(spec, embedders, models, casebase=casebase)

        source = spec.source
        storage = (
            FileStorage(path=Path(casebase), source=source, limits=spec.limits)
            if source.writable and not source.folder
            else _Imported[Any, Any](load(casebase, source, spec.limits), source.keys)
        )

        return cls.from_config(spec, storage, embedders, models)

    @classmethod
    def from_loaded(
        cls,
        loaded: Loaded[Any],
        embedders: Embedders | None = None,
        models: Models | None = None,
        limits: Limits | None = None,
    ) -> System[Any, Any]:
        """Builds a system over files in memory that `cbrkit.system.load` read, with a configuration inferred from the cases.

        Changes stay in this system's memory and leave the loaded cases untouched.
        The embedders keep the vectors of the cases in the loaded case base,
        so a system built from it again through a `CaseBaseCache` embeds them only once.
        The bound configuration and the description are built once for the same embedders, models, and limits,
        so building a system for every request copies nothing.

        Args:
            loaded: The case base, see `cbrkit.system.load`.
            embedders: Embedding functions of the host by name.
            models: Language models of the host by name.
            limits: Bounds on every request.

        Raises:
            cbrkit.errors.Unbound: If an embedder or language model of the configuration is bound to no function.

        Examples:
            >>> import asyncio
            >>> from cbrkit.system import load
            >>> system = System.from_loaded(load({"cars.json": b'[{"price": 1.0}, {"price": 2.0}]'}))
            >>> len(asyncio.run(system.storage.get_index()))
            2
        """
        storage = InMemory[Any, Any](loaded.cases, key_type=loaded.config.source.keys)

        def build() -> System[Any, Any]:
            system = cls.from_config(
                loaded.config,
                storage,
                {
                    name: EmbeddingCache(
                        embedder=func, store=loaded.embedding_store(name, func)
                    )
                    for name, func in (embedders or {}).items()
                },
                models,
                limits,
            )

            description = describe(
                system.specification, loaded.cases, limit=system.limits.max_limit
            )

            return replace(system, described=(loaded.cases, description))

        key = (dict(embedders or {}), dict(models or {}), limits)

        # a storage of its own keeps the writes of one request from the next
        return replace(loaded.memoized(key, build), storage=storage)

    def _limit(self, limit: int | None) -> int:
        """The number of cases of a request, the maximal limit if None, bounded by the limits.

        Raises:
            cbrkit.errors.Refused: If the limit is less than one.
        """
        if limit is None:
            return self.limits.max_limit

        if limit < 1:
            raise Refused("The limit must be at least 1")

        return min(limit, self.limits.max_limit)

    def _retriever(self, limit: int | None, spare: int = 0) -> CbrFunc[Any, V, Any]:
        """The retriever keeping the cases of the limit and `spare` more, so the cost of a request follows it, the configured limit if None."""
        retriever = self.retriever

        if not isinstance(retriever, Ranking):
            return retriever

        return replace(
            retriever,
            limit=self._limit(retriever.limit if limit is None else limit) + spare,
        )

    @property
    def writable(self) -> bool:
        """Whether the storage can be written, which retain, maintain, and forget need."""
        return isinstance(self.storage, Storage)

    def _storage(self) -> Storage[K, V]:
        """The storage to write.

        Raises:
            cbrkit.errors.Refused: If the case base is read-only.
        """
        if not isinstance(self.storage, Storage):
            raise Refused("The case base is read-only")

        return self.storage

    @property
    def key_type(self) -> type[K]:
        """The type of the keys of the cases, which the interfaces that receive keys as text parse them into."""
        return self.storage.key_type

    @property
    def key_adapter(self) -> TypeAdapter[K]:
        """The validator that parses a key from JSON or text into its `key_type`, built once per type."""
        return _key_adapter(self.key_type)

    @property
    def specification(self) -> Config:
        """The configuration that the operations and explanations of the system derive from.

        Raises:
            ValueError: If the system was built from its fields without a configuration.
        """
        if self.config is None:
            raise ValueError("The system has no configuration")

        return self.config

    def _measure(
        self, *, reuse: bool = False, revise: bool = False
    ) -> SimFunc[V, Any] | None:
        """The measure of the specification that scored the hits of the last phase that ran, None if it has none.

        Args:
            reuse: Whether the reuse phase ran, if the system has one.
            revise: Whether the revise phase ran, if the system has one.

        Raises:
            ValueError: If the system has no configuration.
        """
        config = self.specification
        phases = (
            config.retrieve,
            config.reuse if reuse and self.reuser is not None else None,
            config.revise if revise and self.reviser is not None else None,
        )
        phase = next(phase for phase in reversed(phases) if phase is not None)

        if isinstance(phase, Retriever | Reuser | Reviser):
            return phase.measure

        return None

    async def _outcome[J](
        self,
        result: QueryResult[J, V, SerializedFloat],
        *,
        limit: int | None = None,
        explain: SimFunc[V, Any] | None = None,
    ) -> Outcome[J, V]:
        """The outcome of a run, whose best hits `explain` breaks down if given."""
        hits = result.hits(self._limit(limit))

        if explain is not None:
            hits = await to_thread(self._explain, hits, result.query, explain)

        return Outcome(hits=hits)

    def _explain[J](
        self,
        hits: Sequence[Hit[J, V, SerializedFloat]],
        query: V,
        measure: SimFunc[V, Any],
    ) -> list[Hit[J, V, SerializedFloat]]:
        return [
            replace(
                hit,
                explanation=explain_similarity(hit.value, query, hit.score, measure),
            )
            for hit in hits
        ]

    def _solutions(self, solutions: Sequence[V]) -> dict[int, V]:
        if len(solutions) > self.limits.max_limit:
            raise Refused("There are more solutions than the maximal limit")

        return dict(enumerate(solutions))

    def _phases(self, *, revise: bool) -> list[CbrFunc[Any, V, Any]]:
        """The reuse and, if asked, the revise phase that the system has, in order."""
        return [
            phase
            for phase in (self.reuser, self.reviser if revise else None)
            if phase is not None
        ]

    def _check_cost(self, casebase: Casebase[Any, V], queries: Iterable[V]) -> None:
        """Refuses comparing the queries with the cases if their graphs compare more node pairs than the limits allow."""
        budget = self.limits.max_node_pairs

        if budget is None:
            return

        # Every query meets every case, so the pairs are the product of their node counts.
        pairs = sum(len(q.nodes) for q in queries if isinstance(q, Graph)) * sum(
            len(case.nodes) for case in casebase.values() if isinstance(case, Graph)
        )

        if pairs > budget:
            raise Refused(f"The graphs compare {pairs} node pairs, more than {budget}")

    def _normalized(self, query: V) -> V:
        """The record query without its blank attributes, refused if it names unknown ones or none that weighs is left.

        A query that is no record of a case base of records, such as a graph, is as it is.

        Raises:
            cbrkit.errors.Refused: See `cbrkit.spec.normalize_query`, or if no attribute with a value is left
                or all of them weigh nothing, such as identifiers.
        """
        measure = None if self.config is None else self.config.measure

        if not (isinstance(measure, AttributeValue) and isinstance(query, Mapping)):
            return query

        named = normalize_query(query, measure.attributes)
        aggregator = measure.aggregator

        if not named:
            raise Refused(
                "The query names no attribute with a value, so every case would be as similar as any other. "
                "Pass at least one attribute, call describe for them."
            )

        if isinstance(aggregator, WeightedAggregatorFunc) and all(
            aggregator.weight(name) <= 0 for name in named
        ):
            raise Refused(
                f"The attributes {sorted(named)} of the query weigh nothing, so every case would be as similar as any other. "
                "Pass an attribute that weighs, call describe for the weights."
            )

        return cast(V, named)

    @property
    def _searches_storage(self) -> bool:
        """Whether the retriever searches the storage itself, so it compares no case."""
        return self.searches_storage or isinstance(
            self.retriever, VectorStorageRetriever
        )

    async def _candidates(
        self, query: V | None, key: K | None
    ) -> tuple[V, Casebase[K, V] | None, K | None]:
        """The query, the cases to compare it with, None if the retriever searches the storage itself, and the key of the stored case that is the query.

        A stored case that is the query is left out of the cases.

        Raises:
            cbrkit.errors.Refused: If neither or both of query and key are given,
                the key is unknown, or graphs compare more node pairs than the limits allow.
        """
        searches = self._searches_storage

        if query is not None and key is None:
            query = self._normalized(query)
            casebase = None if searches else await self.storage.get_index()
        elif query is None and key is not None:
            stored = await (
                self.storage.get_cases([key]) if searches else self.storage.get_index()
            )

            if key not in stored:
                raise Refused(f"There is no case {key!r}")

            query = stored[key]
            casebase = (
                None if searches else {k: v for k, v in stored.items() if k != key}
            )
        else:
            raise Refused(
                "Pass either a query or the key of a stored case. Call describe for the attributes."
            )

        if casebase is not None:
            self._check_cost(casebase, [query])

        return query, casebase, key

    async def _search(
        self,
        query: V | None,
        key: K | None,
        limit: int | None,
        *phases: CbrFunc[Any, V, Any],
    ) -> _Found[K, V]:
        """Retrieves the cases for a query or a stored case and runs the phases on the retrieved cases.

        Raises:
            cbrkit.errors.Refused: See `_candidates`.
        """
        query, casebase, key = await self._candidates(query, key)
        searches = self._searches_storage
        # a storage search may rank the stored case that is the query, so it ranks one more to leave it out
        spare = int(searches and key is not None)
        retriever = self._retriever(limit, spare)
        result = await run_query(casebase, query, retriever)

        if searches:
            keys = [k for k in result.ranking if k != key]

            if isinstance(retriever, Ranking) and retriever.limit is not None:
                keys = keys[: retriever.limit - spare]

            cases = await self.storage.get_cases(keys)
            result = QueryResult(
                query=query,
                casebase=cases,
                similarities={
                    k: v for k, v in result.similarities.items() if k in cases
                },
            )
            self._check_cost(cases, [query])

        retrieved = result.casebase

        if phases:
            result = await run_query(retrieved, query, *phases)

        return _Found(query, retrieved, result)

    async def _plan(self, job: _Job[K, V]) -> Plan[K, V]:
        """The changes of a job planned on the stored cases, which are read only if it compares them."""
        stored = await self.storage.get_index() if job.reads else None
        changes = await to_thread(job.plan, {} if stored is None else stored)

        return Plan(changes, stored, self.storage)

    async def _write(self, job: _Job[K, V], dry_run: bool) -> Outcome[K, V]:
        """The changes of a job, applied with `cbrkit.model.replan` or only planned in a dry run, which the limits may enforce."""
        if dry_run or self.limits.dry_run:
            return Outcome(changes=(await self._plan(job)).changes)

        if job.reads:
            return Outcome(changes=await replan(job.plan, self._storage()))

        return Outcome(
            changes=await apply(self._storage(), await to_thread(job.plan, {}), None)
        )

    async def describe(self) -> Description:
        """Describes the case base: its attributes with how each is compared and weighted, their values or ranges, and its number of cases.

        Use it to learn what a query may name before retrieving, or what the cases look like.
        """
        cases = None if self._searches_storage else await self.storage.get_index()

        if self.described is not None and cases is self.described[0]:
            return self.described[1]

        return await to_thread(
            describe, self.specification, cases, limit=self._limit(None)
        )

    async def retrieve(
        self,
        query: V | None = None,
        key: K | None = None,
        limit: int | None = None,
        explain: bool = False,
    ) -> Outcome[K, V]:
        """Retrieves the cases that are most similar to a query or to a stored case.

        Args:
            query: The query, attributes that are left out do not count.
            key: Key of a stored case to use as the query instead, which is left out of the hits.
            limit: Maximal number of cases, the configured limit if None.
            explain: Break the similarity of every case down by attribute or graph element.

        Raises:
            cbrkit.errors.Refused: If neither or both of query and key are given, the key is unknown,
                or a graph query compares more node pairs than the limits allow.
            ValueError: If asked to explain without a configuration.
        """
        measure = self._measure() if explain else None
        found = await self._search(query, key, limit)

        return await self._outcome(found.result, limit=limit, explain=measure)

    async def reuse(
        self,
        query: V | None = None,
        key: K | None = None,
        limit: int | None = None,
        explain: bool = False,
    ) -> Outcome[K, V]:
        """Retrieves the most similar cases and adapts them to a query or to a stored case.

        Args:
            query: The query, attributes that are left out do not count.
            key: Key of a stored case to use as the query instead, which is left out of the hits.
            limit: Maximal number of cases, the configured limit if None.
            explain: Break the similarity of every case down by attribute or graph element.

        Without a reuse phase, the retrieved cases are proposed as they are.

        Raises:
            cbrkit.errors.Refused: If neither or both of query and key are given, the key is unknown,
                or a graph query compares more node pairs than the limits allow.
            ValueError: If asked to explain without a configuration.
        """
        measure = self._measure(reuse=True) if explain else None
        found = await self._search(query, key, limit, *self._phases(revise=False))

        return await self._outcome(found.result, limit=limit, explain=measure)

    async def revise(
        self, query: V, solutions: Sequence[V], explain: bool = False
    ) -> Outcome[int, V]:
        """Repairs and assesses solutions of a query, keeping the accepted ones.

        Args:
            query: The query that the solutions solve.
            solutions: The solutions, keyed by their position in the hits.
            explain: Break the similarity of every solution down by attribute or graph element.

        Raises:
            cbrkit.errors.Refused: If the system has no revise phase,
                or there are more solutions than the maximal limit of retrieve.
            ValueError: If asked to explain without a configuration.
        """
        if self.reviser is None:
            raise Refused("The system has no revise phase")

        measure = self._measure(revise=True) if explain else None
        casebase = self._solutions(solutions)
        self._check_cost(casebase, [query])
        result = await run_query(casebase, query, self.reviser)

        return await self._outcome(result, explain=measure)

    async def retain(
        self, query: V, solutions: Sequence[V], dry_run: bool = False
    ) -> Outcome[K, V]:
        """Stores solutions of a query in the case base as they are, such as solutions that revise accepted or a person confirmed.

        The changes add them or merge them into the stored cases they duplicate, each change with its reason,
        and carry the keys of the stored cases.
        If another run changes the case base in the meantime, the run is planned again.

        Args:
            query: The query that the solutions solve.
            solutions: The solutions to store.
            dry_run: Plan without changing the case base, the configuration may enforce it, see `plan_retain`.

        Without a retain phase, nothing is stored.

        Raises:
            cbrkit.errors.Refused: If there are more solutions than the maximal limit,
                or comparing graph solutions with the stored cases compares more node pairs than the limits allow.
        """
        return await self.retain_batches(
            [Batch(dict(enumerate(solutions)), query)], dry_run
        )

    async def plan_retain(self, query: V, solutions: Sequence[V]) -> Plan[K, V]:
        """Plans `retain` without changing the case base, so a person can review the changes before `apply` makes exactly these.

        Args:
            query: The query that the solutions solve.
            solutions: The solutions to store.

        Raises:
            cbrkit.errors.Refused: See `retain`.
        """
        if self.retainer is None:
            return Plan(Changes(), None, self.storage)

        return await self._plan(
            self._retain(self.retainer, [Batch(dict(enumerate(solutions)), query)])
        )

    async def retain_batches(
        self, batches: Sequence[Batch[Any, V]], dry_run: bool = False
    ) -> Outcome[K, V]:
        """Stores the solutions of many queries in one run, see `retain`.

        The retainer plans them at once, so a solution that duplicates one of an earlier batch is merged into it,
        and the changes are one mutation of the case base, so a failure stores none of them.

        Args:
            batches: The solutions with the query they solve, such as `Batch({0: solution}, query)`.
            dry_run: Plan without changing the case base, the configuration may enforce it.

        Raises:
            cbrkit.errors.Refused: If a batch holds more solutions than the maximal limit,
                or comparing graph solutions with the stored cases compares more node pairs than the limits allow.
        """
        if self.retainer is None:
            return Outcome(changes=Changes())

        return await self._write(self._retain(self.retainer, batches), dry_run)

    def _retain(
        self, retainer: Retainer[Any, V], batches: Sequence[Batch[Any, V]]
    ) -> _Job[K, V]:
        """The job that stores the solutions of batches."""
        if any(len(batch.casebase) > self.limits.max_limit for batch in batches):
            raise Refused("A batch holds more solutions than the maximal limit")

        def plan(stored: Casebase[K, V]) -> Changes[K, V]:
            self._check_cost(
                stored, [case for batch in batches for case in batch.casebase.values()]
            )

            return retainer.plan(stored, batches)

        # nothing is compared with the stored cases without a duplicate check, so the storage is not read
        return _Job(plan, reads=retainer.duplicate is not None)

    def _maintain(
        self, maintainer: Maintainer[Any, V], uses: Mapping[K, int] | None
    ) -> _Job[K, V]:
        """The job that maintains the case base."""

        def plan(stored: Casebase[K, V]) -> Changes[K, V]:
            return maintainer.plan(stored, uses)

        return _Job(plan)

    async def maintain(
        self, uses: Mapping[K, int] | None = None, dry_run: bool = False
    ) -> Outcome[K, V]:
        """Reviews the stored cases and restores the case base, outside the CBR cycle and without a query.

        The changes merge or remove duplicates, remove inconsistent cases,
        and remove cases that the competence of the case base does not need, each change with its reason,
        and the review assesses every stored case if a competence threshold is configured.
        When to maintain, such as periodically, is up to the caller.
        If another run changes the case base in the meantime, the run is planned again.

        Args:
            uses: How often every case was used, which decides between cases of equal competence.
            dry_run: Plan without changing the case base, the configuration may enforce it, see `plan_maintain`.

        Without a maintainer, nothing changes.
        """
        if self.maintainer is None:
            return Outcome(changes=Changes())

        return await self._write(self._maintain(self.maintainer, uses), dry_run)

    async def plan_maintain(self, uses: Mapping[K, int] | None = None) -> Plan[K, V]:
        """Plans `maintain` without changing the case base, so a person can review the changes before `apply` makes exactly these.

        Args:
            uses: How often every case was used, which decides between cases of equal competence.
        """
        if self.maintainer is None:
            return Plan(Changes(), None, self.storage)

        return await self._plan(self._maintain(self.maintainer, uses))

    def _forget(self, select: Callable[[V], bool], reason: str) -> _Job[K, V]:
        """The job that removes the stored cases that a predicate selects."""

        def plan(stored: Casebase[K, V]) -> Changes[K, V]:
            return Changes(
                items=tuple(
                    Remove(key=key, reason=reason)
                    for key, case in stored.items()
                    if select(case)
                )
            )

        return _Job(plan)

    async def forget(
        self, select: Callable[[V], bool], reason: str, dry_run: bool = False
    ) -> Outcome[K, V]:
        """Removes the stored cases that a predicate selects, such as those of a user who asked to be forgotten.

        The changes follow no rule of case-based reasoning, so the reason says why.
        If another run changes the case base in the meantime, the run is planned again.

        Args:
            select: Whether a stored case is removed.
            reason: Why the cases are removed.
            dry_run: Plan without changing the case base, the configuration may enforce it, see `plan_forget`.
        """
        return await self._write(self._forget(select, reason), dry_run)

    async def plan_forget(self, select: Callable[[V], bool], reason: str) -> Plan[K, V]:
        """Plans `forget` without changing the case base, so a person can review the changes before `apply` makes exactly these.

        Args:
            select: Whether a stored case is removed.
            reason: Why the cases are removed.
        """
        return await self._plan(self._forget(select, reason))

    async def cycle(
        self,
        query: V | None = None,
        key: K | None = None,
        limit: int | None = None,
        explain: bool = False,
        dry_run: bool = False,
    ) -> Outcome[K, V]:
        """Runs the cycle for a query or a stored case: retrieves cases, then reuses, revises, and retains them as configured.

        The hits are the cases of the last phase before retain, ranked and scored by it.
        Only a reuse phase turns retrieved cases into solutions of the query,
        so the solutions it proposes, one by default, and revise accepts are retained
        if the system has both a reuser and a retainer,
        leaving out those that reuse passed on unchanged, such as by a null adaptation,
        and the changes are those of that retain run.

        Args:
            query: The query, attributes that are left out do not count.
            key: Key of a stored case to use as the query instead, which is left out of the retrieved cases.
            limit: Maximal number of retrieved cases, the configured limit if None.
            explain: Break the similarity of every case down by attribute or graph element.
            dry_run: Plan the changes of retain without changing the case base, the configuration may enforce it.

        Raises:
            cbrkit.errors.Refused: If neither or both of query and key are given, the key is unknown,
                or graphs compare more node pairs than the limits allow.
            ValueError: If asked to explain without a configuration.
        """
        measure = self._measure(reuse=True, revise=True) if explain else None
        found = await self._search(query, key, limit, *self._phases(revise=True))
        outcome = await self._outcome(found.result, limit=limit, explain=measure)

        if self.reuser is None or self.retainer is None or not self.writable:
            return outcome

        # the retained solutions are the hits that differ from the retrieved case of their key
        solutions = [
            hit.value
            for hit in outcome.hits
            if hit.key not in found.retrieved or found.retrieved[hit.key] != hit.value
        ]
        stored = await self._write(
            self._retain(
                self.retainer, [Batch(dict(enumerate(solutions)), found.query)]
            ),
            dry_run,
        )

        return stored.model_copy(update={"hits": outcome.hits})

    async def apply(self, plan: Plan[K, V]) -> Outcome[K, V]:
        """Applies the changes of a plan of retain, maintain, or forget exactly as planned, such as after a person approved them.

        Unlike a run that is not dry, which plans again if another run changed the case base in the meantime,
        the case base must still hold the cases that the changes were planned on, see `Plan.snapshot`.

        Args:
            plan: The plan, see `plan_retain`, `plan_maintain`, and `plan_forget`.

        Returns:
            The outcome with the applied changes, which carry the keys of the added cases.

        Raises:
            ValueError: If the plan belongs to another storage or was already attempted.
            cbrkit.errors.Refused: If the limits enforce a dry run.
            cbrkit.errors.Conflict: If the case base changed since the changes were planned, then nothing is written.

        Examples:
            >>> import asyncio
            >>> from cbrkit.indexable import InMemory
            >>> from cbrkit.retain import Retainer
            >>> from cbrkit.retrieve import Retriever
            >>> from cbrkit.sim.generic import Equality
            >>> system = System(
            ...     storage=InMemory({0: "a"}, key_type=int),
            ...     retriever=Retriever(measure=Equality()),
            ...     retainer=Retainer(measure=Equality(), duplicate=1.0),
            ... )
            >>> plan = asyncio.run(system.plan_retain("b", ["b"]))
            >>> _ = asyncio.run(system.retain("c", ["c"]))
            >>> asyncio.run(system.apply(plan))
            Traceback (most recent call last):
            ...
            cbrkit.errors.Conflict: The cases changed since the mutation was planned
            >>> plan = asyncio.run(system.plan_retain("b", ["b"]))
            >>> [(change.op, change.key) for change in asyncio.run(system.apply(plan)).changes.items]
            [('add', 2)]
        """
        if plan.storage is not self.storage:
            raise ValueError("The plan belongs to another storage")

        if self.limits.dry_run:
            raise Refused("The limits enforce a dry run")

        storage = self._storage()

        if not plan._claim.acquire(blocking=False):
            raise ValueError("The plan is applied already")

        return Outcome(changes=await apply(storage, plan.changes, plan.snapshot))
