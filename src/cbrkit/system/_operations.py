"""The operations of a system as plain typed async functions, one table for REST, MCP, agents, and the command line.

`OPERATIONS` declares every operation once as a `Definition`: the method of `cbrkit.system.System` that runs it
and the facts that the hosts derive their behavior from, such as whether it writes the case base.
`operations` turns the definitions that the specification of a system enables into async functions
that run the method of the same name and return a `cbrkit.system.Outcome`,
or for `describe` a `cbrkit.system.Description` of the case base.
Its name, docstring, and signature come from the method, and the signature is typed with the models
of the cases derived from the specification, the bounds of `limit`, and the outcome model named after the operation,
such as `RetrieveOutcome`, so the frameworks that read signatures accept the functions as they are:
FastMCP `Tool.from_function` or pydantic-ai `FunctionToolset`.
An `Operation` is an explicit record of that function with its `definition`, `request` and `returns` models,
and the effect and the flag `destructive` that mark the operations that write the case base
and those that may replace or remove stored cases, both unless the limits of the system enforce a dry run.
`request` is the argument model shared by execution and planning.
`tool_signature` adapts a signature for a host, including one that resolves its system on each call.

Example:
    >>> import asyncio
    >>> from cbrkit.indexable import InMemory
    >>> from cbrkit.io import Source
    >>> from cbrkit.spec import infer
    >>> cases = {0: {"price": 10.0}, 1: {"price": 20.0}}
    >>> system = System.from_config(infer(cases, Source(format="json")), InMemory(cases, key_type=int))
    >>> describe, retrieve = operations(system)[:2]
    >>> describe.name, retrieve.name, retrieve.effect, retrieve.destructive
    ('describe', 'retrieve', 'read', False)
    >>> [attribute.name for attribute in asyncio.run(describe.run({})).attributes]
    ['price']
    >>> [hit.key for hit in asyncio.run(retrieve.run({"query": {"price": 18.0}, "limit": 1})).hits]
    [1]
"""

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from types import GenericAlias, UnionType
from typing import Annotated, Any, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, create_model

from .._shared.docstrings import parse_docstring, with_signature
from .._shared.family import Family, scope
from ..errors import Refused
from ..maintain import Maintainer
from ..retain import Retainer
from ..spec._cases import model_from_measure
from ..typing import Effect, Float, PairFunc
from ._describe import Description
from .core import Outcome, Plan, System

__all__ = [
    "OPERATIONS",
    "RETRIEVE",
    "Definition",
    "Method",
    "Operation",
    "OperationResult",
    "operations",
    "plain",
    "tool_signature",
]


type OperationResult[K, V] = Outcome[K, V] | Outcome[int, V] | Description
"""A case result, a revision indexed by solution position, or a description."""

type _Annotation = type | GenericAlias | UnionType
type _Request = BaseModel | Mapping[str, Any]


class Method(Protocol):
    """A method of `System` that runs an operation, bound to a system or not."""

    @property
    def __name__(self) -> str: ...

    def __call__(
        self, *args: Any, **kwargs: Any
    ) -> Awaitable[OperationResult[Any, Any]]: ...


type Planner = Retainer[Any, Any] | Maintainer[Any, Any]
"""What plans the changes that an operation writes."""

type Planning = Callable[..., Awaitable[Plan[Any, Any]]]
"""A method of `System` that plans the changes of an operation without writing them, bound to a system or not."""


def _always[K, V](system: System[K, V]) -> bool:
    return True


@dataclass(slots=True, frozen=True, kw_only=True)
class Definition:
    """What an operation of a system is, whichever system runs it.

    Args:
        method: The method of `System` that runs the operation.
        enabled: Whether a system has the phase that the operation runs.
        planner: The retainer or maintainer of a system that plans the changes of the operation, None if it never writes the case base.
        plan: The method of `System` that plans the changes of the operation without writing them, so they can be reviewed before `System.apply`,
            None for the cycle, which cannot without running its phases twice.
        ranks: Whether the operation ranks the cases of the case base by a query.
        hits: Whether the outcome of the operation lists hits.
        positions: Whether the hits are keyed by their position in the request, instead of by the keys of the case base.
    """

    method: Method
    enabled: Callable[[System[Any, Any]], bool] = _always
    planner: Callable[[System[Any, Any]], Planner | None] | None = None
    plan: Planning | None = None
    ranks: bool = False
    hits: bool = False
    positions: bool = False

    @property
    def name(self) -> str:
        """The name of the method, such as `retrieve`."""
        return self.method.__name__

    @property
    def effect(self) -> Effect:
        """The strongest effect before binding to a system and its limits."""
        return "write" if self.planner is not None else "read"

    @property
    def reviewed(self) -> bool:
        """Whether the changes of the operation can be planned and reviewed before they are applied."""
        return self.plan is not None

    @property
    def description(self) -> str:
        """The docstring of the method without its sections."""
        return parse_docstring(inspect.getdoc(self.method) or "")[0]

    def _signature(
        self,
        types: Mapping[str, _Annotation],
        outcome: type[BaseModel],
        max_limit: int | None,
    ) -> inspect.Signature:
        """Specialize the method for the cases and keys of the host."""
        method = inspect.signature(self.method)
        docs = parse_docstring(inspect.getdoc(self.method) or "")[1]
        parameters: list[inspect.Parameter] = []

        for parameter in list(method.parameters.values())[1:]:
            name = parameter.name
            kind = types.get(name, parameter.annotation)

            if name in types and parameter.default is None:
                kind = kind | None

            info = (
                Field(description=docs.get(name), ge=1, le=max_limit)
                if name == "limit"
                else Field(description=docs.get(name))
            )
            parameters.append(parameter.replace(annotation=Annotated[kind, info]))

        returns = method.return_annotation

        if issubclass(returns, Outcome):
            returns = create_model(
                f"{self.name.title()}Outcome",
                __base__=Outcome[int, JsonValue] if self.positions else outcome,
            )

        return inspect.Signature(parameters, return_annotation=returns)

    def bind[K, V](self, system: System[K, V]) -> Operation[K, V]:
        """Bind to a system and its schema.

        Raises:
            cbrkit.errors.Refused: If the operation is not enabled for the system, which lacks its phase or cannot write its storage.
        """
        if not self.enabled(system):
            raise Refused(f"The case base does not enable {self.name}")

        measure = system.specification.measure
        signature, request = _schemas(
            _Shape(measure, id(measure), system.limits.max_limit, system.key_type)
        )[self.name]
        planner = None if self.planner is None else self.planner(system)
        read_only = planner is None or system.limits.dry_run

        return Operation(
            definition=self,
            system=system,
            signature=signature,
            request=request,
            effect="read" if read_only else "write",
            destructive=not read_only and planner is not None and planner.destructive,
        )


RETRIEVE = Definition(method=System.retrieve, ranks=True, hits=True)
"""The retrieval operation, available on every configured system."""

OPERATIONS: tuple[Definition, ...] = (
    Definition(method=System.describe),
    RETRIEVE,
    Definition(
        method=System.reuse,
        enabled=lambda system: system.reuser is not None,
        ranks=True,
        hits=True,
    ),
    Definition(
        method=System.revise,
        enabled=lambda system: system.reviser is not None,
        hits=True,
        positions=True,
    ),
    Definition(
        method=System.retain,
        enabled=lambda system: system.retainer is not None and system.writable,
        planner=lambda system: system.retainer,
        plan=System.plan_retain,
    ),
    Definition(
        method=System.cycle,
        planner=lambda system: (
            system.retainer if system.reuser is not None and system.writable else None
        ),
        ranks=True,
        hits=True,
    ),
    Definition(
        method=System.maintain,
        enabled=lambda system: system.maintainer is not None and system.writable,
        planner=lambda system: system.maintainer,
        plan=System.plan_maintain,
    ),
)
"""Every operation: the description of the case base, the four phases of the CBR cycle, the whole cycle, and the maintenance of the case base outside the cycle."""


@dataclass(slots=True, frozen=True, kw_only=True)
class Operation[K, V]:
    """An operation of a system, a typed async function that runs a method of `System`.

    Args:
        definition: What the operation is.
        system: The system that runs the operation.
        signature: The parameters and return annotation for tools generated from the operation.
        request: The model of the arguments, which rejects unknown ones, named after the operation, such as `RetrieveRequest`.
        effect: Whether the operation reads or writes the case base. Enforced dry runs only read.
        destructive: Whether the operation may replace or remove stored cases,
            see `cbrkit.retain.Retainer.destructive` and `cbrkit.maintain.Maintainer.destructive`.
    """

    definition: Definition
    system: System[K, V]
    signature: inspect.Signature
    request: type[BaseModel]
    effect: Effect
    destructive: bool

    @property
    def name(self) -> str:
        """The name of the operation, such as `retrieve`."""
        return self.definition.name

    @property
    def description(self) -> str:
        """The docstring of the method without its sections."""
        return self.definition.description

    @property
    def summary(self) -> str:
        """The first line of the description."""
        return self.description.split("\n")[0]

    @property
    def returns(self) -> type[BaseModel]:
        """The model that documents the result, whose cases are returned as stored."""
        return self.signature.return_annotation

    @property
    def function(self) -> Callable[..., Awaitable[OperationResult[K, V]]]:
        """A typed async function for hosts that derive their schemas from signatures."""

        async def call(*args: Any, **kwargs: Any) -> OperationResult[K, V]:
            return await self.run(self.signature.bind(*args, **kwargs).arguments)

        call.__name__ = call.__qualname__ = self.name
        call.__doc__ = self.description

        return with_signature(call, self.signature)

    def arguments(self, request: _Request) -> dict[str, Any]:
        """Validate a request and return the arguments of the system method."""
        if not isinstance(request, self.request):
            request = self.request.model_validate(request)

        return {key: plain(value) for key, value in request}

    async def run(self, request: _Request, /) -> OperationResult[K, V]:
        """Validate a request and run the operation, returning its cases as stored."""
        return await getattr(self.system, self.name)(**self.arguments(request))

    async def plan(self, request: _Request, /) -> Plan[K, V]:
        """Validate a request and plan its changes for later application."""
        if self.definition.plan is None:
            raise Refused(f"{self.name} does not support planning")

        arguments = self.arguments(request)
        arguments.pop("dry_run", None)

        return await self.definition.plan(self.system, **arguments)


def plain(value: Any) -> Any:
    """The models of the cases of a request as the plain cases that a system takes, leaving out what was not set."""
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_unset=True)

    if isinstance(value, list):
        return [plain(item) for item in value]

    return value


@dataclass(slots=True, frozen=True)
class _Shape:
    """Keep the measure alive and compare by identity, since measures can be unhashable."""

    measure: PairFunc[Any, Float] = field(compare=False)
    ident: int
    max_limit: int
    key_type: type
    families: frozenset[Family] = field(
        default_factory=lambda: frozenset(scope().values())
    )


type _Schema = tuple[inspect.Signature, type[BaseModel]]


@lru_cache(maxsize=32)
def _schemas(shape: _Shape | None = None) -> dict[str, _Schema]:
    """Build the operation schemas once per shape, using JSON objects before resolution."""
    if shape is None:
        query = stored = dict[str, JsonValue]
        key = int | str
        max_limit = None
    else:
        query = model_from_measure(shape.measure)
        stored = model_from_measure(shape.measure, stored=True)
        key = shape.key_type
        max_limit = shape.max_limit

    types: dict[str, _Annotation] = {
        "query": query,
        "solutions": GenericAlias(list, stored),
        "key": key,
        "uses": GenericAlias(
            dict, (str if shape is None else key, Annotated[int, Field(ge=0)])
        ),
    }
    outcome = cast(type[BaseModel], Outcome.__class_getitem__((key, JsonValue)))
    schemas: dict[str, _Schema] = {}

    for definition in OPERATIONS:
        signature = definition._signature(types, outcome, max_limit)
        fields: dict[str, Any] = {
            name: (
                parameter.annotation,
                ...
                if parameter.default is inspect.Parameter.empty
                else parameter.default,
            )
            for name, parameter in signature.parameters.items()
        }
        request = create_model(
            f"{definition.name.title()}Request",
            __config__=ConfigDict(extra="forbid", frozen=True),
            **fields,
        )
        schemas[definition.name] = signature, request

    return schemas


def operations[K, V](system: System[K, V]) -> list[Operation[K, V]]:
    """The operations that a system enables, typed with the models of the cases of its configuration.

    An operation is enabled if the system has the phase that it runs, and for retain and maintain a storage that it can write.
    Systems with the same measure, key type, maximum limit, and extension scope share the models.

    Args:
        system: The system that runs the operations.
    """
    return [
        definition.bind(system)
        for definition in OPERATIONS
        if definition.enabled(system)
    ]


def tool_signature[K, V](
    operation: Operation[K, V] | Definition,
    /,
    *,
    first: inspect.Parameter | None = None,
    **defaults: bool,
) -> inspect.Signature:
    """Adapt an operation for a host that overrides defaults or resolves the system on each call.

    Args:
        operation: A bound operation, or a definition whose cases are JSON objects
            until the resolved system validates them.
        first: The parameter that names the case base for the resolver.
        **defaults: Defaults for flags such as `explain` and `dry_run` where present.

    Examples:
        >>> first = inspect.Parameter("path", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=str)
        >>> signature = tool_signature(RETRIEVE, first=first, explain=True)
        >>> call = signature.bind("cars", key="1")
        >>> call.apply_defaults()
        >>> call.arguments
        {'path': 'cars', 'query': None, 'key': '1', 'limit': None, 'explain': True}
    """
    if isinstance(operation, Operation):
        signature = operation.signature
    else:
        signature, _ = _schemas()[operation.name]

    parameters = [] if first is None else [first]
    parameters.extend(
        parameter.replace(default=defaults[name]) if name in defaults else parameter
        for name, parameter in signature.parameters.items()
    )

    return signature.replace(parameters=parameters)
