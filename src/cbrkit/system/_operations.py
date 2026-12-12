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
and the flags `read_only` and `destructive` that mark the operations that write the case base
and those that may replace or remove stored cases, both unless the limits of the system enforce a dry run.
`request` is the argument model shared by execution and planning.

Example:
    >>> import asyncio
    >>> from cbrkit.indexable import InMemory
    >>> from cbrkit.io import Source
    >>> from cbrkit.spec import infer
    >>> cases = {0: {"price": 10.0}, 1: {"price": 20.0}}
    >>> system = System.from_config(infer(cases, Source(format="json")), InMemory(cases, key_type=int))
    >>> describe, retrieve = operations(system)[:2]
    >>> describe.name, retrieve.name, retrieve.read_only, retrieve.destructive
    ('describe', 'retrieve', True, False)
    >>> [attribute.name for attribute in asyncio.run(describe.run({})).attributes]
    ['price']
    >>> [hit.key for hit in asyncio.run(retrieve.run({"query": {"price": 18.0}, "limit": 1})).hits]
    [1]
"""

import inspect
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field, make_dataclass
from functools import lru_cache
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, create_model

from .._shared.docstrings import parse_docstring, with_signature
from .._shared.models import Runtime
from ..errors import Refused
from ..maintain import Maintainer
from ..model import Changes, Hit, Review, SerializedFloat
from ..retain import Retainer
from ..spec import Config, case_model
from ..typing import Add, Remove, Update
from ._describe import Description
from .core import Outcome, Plan, System

__all__ = [
    "OPERATIONS",
    "Definition",
    "Method",
    "Operation",
    "operations",
    "plain",
]


class Method(Protocol):
    """A method of `System` that runs an operation, bound to a system or not."""

    @property
    def __name__(self) -> str: ...

    def __call__(
        self, *args: Any, **kwargs: Any
    ) -> Coroutine[Any, Any, Outcome[Any, Any] | Description]: ...


type Planner = Retainer[Any, Any] | Maintainer[Any, Any]
"""What plans the changes that an operation writes."""

type Planning = Callable[..., Coroutine[Any, Any, Plan[Any, Any]]]
"""A method of `System` that plans the changes of an operation without writing them, bound to a system or not."""


def _always(system: System[Any, Any]) -> bool:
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
    def writes(self) -> bool:
        """Whether the operation may write the case base."""
        return self.planner is not None

    @property
    def reviewed(self) -> bool:
        """Whether the changes of the operation can be planned and reviewed before they are applied."""
        return self.plan is not None

    @property
    def description(self) -> str:
        """The docstring of the method without its sections."""
        return parse_docstring(inspect.getdoc(self.method) or "")[0]

    @property
    def returns(self) -> type[BaseModel]:
        """The model that the method declares as its result."""
        return inspect.signature(self.method).return_annotation

    @property
    def outcome(self) -> bool:
        """Whether the result is an `Outcome` of cases, and not a model of its own such as `Description`."""
        return issubclass(self.returns, Outcome)

    def parameters(self, types: Mapping[str, Any]) -> list[inspect.Parameter]:
        """The parameters of the method without `self`, annotated with the descriptions of its arguments.

        Args:
            types: Types that replace the annotations of the parameters of their names,
                optional ones if the parameter defaults to None.

        Examples:
            >>> from typing import get_args
            >>> parameters = OPERATIONS[1].parameters({"query": dict})
            >>> kind, field = get_args(parameters[0].annotation)
            >>> kind, field.description
            (dict | None, 'The query, attributes that are left out do not count.')
        """
        docs = parse_docstring(inspect.getdoc(self.method) or "")[1]
        parameters: list[inspect.Parameter] = []

        for parameter in list(inspect.signature(self.method).parameters.values())[1:]:
            kind: Any = types.get(parameter.name, parameter.annotation)

            if parameter.default is None and parameter.name in types:
                kind = kind | None

            parameters.append(
                parameter.replace(
                    annotation=Annotated[
                        kind, Field(description=docs.get(parameter.name))
                    ]
                )
            )

        return parameters

    def bind(self, system: System[Any, Any]) -> Operation:
        """Bind to a system and its schema.

        Raises:
            cbrkit.errors.Refused: If the operation is not enabled for the system, which lacks its phase or cannot write its storage.
        """
        if not self.enabled(system):
            raise Refused(f"The case base does not enable {self.name}")

        config = system.specification
        typed = _typed(
            _Shape(config, id(config), system.limits.max_limit, system.key_type)
        )[self.name]
        planner = None if self.planner is None else self.planner(system)
        read_only = planner is None or system.limits.dry_run

        return Operation(
            definition=self,
            system=system,
            signature=typed.signature,
            request=typed.request,
            read_only=read_only,
            destructive=not read_only and planner is not None and planner.destructive,
        )


OPERATIONS: tuple[Definition, ...] = (
    Definition(method=System.describe),
    Definition(method=System.retrieve, ranks=True, hits=True),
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
class Operation:
    """An operation of a system, a typed async function that runs a method of `System`.

    Args:
        definition: What the operation is.
        system: The system that runs the operation.
        signature: The parameters and return annotation for tools generated from the operation.
        request: The model of the arguments, which rejects unknown ones, named after the operation, such as `RetrieveRequest`.
        read_only: Whether the operation leaves the case base unchanged, which a dry run that the limits of the system enforce does.
        destructive: Whether the operation may replace or remove stored cases,
            see `cbrkit.retain.Retainer.destructive` and `cbrkit.maintain.Maintainer.destructive`.
    """

    definition: Definition
    system: System[Any, Any]
    signature: inspect.Signature
    request: type[BaseModel]
    read_only: bool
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
    def function(
        self,
    ) -> Callable[..., Coroutine[Any, Any, Outcome[Any, Any] | Description]]:
        """A typed async function for hosts that derive their schemas from signatures."""

        async def call(*args: Any, **kwargs: Any) -> Outcome[Any, Any] | Description:
            return await self.run(self.signature.bind(*args, **kwargs).arguments)

        call.__name__ = call.__qualname__ = self.name
        call.__doc__ = self.description

        return with_signature(call, self.signature)

    def _arguments(self, request: BaseModel | Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: plain(value) for key, value in self.request.model_validate(request)
        }

    async def run(
        self, request: BaseModel | Mapping[str, Any], /
    ) -> Outcome[Any, Any] | Description:
        """Validate a request and run the operation, returning its cases as stored."""
        return await getattr(self.system, self.name)(**self._arguments(request))

    async def plan(self, request: BaseModel | Mapping[str, Any], /) -> Plan[Any, Any]:
        """Validate a request and plan its changes for later application."""
        if self.definition.plan is None:
            raise Refused(f"{self.name} does not support planning")

        arguments = self._arguments(request)
        arguments.pop("dry_run", None)

        return await self.definition.plan(self.system, **arguments)


def _concrete(generic: type[BaseModel], **fields: Any) -> type[BaseModel]:
    """The model `generic` with concrete types of its fields, named like it, whose type arguments the fields leave out."""
    return create_model(generic.__name__, __base__=generic, **fields)


def _record(generic: type, **fields: Any) -> type:
    """The dataclass `generic` with concrete types of some fields, named like it and documented by it.

    Like `_concrete`, it keeps the type arguments out of the names of OpenAPI and MCP schemas,
    which pydantic derives from the arguments of a generic dataclass and cannot be renamed.
    """
    concrete = make_dataclass(
        generic.__name__,
        list(fields.items()),
        bases=(generic,),
        kw_only=True,
        frozen=True,
    )
    concrete.__doc__ = generic.__doc__

    return concrete


def _outcome(key: type, case: type[BaseModel]) -> type[BaseModel]:
    """The `Outcome` with the cases of a specification, of concrete models named like their classes.

    A parametrized generic model would be named with its type arguments in OpenAPI and MCP schemas,
    such as `Hit_int_Case_Float_`.
    """
    change = (
        _record(Add, key=key | None, value=case)
        | _record(Update, key=key, value=case)
        | _record(Remove, key=key)
    )
    hit = _record(Hit, key=key, value=case, score=SerializedFloat)
    review = _concrete(Review, key=(Annotated[Any, Runtime(key)], ...))
    changes = _concrete(
        Changes,
        items=(
            Sequence[Annotated[Any, Runtime(change), Field(discriminator="op")]],
            (),
        ),
        reviews=(Sequence[Annotated[Any, Runtime(review)]], ()),
    )

    return _concrete(
        Outcome,
        hits=(Sequence[Annotated[Any, Runtime(hit)]], ()),
        changes=(changes | None, None),
    )


def plain(value: Any) -> Any:
    """The models of the cases of a request as the plain cases that a system takes, leaving out what was not set."""
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_unset=True)

    if isinstance(value, list):
        return [plain(item) for item in value]

    return value


@dataclass(slots=True, frozen=True)
class _Shape:
    """What the models of the operations derive from: a configuration by its identity, the maximal limit, and the type of the keys.

    The cache keeps the configuration alive, so its identity stays unique.
    The systems of a loaded case base share their configuration, see `System.from_loaded`.
    """

    config: Config = field(compare=False)
    ident: int
    max_limit: int
    key_type: type


@dataclass(slots=True, frozen=True, kw_only=True)
class _Typed:
    """The typed signature and request model of an operation."""

    signature: inspect.Signature
    request: type[BaseModel]


@lru_cache(maxsize=32)
def _typed(shape: _Shape) -> dict[str, _Typed]:
    """The typed signatures of every operation, built once for the systems of a configuration since pydantic models are costly to create."""
    stored = case_model(shape.config, stored=True)
    types: dict[str, Any] = {
        "query": case_model(shape.config),
        # solutions are stored, so they may hold attributes without a measure
        "solutions": list[Annotated[Any, Runtime(stored)]],
        "limit": Annotated[int, Field(ge=1, le=shape.max_limit)],
        "key": shape.key_type,
        "uses": dict[
            Annotated[Any, Runtime(shape.key_type)], Annotated[int, Field(ge=0)]
        ],
    }
    outcomes = {False: _outcome(shape.key_type, stored), True: _outcome(int, stored)}

    return {
        definition.name: _signature(definition, types, outcomes[definition.positions])
        for definition in OPERATIONS
    }


def operations(system: System[Any, Any]) -> list[Operation]:
    """The operations that a system enables, typed with the models of the cases of its configuration.

    An operation is enabled if the system has the phase that it runs, and for retain and maintain a storage that it can write.
    The models are built once for the systems that share a configuration and the limit, which a host may call it for every request.

    Args:
        system: The system that runs the operations.
    """
    return [
        definition.bind(system)
        for definition in OPERATIONS
        if definition.enabled(system)
    ]


def _signature(
    definition: Definition, types: Mapping[str, Any], outcome: type[BaseModel]
) -> _Typed:
    """The typed signature of a method of `System` without its `self`."""
    parameters = definition.parameters(types)
    # an operation that declares no outcome of cases returns its own model
    returns = (
        create_model(f"{definition.name.title()}Outcome", __base__=outcome)
        if definition.outcome
        else definition.returns
    )
    fields: dict[str, Any] = {
        parameter.name: (
            parameter.annotation,
            ... if parameter.default is inspect.Parameter.empty else parameter.default,
        )
        for parameter in parameters
    }

    return _Typed(
        signature=inspect.Signature(parameters, return_annotation=returns),
        request=create_model(
            f"{definition.name.title()}Request",
            __config__=ConfigDict(extra="forbid", frozen=True),
            **fields,
        ),
    )
