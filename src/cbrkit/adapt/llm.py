"""Adaptation by a language model of the host, see `Rewrite`."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, override

from pydantic import JsonValue

from .._shared.aio import invoke_counted
from .._shared.family import adapter
from ..aio import run_sync
from ..helpers import BatchFunc, replace_attributes
from ..schema import SerializedAs, serializable
from ..sim.llm import LanguageModel, prompt
from ..typing import GenerationFunc, solution, with_solution

__all__ = ["Rewrite"]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Rewrite[V](BatchFunc[V, V]):
    """Adapts the solution of a case to a query with a language model.

    The model gets the same prompt for every pair: the instructions followed by the context, the query, and the case as JSON.
    With `attributes`, or for a mapping, it answers with the new values of the attributes it may change by name,
    and all others keep the values of the solution.
    Otherwise it answers with the whole solution as structured output of its type, such as a dataclass or a pydantic model.
    A split `cbrkit.typing.Case` keeps its problem, see `cbrkit.reuse.Reuser`.
    The adaptation is synchronous like every adaptation and waits for the language model with `cbrkit.aio.run_sync`.

    Args:
        model: Generates the new solutions, any `cbrkit.typing.GenerationFunc` in Python
            and a `LanguageModel`, its name, when serialized, see the providers section of `cbrkit.spec`.
        instructions: How to adapt a solution to the query.
        attributes: Attributes that the model may change, all attributes of a mapping or the whole solution if None.
        context: Further values the model needs, such as the tools that a plan may use.

    Examples:
        >>> async def writer(prompts, response_type):
        ...     return [{"price": 20, "color": "red"} for _ in prompts]
        >>> rewrite = Rewrite(model=writer, instructions="Match the price.", attributes=["price"])
        >>> rewrite({"price": 30, "color": "blue"}, {"price": 20})
        {'price': 20, 'color': 'blue'}
        >>> from cbrkit.typing import Case
        >>> async def planner(prompts, response_type):
        ...     return [response_type("walk") for _ in prompts]
        >>> rewrite = Rewrite(model=planner, instructions="Plan the trip.")
        >>> rewrite(Case(problem="park", solution="drive"), Case(problem="beach"))
        Case(problem='park', solution='walk')
    """

    model: Annotated[GenerationFunc, SerializedAs(LanguageModel)]
    instructions: str
    attributes: Sequence[str] | None = None
    context: Mapping[str, JsonValue] = field(default_factory=dict)

    @override
    def batch(self, pairs: Sequence[tuple[V, V]], /) -> Sequence[V]:
        if not pairs:
            return []

        solutions = [solution(case) for case, _ in pairs]
        partial = self.attributes is not None or all(
            isinstance(value, Mapping) for value in solutions
        )
        groups: dict[type[Any], list[int]] = defaultdict(list)

        for idx, value in enumerate(solutions):
            if partial:
                # a solution that cannot be copied with other attributes fails before the model is called
                replace_attributes(value, {})
            elif value is None:
                raise TypeError("A solution that is None has no type to answer with")

            groups[dict[str, JsonValue] if partial else type(value)].append(idx)

        prompts = [
            prompt(self.instructions, **self.context, query=query, case=case)
            for case, query in pairs
        ]
        responses: list[Any] = [None] * len(pairs)

        # one call at a time, so the concurrency bound of the model holds across the groups
        for response_type, indices in groups.items():
            answers = run_sync(
                invoke_counted(
                    self.model, [prompts[idx] for idx in indices], response_type
                )
            )

            for idx, answer in zip(indices, answers, strict=True):
                responses[idx] = answer

        return [
            with_solution(case, self._apply(value, response) if partial else response)
            for (case, _), value, response in zip(
                pairs, solutions, responses, strict=True
            )
        ]

    def _apply(self, value: Any, response: Mapping[str, Any]) -> Any:
        allowed = self.attributes if self.attributes is not None else list(value)
        updates = {name: item for name, item in response.items() if name in allowed}

        if isinstance(value, Mapping):
            return replace_attributes(value, updates)

        # the answer holds JSON values, which the type of the solution validates
        solution = adapter(type(value))

        return solution.validate_python({**solution.dump_python(value), **updates})
