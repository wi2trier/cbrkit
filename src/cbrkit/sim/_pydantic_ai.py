"""Language models of Pydantic AI as generation functions, requires the `pydantic-ai` extra."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_ai.models import Model

from ..typing import GenerationFunc

__all__ = ["PydanticAI"]


@dataclass(slots=True, frozen=True)
class PydanticAI(GenerationFunc):
    """Generates a structured response for every prompt with a Pydantic AI model, running the prompts concurrently.

    A model given by name or instance gets a plain agent per call,
    so a name reads the keys and endpoints of its provider when it is called.

    Args:
        model: Pydantic AI model identifier, such as `anthropic:claude-sonnet-4-6`,
            with keys and endpoints from the environment variables of the provider,
            a configured `Model`, or an `Agent` whose output type each call overrides.

    Examples:
        >>> from pydantic import BaseModel
        >>> class Answer(BaseModel):
        ...     score: float
        >>> answers = asyncio.run(PydanticAI("test")(["a", "b"], Answer))
        >>> [type(answer).__name__ for answer in answers]
        ['Answer', 'Answer']
    """

    model: str | Model | Agent[None, object]

    async def __call__[T](
        self, prompts: Sequence[str], response_type: type[T], /
    ) -> Sequence[T]:
        agent = self.model if isinstance(self.model, Agent) else Agent(self.model)
        results = await asyncio.gather(
            *(agent.run(prompt, output_type=response_type) for prompt in prompts)
        )

        return [result.output for result in results]
