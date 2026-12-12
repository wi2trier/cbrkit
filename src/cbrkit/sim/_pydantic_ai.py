"""Language models of Pydantic AI as generation functions, requires the `pydantic-ai` extra."""

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_ai.models import Model

from ..aio import gather
from ..typing import GenerationFunc

__all__ = ["PydanticAI"]


@dataclass(slots=True, frozen=True)
class PydanticAI(GenerationFunc):
    """Generates a structured response for every prompt with a Pydantic AI model, running `concurrency` prompts at a time.

    A model given by name or instance gets a plain agent per call,
    so a name reads the keys and endpoints of its provider when it is called.

    Args:
        model: Pydantic AI model identifier, such as `anthropic:claude-sonnet-4-6`,
            with keys and endpoints from the environment variables of the provider,
            a configured `Model`, or an `Agent` whose output type each call overrides.
        concurrency: Most prompts at a time.

    Examples:
        >>> import asyncio
        >>> from pydantic import BaseModel
        >>> class Answer(BaseModel):
        ...     score: float
        >>> answers = asyncio.run(PydanticAI("test")(["a", "b"], Answer))
        >>> [type(answer).__name__ for answer in answers]
        ['Answer', 'Answer']
    """

    model: str | Model | Agent[None, object]
    concurrency: int = 4

    @property
    def name(self) -> str:
        """The identifier of the model, empty for an agent without one."""
        model = self.model.model if isinstance(self.model, Agent) else self.model

        if model is None:
            return ""

        return model if isinstance(model, str) else model.model_name

    async def __call__[T](
        self, prompts: Sequence[str], response_type: type[T], /
    ) -> Sequence[T]:
        agent = self.model if isinstance(self.model, Agent) else Agent(self.model)
        results = await gather(
            lambda prompt: agent.run(prompt, output_type=response_type),
            prompts,
            limit=self.concurrency,
        )

        return [result.output for result in results]
