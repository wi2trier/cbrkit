"""pydantic-ai embedding provider."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import batched, chain
from typing import override

import numpy as np
from pydantic_ai.embeddings import Embedder, EmbeddingSettings

from ....aio import gather
from ....typing import EmbeddingFunc, NumpyArray
from ..core import Asymmetric


@dataclass(slots=True, frozen=True)
class PydanticAI(Asymmetric, EmbeddingFunc[str, NumpyArray]):
    """Embeddings using pydantic-ai's Embedder interface.

    The texts are sent in requests of at most `batch_size` texts, `concurrency` of them at a time,
    behind the prefixes of `Asymmetric`, with the input type for the providers that embed queries otherwise.

    Args:
        embedder: The pydantic-ai embedder.
        batch_size: Most texts of one request, OpenAI accepts 2048.
        concurrency: Most requests at a time.
        settings: Passed to every request, such as `truncate`, `dimensions` or `extra_body`.
        max_input_tokens: Cuts longer texts client-side by counting their tokens with the model,
            for providers that do not truncate themselves, unless they cannot count tokens.
            If None, the model's own limit if it reports one (OpenAI's 8192), else sent as they are.
    """

    embedder: Embedder = field(repr=False)
    batch_size: int = 2048
    concurrency: int = 4
    settings: EmbeddingSettings | None = None
    max_input_tokens: int | None = None

    @override
    async def __call__(self, values: Sequence[str], /) -> Sequence[NumpyArray]:
        if not values:
            return []

        if self.prefix:
            values = [self.prefix + text for text in values]

        limit = self.max_input_tokens or await self.embedder.max_input_tokens()

        if limit is not None:
            values = await gather(
                lambda text: self._fit(text, limit), values, limit=self.concurrency
            )

        async def embed(batch: Sequence[str]) -> list[NumpyArray]:
            res = await self.embedder.embed(
                batch, input_type=self.input_type, settings=self.settings
            )

            return [np.array(x) for x in res.embeddings]

        results = await gather(
            embed, batched(values, self.batch_size), limit=self.concurrency
        )

        return list(chain.from_iterable(results))

    async def _fit(self, text: str, limit: int) -> str:
        """The text cut until the model counts at most `limit` tokens of it, as it is if the model cannot count."""
        # a token covers at least one byte, so shorter texts fit uncounted
        if len(text.encode()) <= limit:
            return text

        try:
            tokens = await self.embedder.count_tokens(text)

            while tokens > limit:
                text = text[: len(text) * limit // tokens]
                tokens = await self.embedder.count_tokens(text)
        except NotImplementedError:
            return text

        return text


__all__ = ["PydanticAI"]
