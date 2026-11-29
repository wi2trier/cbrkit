"""Cross-encoder rerank model of sentence-transformers."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import sentence_transformers

from ..._util import load_model
from ...typing import RerankFunc


def _predict(
    model: sentence_transformers.CrossEncoder | str,
    device: str | None,
    pairs: list[tuple[str, str]],
    /,
    **kwargs: Any,
) -> Any:
    return load_model(sentence_transformers.CrossEncoder, model, device).predict(
        pairs, **kwargs
    )


@dataclass(slots=True, frozen=True, kw_only=True)
class CrossEncoder(RerankFunc):
    """Cross-encoder rerank model of [sentence-transformers](https://www.sbert.net/), the scores of `Rerank`.

    A cross-encoder jointly encodes each `(query, document)` pair, which is
    markedly more accurate for re-ranking a retrieved candidate set than a
    bi-encoder that embeds query and documents independently.
    The weights of a model given by name are loaded on the first call,
    once per process for every instance on the same device until `cbrkit.helpers.release`,
    and the pairs are scored in a worker thread.
    Every document is scored, since the model scores them independently, so the limit of a call is ignored.

    Args:
        model: Name of a [cross-encoder model](https://www.sbert.net/docs/cross_encoder/pretrained_models.html)
            or a `CrossEncoder` instance.
        batch_size: Number of pairs scored per forward pass.
        device: Device of a model given by name, such as `"cpu"`, detected if None.
        instruction: Task instruction of an instruction-aware model, its own if None, as `HTTP` sends it.
    """

    model: sentence_transformers.CrossEncoder | str
    batch_size: int = 32
    device: str | None = None
    instruction: str | None = None

    async def __call__(
        self, query: str, documents: Sequence[str], /, limit: int | None = None
    ) -> Mapping[int, float]:
        scores = await asyncio.to_thread(
            _predict,
            self.model,
            self.device,
            [(query, document) for document in documents],
            prompt=self.instruction,
            batch_size=self.batch_size,
        )

        return {index: float(score) for index, score in enumerate(scores)}


__all__ = ["CrossEncoder"]
