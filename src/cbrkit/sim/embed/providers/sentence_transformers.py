"""sentence-transformers dense embedding provider."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, override

import anyio.to_thread
from sentence_transformers import SentenceTransformer

from ....typing import EmbeddingFunc, NumpyArray
from ..core import Asymmetric
from ..models import encode


@dataclass(slots=True, frozen=True)
class SentenceTransformers(Asymmetric, EmbeddingFunc[str, NumpyArray]):
    """Semantic similarity using [sentence-transformers](https://www.sbert.net/)

    The weights of a model given by name are loaded on the first call,
    once per process for every instance on the same device until `cbrkit.sim.embed.models.release`, so its `queries` share them.
    Queries and documents are encoded with the prompts of the model, or with the prefixes of `Asymmetric` if set.

    Args:
        model: Either the name of a [pretrained model](https://www.sbert.net/docs/pretrained_models.html)
            or a `SentenceTransformer` model instance.
        batch_size: Number of texts encoded per forward pass.
        show_progress_bar: Whether to show a progress bar.
        precision: Precision of the embeddings.
        truncate_dim: Dimension to truncate the embeddings to, all if None.
        normalize_embeddings: Whether to normalize the embeddings to unit length.
        device: Device of a model given by name, such as `"cpu"`, detected if None.
    """

    model: str | SentenceTransformer
    batch_size: int = 32
    show_progress_bar: bool | None = None
    precision: Literal["float32", "int8", "uint8", "binary", "ubinary"] = "float32"
    truncate_dim: int | None = None
    normalize_embeddings: bool = False
    device: str | None = None

    @override
    async def __call__(self, values: Sequence[str], /) -> Sequence[NumpyArray]:
        if not values:
            return []

        return await anyio.to_thread.run_sync(self._encode, values)

    def _encode(self, values: Sequence[str]) -> Sequence[NumpyArray]:
        vecs = encode(
            SentenceTransformer,
            self.model,
            self.device,
            self.input_type,
            list(values),
            prompt=self.prefix or None,
            convert_to_numpy=True,
            batch_size=self.batch_size,
            show_progress_bar=self.show_progress_bar,
            precision=self.precision,
            truncate_dim=self.truncate_dim,
            normalize_embeddings=self.normalize_embeddings,
        )

        return list(vecs)


__all__ = ["SentenceTransformers"]
