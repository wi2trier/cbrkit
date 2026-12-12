"""sentence-transformers sparse embedding provider."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import anyio.to_thread
import sentence_transformers

from ....typing import EmbeddingFunc, SparseVector
from ..core import Asymmetric
from ..models import encode


@dataclass(slots=True, frozen=True)
class SparseEncoder(Asymmetric, EmbeddingFunc[str, SparseVector]):
    """Sparse embeddings using `sentence-transformers <https://www.sbert.net/>`_ SparseEncoder.

    Wraps any `SparseEncoder` model, including SPLADE variants and other
    sparse embedding models.  Produces sparse vectors where each dimension
    corresponds to a vocabulary token and the value represents the token's
    importance.
    The weights of a model given by name are loaded on the first call,
    once per process for every instance on the same device until `cbrkit.sim.embed.models.release`, so its `queries` share them.
    Queries and documents are encoded with the encoders and prompts of the model,
    such as the lighter query encoder of an inference-free model, or with the prefixes of `Asymmetric` if set.

    Args:
        model: Either the name of a sparse model (e.g.,
            `"naver/splade-cocondenser-ensembledistil"`) or a
            `SparseEncoder` instance.
        batch_size: Batch size for encoding.
        show_progress_bar: Whether to show a progress bar.
        device: Device of a model given by name, such as `"cpu"`, detected if None.
    """

    model: str | sentence_transformers.SparseEncoder
    batch_size: int = 32
    show_progress_bar: bool | None = None
    device: str | None = None

    @override
    async def __call__(self, values: Sequence[str], /) -> Sequence[SparseVector]:
        if not values:
            return []

        return await anyio.to_thread.run_sync(self._encode, values)

    def _encode(self, values: Sequence[str]) -> Sequence[SparseVector]:
        embeddings = encode(
            sentence_transformers.SparseEncoder,
            self.model,
            self.device,
            self.input_type,
            list(values),
            prompt=self.prefix or None,
            batch_size=self.batch_size,
            show_progress_bar=self.show_progress_bar,
            convert_to_sparse_tensor=True,
        )

        # Convert 2D sparse COO tensor to list of {token_id: weight}
        coalesced = embeddings.coalesce()
        indices = coalesced.indices()  # [2, nnz]
        weights = coalesced.values()  # [nnz]

        result: list[SparseVector] = [{} for _ in values]

        for idx in range(indices.shape[1]):
            row = int(indices[0, idx])
            col = int(indices[1, idx])
            val = float(weights[idx])
            if val != 0.0:
                result[row][col] = val

        return result


__all__ = ["SparseEncoder"]
