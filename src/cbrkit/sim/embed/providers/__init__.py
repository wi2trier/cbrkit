"""Embedding providers (one optional module per provider), exported by `cbrkit.sim.embed`.

The providers are thin wrappers of their SDKs and keep the names and literals of their parameters,
such as `truncate` and `input_type`, so the documentation of each SDK applies as it is.
"""

from typing import TYPE_CHECKING

from ...._lazy import EXTRAS

if TYPE_CHECKING:
    from . import bm25, pydantic_ai, sentence_transformers, sparse_encoder

__all__ = ["bm25", "pydantic_ai", "sentence_transformers", "sparse_encoder"]

if not TYPE_CHECKING:
    __getattr__ = EXTRAS.lazy(__name__, submodules=__all__)
