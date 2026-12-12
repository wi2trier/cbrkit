"""BM25 sparse embedding provider."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import cast, override

import anyio.to_thread
import bm25s
import Stemmer
from bm25s.tokenization import Tokenized

from ...._shared.models import derive
from ....typing import EmbeddingFunc, SparseVector


def _stopwords(language: str, stopwords: str | Sequence[str] | None) -> str | list[str]:
    if stopwords is None:
        return language

    return stopwords if isinstance(stopwords, str) else list(stopwords)


def tokenize(
    texts: Sequence[str], language: str, stopwords: str | Sequence[str] | None
) -> Tokenized:
    """Tokenize texts with the stemmer and the stopwords of a language.

    Args:
        texts: The texts.
        language: Language of the stemmer, and of the stopwords if they are None.
        stopwords: The stopwords or the language that has them, those of `language` if None.
    """
    return cast(
        Tokenized,
        bm25s.tokenize(
            list(texts),
            stemmer=Stemmer.Stemmer(language).stemWords,
            stopwords=_stopwords(language, stopwords),
            show_progress=False,
        ),
    )


def index(
    texts: Sequence[str], language: str, stopwords: str | Sequence[str] | None
) -> bm25s.BM25:
    """Build the BM25 index of a corpus, or reuse that of an equal corpus built before.

    The most recent indexes are kept, so repeated queries over a casebase do not rebuild it.

    Args:
        texts: The corpus.
        language: Language of the stemmer, and of the stopwords if they are None.
        stopwords: The stopwords or the language that has them, those of `language` if None.
    """
    resolved = _stopwords(language, stopwords)

    return _index(
        tuple(texts),
        language,
        resolved if isinstance(resolved, str) else tuple(resolved),
    )


@lru_cache(maxsize=8)
def _index(
    texts: tuple[str, ...], language: str, stopwords: str | tuple[str, ...]
) -> bm25s.BM25:
    model = bm25s.BM25()
    model.index(tokenize(texts, language, stopwords), show_progress=False)

    return model


@dataclass(slots=True, frozen=True, kw_only=True)
class BM25Encoder(EmbeddingFunc[str, SparseVector]):
    """BM25-based sparse embeddings over the vocabulary of a corpus using
    `bm25s <https://github.com/xhluca/bm25s>`_.

    Produces sparse vectors where each dimension corresponds to a
    vocabulary token of the corpus and the value represents the term frequency.
    The vocabulary is derived from the corpus once, when the function is created.

    Args:
        corpus: The texts whose vocabulary spans the dimensions.
        language: Language for stemming and stopwords.
        stopwords: The stopwords or the language that has them, those of the language if None.

    Examples:
        >>> from cbrkit.aio import run_sync
        >>> embed = BM25Encoder(corpus=["red car", "blue bike"])
        >>> [len(vector) for vector in run_sync(embed(["red bike", "green"]))]
        [2, 0]
    """

    corpus: Sequence[str]
    language: str = "english"
    stopwords: str | Sequence[str] | None = None
    _vocabulary: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        derive(
            self,
            _vocabulary=tokenize(self.corpus, self.language, self.stopwords).vocab
            if self.corpus
            else {},
        )

    @override
    async def __call__(self, values: Sequence[str], /) -> list[SparseVector]:
        if not values:
            return []

        return await anyio.to_thread.run_sync(self._encode, values)

    def _encode(self, values: Sequence[str]) -> list[SparseVector]:
        tokenized = tokenize(values, self.language, self.stopwords)
        tokens = {token_id: token for token, token_id in tokenized.vocab.items()}
        result: list[SparseVector] = []

        for token_ids in tokenized.ids:
            vector: SparseVector = {}

            for token_id in token_ids:
                token = tokens.get(int(token_id))

                if token is not None and token in self._vocabulary:
                    dimension = self._vocabulary[token]
                    vector[dimension] = vector.get(dimension, 0.0) + 1.0

            result.append(vector)

        return result


__all__ = ["BM25Encoder", "index", "tokenize"]
