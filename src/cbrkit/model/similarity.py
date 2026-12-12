"""Similarity values with details, the subclasses of `cbrkit.typing.Sim`.

`SerializedFloat` is the serializable `cbrkit.typing.Float`,
so results keep the details of the values such as `AttributeValueSim` through JSON by their kind.
Every value with local details names them `similarities` and, if it aligns elements, their alignment `mapping`,
a graph adds `edge_similarities` and `edge_mapping` for its edges.
"""

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Annotated

from ..helpers import frozendict
from ..schema import Family, serializable
from ..typing import Sim

__all__ = [
    "Alignment",
    "AttributeValueSim",
    "CritiqueSim",
    "GraphSim",
    "SequenceSim",
    "SerializedFloat",
]


type Alignment[V] = tuple[tuple[V | None, V | None], ...]
"""An alignment of two sequences as pairs of a query and a case element, None for a skipped one."""


type SerializedFloat = float | Annotated[Sim, _VALUES]
"""The `cbrkit.typing.Float` of pydantic models, which keeps detailed similarities through JSON by their kind.

Type checkers treat both as the same type.
Further subclasses of `cbrkit.typing.Sim` serialize once `cbrkit.schema.using` adds them as a `Family("similarity value")`.
"""


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class AttributeValueSim[S: SerializedFloat](Sim):
    """Result of an attribute-value similarity computation with per-attribute scores.

    Args:
        similarities: The local similarities by attribute name.
    """

    similarities: frozendict[str, S]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class CritiqueSim(Sim):
    """Assessment of a case by a language model, see `cbrkit.sim.llm.Critique`.

    Args:
        issues: The problems that the model found.
        model: Name of the language model.
    """

    issues: tuple[str, ...] = ()
    model: str = ""


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class SequenceSim[V, S: SerializedFloat](Sim):
    """Similarity of two sequences with optional local scores and alignment.

    Args:
        similarities: Local similarities of the aligned elements.
        mapping: Alignment of the elements as pairs of a query and a case element, None for a skipped one.
    """

    similarities: tuple[S, ...] | None = None
    # spelled out, since pydantic names a definition after a type alias in JSON Schemas
    mapping: tuple[tuple[V | None, V | None], ...] | None = None


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class GraphSim[K: Hashable = str | int](Sim):
    """Result of a graph similarity computation with node and edge mappings.

    Nodes are the primary elements, so their details use the common names of all similarity values,
    while the edges add their own.

    Args:
        similarities: Similarities of the mapped query nodes as returned by the node similarity,
            so details such as per-attribute scores are kept.
        mapping: Case node keys by query node key.
        edge_similarities: Similarities of the mapped query edges.
        edge_mapping: Case edge keys by query edge key.
        exact: Whether the algorithm proved the mapping to be optimal.

    Unparametrized, the keys are strings or integers, which keeps its JSON Schema finite.
    """

    similarities: frozendict[K, SerializedFloat]
    mapping: frozendict[K, K]
    edge_similarities: frozendict[K, float]
    edge_mapping: frozendict[K, K]
    exact: bool = False


_VALUES = Family(
    "similarity value", (AttributeValueSim, CritiqueSim, SequenceSim, GraphSim)
)
