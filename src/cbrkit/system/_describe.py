"""The description of a case base for a caller that has to query it, see `Description`."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from ..schema import Model, get_metadata, kind_of
from ..sim import Aggregator, AttributeValue
from ..spec import Config, ObservingFunc, Provenance
from ..spec._cases import column, records
from ..spec.pointer import escape
from ..typing import Casebase, JsonEntry

__all__ = ["Attribute", "Description", "describe"]


class Attribute(Model):
    """How a case base compares one attribute of its cases, or for graphs one element.

    Args:
        name: The attribute, nested ones joined by dots such as `owner.city`, or the pointer of a graph element such as `node.name`.
        measure: The measure by its kind and parameters, nested measures included.
        weight: The importance of the attribute in the similarity of its record, None for an element that is none.
        values: The values that the cases hold, if the attribute is categorical.
        bounds: The smallest and largest value that the cases hold, if the attribute is a number.
        decision: Who chose the measure and why, such as `heuristic: numbers are compared linearly`.
    """

    name: str
    measure: Mapping[str, JsonEntry]
    weight: float | None = None
    values: Sequence[JsonEntry] | None = None
    bounds: tuple[JsonEntry, JsonEntry] | None = None
    decision: str = ""


class Description(Model):
    """What a caller needs to know to query a case base, the result of `cbrkit.system.System.describe`.

    Args:
        count: The number of cases, None if the retriever searches the storage itself.
        graphs: Whether the cases are graphs, which a query gives as an inline graph, instead of records.
        measure: The kind of the measure that compares the cases.
        limit: The largest number of cases of a request.
        attributes: The attributes or elements that cases are compared by.
    """

    count: int | None
    graphs: bool
    measure: str
    limit: int
    attributes: Sequence[Attribute]


@dataclass(slots=True, frozen=True)
class _Leaf:
    """A measure of an attribute with its pointer and path, the weight its aggregator gives it, and the values the cases hold."""

    pointer: str
    names: tuple[str, ...]
    measure: object
    weight: float | None
    values: Sequence[Any] | None


def _walk(
    measure: object,
    rows: Sequence[Mapping[str, Any]] | None = None,
    pointer: str = "",
    names: tuple[str, ...] = (),
) -> Iterator[_Leaf]:
    """The measures of the attributes of the attribute-value measures in a measure, those of nested records included.

    Measures that are no attribute-value measure, such as graph measures, are searched through their fields.
    """
    if isinstance(measure, AttributeValue):
        aggregator = measure.aggregator

        for name, child in measure.attributes.items():
            values, nested = column(rows, name)
            at = f"{pointer}/attributes/{escape(name)}"

            if isinstance(child, AttributeValue):
                yield from _walk(child, nested, at, (*names, name))
            else:
                weight = (
                    aggregator.weight(name)
                    if isinstance(aggregator, Aggregator)
                    else None
                )
                yield _Leaf(at, (*names, name), child, weight, values)
    elif is_dataclass(measure) and not isinstance(measure, type):
        for field in fields(measure):
            yield from _walk(
                getattr(measure, field.name),
                pointer=f"{pointer}/{escape(field.name)}",
                names=(*names, field.name),
            )


def _observed(leaf: _Leaf) -> Mapping[str, Any]:
    """The JSON Schema that the measure gives for the values of the cases, empty if it gives none."""
    if leaf.values is None or not isinstance(leaf.measure, ObservingFunc):
        return {}

    return leaf.measure.observe(leaf.values) or {}


def _bounds(observed: Mapping[str, Any]) -> tuple[JsonEntry, JsonEntry] | None:
    match observed.get("examples"):
        case [low, high]:
            return low, high
        case _:
            return None


def _decision(provenance: Provenance | None) -> str:
    """Who decided and why, empty if the decision is not recorded."""
    if provenance is None:
        return ""

    source = provenance.source + (f" {provenance.model}" if provenance.model else "")
    absent = ", absent from the data" if provenance.absent else ""

    return f"{source}: {provenance.reason}{absent}"


def _attribute(config: Config, leaf: _Leaf) -> Attribute:
    observed = _observed(leaf)
    measure = get_metadata(leaf.measure)

    return Attribute(
        name=".".join(leaf.names),
        measure=measure if isinstance(measure, Mapping) else {},
        weight=leaf.weight,
        values=observed.get("enum"),
        bounds=_bounds(observed),
        decision=_decision(config.provenance.get(leaf.pointer)),
    )


def describe(
    config: Config, cases: Casebase[Any, Any] | None, *, limit: int
) -> Description:
    """The attributes of a configuration with their measures, weights, and the values that the cases hold.

    Args:
        config: The specification of the case base.
        cases: The cases, whose values a categorical attribute lists and whose range a number gives, None if they are not at hand.
        limit: The largest number of cases of a request.

    Examples:
        >>> from cbrkit.io import Source
        >>> from cbrkit.spec import infer
        >>> cases = {0: {"price": 1.0}, 1: {"price": 3.0}}
        >>> description = describe(infer(cases, Source(format="json")), cases, limit=10)
        >>> description.measure, [(a.name, a.weight, a.bounds) for a in description.attributes]
        ('attribute_value', [('price', 1.0, (1.0, 3.0))])
    """
    return Description(
        count=None if cases is None else len(cases),
        graphs=config.source.graphs,
        measure=kind_of(type(config.measure)),
        limit=limit,
        attributes=[
            _attribute(config, leaf) for leaf in _walk(config.measure, records(cases))
        ],
    )
