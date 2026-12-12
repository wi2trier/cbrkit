"""Serialized forms and JSON Schemas derived from classes and their docstrings.

Descriptions come from Google-style docstrings,
the summary of a class or function and the `Args` section for its parameters,
so the code stays the only source of the schemas offered to users and language models.

A family of classes (`Family`) serializes each member with a `kind` discriminator,
the name of its class in snake case (`kind_of`), such as `geometric_mean` for `GeometricMean`.
Its members are frozen, keyword-only `serializable` dataclasses,
and annotating a field with the family lets pydantic validate and dump any member.

`get_metadata` records the name and serialized configuration of any function, such as in the steps of a result.

Configurable fields follow one rule, so every field has a single JSON Schema shape:
- Behaviour is an object of a kind of a family, such as a measure, a pooling function or a vector metric,
  also when it has no parameters (`Mean()`), and its default comes from a `default_factory`, never None or a string.
- A mode is a `Literal`, a closed and parameterless switch that the owning class interprets itself.
  A two-valued switch is a `bool`, and parameters that only one value needs make that value an object.
- A reference is a `str` that names something outside the configuration,
  such as a model, a `HostFunction` of the host, a table, a column or a path.
- A field has one form and a concept one vocabulary, so a field never accepts a union of these.
None stays allowed where it switches a feature off, such as a missing duplicate threshold.
"""

from .._shared.family import Family, kind_of, using
from .._shared.host import HostFunction, get_name
from .._shared.models import Derived, Model, PythonOnly, derive, serializable
from ._metadata import get_metadata
from ._models import SerializedAs, Unit, extend
from ._variables import K, S, T, V

__all__ = [
    "Derived",
    "Family",
    "HostFunction",
    "K",
    "Model",
    "PythonOnly",
    "S",
    "SerializedAs",
    "T",
    "Unit",
    "V",
    "derive",
    "extend",
    "get_metadata",
    "get_name",
    "kind_of",
    "serializable",
    "using",
]
