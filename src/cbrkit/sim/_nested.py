from typing import Annotated

from ..schema import Family, S, V
from ..typing import SimFunc

__all__ = ["NestedMeasure"]

# a classic generic alias, since pydantic would name a `type` alias by its type arguments in JSON Schemas
NestedMeasure = Annotated[SimFunc[V, S], Family("measure")]
"""A measure nested in a member of `cbrkit.sim.MEASURES`, which serializes by kind like them,
see `cbrkit.sim.Measure` for fields elsewhere.

Its family is named only, so the modules of the measures need not import each other."""
