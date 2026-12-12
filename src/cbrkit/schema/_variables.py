"""Classic type variables of the generic aliases that pydantic names without their type arguments in JSON Schemas.

A `type` alias such as `type Measure[V, S] = ...` would show up as `Measure_V_S_`,
so the aliases of the families, `cbrkit.sim.Measure` and `cbrkit.adapt.Adaptation`, are assigned classic generic aliases of these.
"""

from typing import TypeVar

from ..typing import Float

__all__ = ["K", "S", "T", "V"]

T = TypeVar("T")
K = TypeVar("K")
V = TypeVar("V")
S = TypeVar("S", bound=Float, default=float)
