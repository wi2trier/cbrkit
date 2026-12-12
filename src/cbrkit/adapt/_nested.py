from typing import Annotated

from ..schema import Family, V
from ..typing import AdaptationFunc

__all__ = ["NestedAdaptation"]

# a classic generic alias, since pydantic would name a `type` alias by its type arguments in JSON Schemas
NestedAdaptation = Annotated[AdaptationFunc[V], Family("adaptation")]
"""An adaptation nested in a member of `cbrkit.adapt.ADAPTATIONS`, which serializes by kind like them,
see `cbrkit.adapt.Adaptation` for fields elsewhere.

Its family is named only, so the modules of the adaptations need not import each other."""
