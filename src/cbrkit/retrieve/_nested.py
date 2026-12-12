from typing import Annotated

from ..schema import Family, K, S, V
from ..typing import CbrFunc

__all__ = ["NestedRetriever"]

# a classic generic alias, since pydantic would name a `type` alias by its type arguments in JSON Schemas
NestedRetriever = Annotated[CbrFunc[K, V, S], Family("retrieval")]
"""A retriever nested in a member of `cbrkit.retrieve.RETRIEVERS`, which serializes by kind like them.

Its family is named only, so the modules of the retrievers need not import each other."""
