"""
**[🌟 GitHub Project 🌟](https://github.com/wi2trier/cbrkit)**

.. include:: ../../README.md
   :start-after: <!-- PDOC_START -->

"""

import logging
from typing import TYPE_CHECKING

from ._lazy import EXTRAS

if TYPE_CHECKING:
    from . import (
        adapt,
        aio,
        cli,
        cycle,
        errors,
        eval,
        helpers,
        indexable,
        io,
        limits,
        maintain,
        model,
        parallel,
        retain,
        retrieve,
        reuse,
        revise,
        schema,
        sim,
        spec,
        system,
        typing,
    )

__all__ = [
    "adapt",
    "aio",
    "cli",
    "cycle",
    "errors",
    "eval",
    "helpers",
    "indexable",
    "io",
    "limits",
    "maintain",
    "model",
    "parallel",
    "retain",
    "retrieve",
    "reuse",
    "revise",
    "schema",
    "sim",
    "spec",
    "system",
    "typing",
]

logging.getLogger(__name__).addHandler(logging.NullHandler())

if not TYPE_CHECKING:
    __getattr__ = EXTRAS.lazy(__name__, submodules=__all__)
