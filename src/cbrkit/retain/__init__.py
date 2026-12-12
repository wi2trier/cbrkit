"""Retain phase: storing the solutions that revise accepted in the case base.

Revise assesses solutions and retain stores those it accepted, without assessing them again,
so a `Retainer` follows a `cbrkit.revise.Reviser` and a `cbrkit.reuse.Reuser`, see `cbrkit.system.System.cycle`.
It is a pure planner that serializes in the `retain` section of a `cbrkit.spec.Config`:
`Retainer.plan` plans the changes of the case base, additions of solutions or merges with the stored cases they duplicate,
as one `cbrkit.model.Changes` of typed changes with their reasons,
and `cbrkit.model.replan` applies them as one mutation of a storage implementing `cbrkit.typing.Storage`,
the protocol of the storages of `cbrkit.indexable` that allocate the keys of new cases.
The storage applies changes only if it still holds the cases they were planned on,
so concurrent runs never overwrite each other, and a refused run is planned again.
Retained cases are immediately visible to runs that read the storage,
such as `cbrkit.cycle.run_query(storage, query, ...)` or the retrievers of the database storages.
A `partition` keeps groups of cases apart, so a solution only duplicates the stored cases of its own group.
Maintaining the whole case base, such as removing cases by competence, is a separate activity, see `cbrkit.maintain`.

Example:
    >>> import asyncio
    >>> from cbrkit.cycle import run_query_sync
    >>> from cbrkit.indexable import InMemory
    >>> from cbrkit.model import replan
    >>> from cbrkit.revise import Reviser
    >>> from cbrkit.sim.generic import Equality
    >>> from cbrkit.typing import Batch
    >>> storage = InMemory({0: "a", 1: "b"}, key_type=int)
    >>> accepted = run_query_sync({"x": "a", "y": "c"}, "a", Reviser(measure=Equality(), min_similarity=1.0))
    >>> changes = asyncio.run(replan(Retainer(measure=Equality()).plan, storage, [Batch(accepted.casebase, accepted.query)]))
    >>> [(change.op, change.key, change.value) for change in changes.items]
    [('add', 2, 'a')]
"""

from ._retainer import Retainer

__all__ = ["Retainer"]
