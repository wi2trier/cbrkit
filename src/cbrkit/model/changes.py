"""Changes that retain, maintenance, and applications make to a storage, see `Changes`.

Planning is pure: a planner such as `cbrkit.maintain.Maintainer.plan` takes the stored cases and the inputs of a run
and returns the `Changes`, which `apply` writes as one mutation of a storage
if it still holds the cases that the changes were planned on.
`replan` reads the storage, plans, and applies, planning again on a conflict.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Concatenate, Literal

from pydantic import Field

from .._patch import retry_conflicts
from ..aio import to_thread
from ..schema import Model, serializable
from ..typing import Add, Casebase, Edit, Index, Patch, Remove, Storage, Update

__all__ = [
    "Category",
    "Changes",
    "Planner",
    "Review",
    "apply",
    "replan",
]

for _record in (Add, Update, Remove):
    _ = serializable(_record)

type Category = Literal["pivotal", "spanning", "support", "auxiliary"]
"""Competence category of a case after Smyth and Keane (1995), see `cbrkit.maintain`."""


class Review[K](Model):
    """The review of a stored case: its value for the competence of the case base and its consistency.

    Args:
        key: Key of the case.
        category: Competence category after Smyth and Keane (1995).
        coverage: Number of cases that the case solves, itself included.
        reachability: Number of cases that solve the case, itself included.
        uses: How often the host used the case, None if unknown.
        consistency: Mean similarity of the solution of the case to those of the cases that solve it,
            None if not assessed or no other case solves it.
    """

    key: K
    category: Category
    coverage: int
    reachability: int
    uses: int | None = None
    consistency: float | None = None


class Changes[K, V](Model):
    """The changes of one run, such as of retain, maintenance, or a write of an application, as a serializable report.

    Args:
        items: Additions, updates, and removals, each with its reason.
            A merge of duplicates is an update of the case that keeps the merged value
            and a removal of every other duplicate.
        reviews: Review of the stored cases that the changes are based on,
            empty unless a maintenance run assesses their competence.
        applied: Whether the changes were made, which a dry run leaves out.
    """

    items: tuple[Annotated[Edit[K, V], Field(discriminator="op")], ...] = ()
    reviews: tuple[Review[K], ...] = ()
    applied: bool = False

    def patch(
        self, expected: Casebase[K, V] | None, partial: bool = False
    ) -> Patch[K, V]:
        """The mutation of the changes, as `cbrkit.typing.Storage.patch_index` takes it.

        Args:
            expected: The stored cases that the changes were planned on, None to skip the check.
            partial: Whether `expected` holds only the cases that the changes were planned on, see `cbrkit.typing.Patch`.

        Raises:
            ValueError: If the changes change a case twice.

        Examples:
            >>> Changes[int, str](items=[Add(value="c", reason="new"), Remove(key=0, reason="old")]).patch(None)
            Patch(upsert={}, delete=[0], add=['c'], insert={}, expected=None, partial=False)
        """
        keys = [change.key for change in self.items if change.key is not None]

        if len(set(keys)) != len(keys):
            raise ValueError("The changes change a case twice")

        upsert: dict[K, V] = {}
        delete: list[K] = []
        add: list[V] = []
        insert: dict[K, V] = {}

        for change in self.items:
            match change:
                case Add(key=None):
                    add.append(change.value)
                case Add(key=key) if key is not None:
                    insert[key] = change.value
                case Update():
                    upsert[change.key] = change.value
                case Remove():
                    delete.append(change.key)

        return Patch(
            upsert=upsert,
            delete=delete,
            add=add,
            insert=insert,
            expected=expected,
            partial=partial,
        )


async def apply[K, V](
    storage: Storage[K, V],
    changes: Changes[K, V],
    expected: Casebase[K, V] | None,
    *,
    partial: bool = False,
) -> Changes[K, V]:
    """Applies changes to a storage as one mutation, if it still holds the expected cases.

    Args:
        storage: The storage of the cases.
        changes: The changes to apply.
        expected: The stored cases that the changes were planned on, None to skip the check.
        partial: Whether `expected` holds only the cases that the changes were planned on,
            such as those of the keys that a read-modify-write read, so cases stored since under other keys do not conflict,
            see `cbrkit.typing.Patch`. Otherwise the storage must hold exactly the expected cases.

    Returns:
        The applied changes, with the keys of the added cases.

    Raises:
        ValueError: If the changes are applied already or change a case twice.
        cbrkit.errors.Conflict: If the storage holds other cases than the expected ones
            or a case under the key of an addition, in which case nothing is written.

    Examples:
        >>> import asyncio
        >>> from cbrkit.indexable import InMemory
        >>> storage = InMemory({0: "a", 1: "b"}, key_type=int)
        >>> changes = Changes[int, str](items=[
        ...     Add(value="c", rule="solution", reason="new"),
        ...     Remove(key=0, rule="competence", reason="auxiliary"),
        ... ])
        >>> asyncio.run(apply(storage, changes, {0: "a", 1: "b"})).items[0].key
        2
        >>> dict(asyncio.run(storage.get_index()))
        {1: 'b', 2: 'c'}
        >>> asyncio.run(apply(storage, changes, {0: "a", 1: "b"}))
        Traceback (most recent call last):
        ...
        cbrkit.errors.Conflict: The cases changed since the mutation was planned
        >>> update = Changes[int, str](items=[Update(key=1, value="B", reason="edit")])
        >>> asyncio.run(apply(storage, update, {1: "b"}, partial=True)).applied
        True
    """
    if changes.applied:
        raise ValueError("The changes are applied already")

    keys = iter(await storage.patch_index(changes.patch(expected, partial)))
    items: tuple[Any, ...] = tuple(
        copy.replace(change, key=next(keys))
        if isinstance(change, Add) and change.key is None
        else change
        for change in changes.items
    )

    return changes.model_copy(update={"items": items, "applied": True})


@dataclass(slots=True, frozen=True)
class Planner[K, V]:
    """A pure computation of changes and its need for a snapshot of the stored cases.

    Args:
        compute: Plans changes from the stored cases in a worker thread.
        reads: Whether to read the cases and check that they still match on write.
            An append without a duplicate check needs no snapshot.
    """

    compute: Callable[[Casebase[K, V]], Changes[K, V]]
    reads: bool = True

    async def plan(
        self, storage: Index[K, V]
    ) -> tuple[Changes[K, V], Casebase[K, V] | None]:
        """Returns the changes and the snapshot they require, if any."""
        snapshot = await storage.get_index() if self.reads else None
        changes = await to_thread(self.compute, {} if snapshot is None else snapshot)

        return changes, snapshot

    async def run(self, storage: Storage[K, V]) -> Changes[K, V]:
        """Plans and applies the changes, reading a fresh snapshot after a conflict."""

        async def attempt() -> Changes[K, V]:
            changes, snapshot = await self.plan(storage)

            return await apply(storage, changes, snapshot)

        return await retry_conflicts(attempt)


async def replan[K, V, **P](
    plan: Callable[Concatenate[Casebase[K, V], P], Changes[K, V]],
    storage: Storage[K, V],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> Changes[K, V]:
    """Reads the stored cases, plans a run on them, and applies it, planning again while the storage refuses its changes.

    A storage refuses changes with `cbrkit.errors.Conflict`
    if its cases changed since the changes were planned, such as by a concurrent run.
    The plan is pure and runs in a worker thread with `cbrkit.aio.to_thread`,
    so its measures may wait for embedders and language models.

    Args:
        plan: Plans the run from the stored cases, such as `cbrkit.maintain.Maintainer.plan`.
        storage: The storage of the cases.
        *args: Further positional inputs of the plan, such as the solutions of a `cbrkit.retain.Retainer`.
        **kwargs: Further keyword inputs of the plan, such as the uses of a `cbrkit.maintain.Maintainer`.

    Returns:
        The applied changes, with the keys of the added cases.

    Raises:
        cbrkit.errors.Conflict: If the stored cases changed before every attempt to apply the changes.
    """

    planner = Planner[K, V](lambda stored: plan(stored, *args, **kwargs))

    return await planner.run(storage)
