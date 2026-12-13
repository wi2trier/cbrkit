"""Render case base changes as files and write them to a single file."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from threading import Lock
from typing import Any, cast, override
from uuid import uuid7
from weakref import WeakValueDictionary

import anyio.to_thread

from .._patch import SnapshotIndex, Writes, plan_patch
from .._shared.files import atomic_write
from .._shared.keys import new_keys
from .._util import sorted_keys
from ..errors import Conflict, Refused
from ..helpers import frozendict
from ..limits import Limits
from ..typing import Casebase, FilePath, Patch, Storage
from ._casebase import FileKey, Source, file_contents, load, load_files
from ._keyed import check_positions
from ._tabular import patch_records

__all__ = ["FileStorage", "render"]


def _plan[V](
    source: Source, stored: Casebase[Any, V], patch: Patch[Any, V]
) -> Writes[FileKey, V]:
    """The cases that a mutation writes, the keys that it deletes, and the keys of the added cases, see `plan_patch`.

    New cases get the next positions or integers of a record file, new UUIDv7 strings for string keys,
    and new `<uuid>.<format>` files in a folder.
    """
    if not source.folder:
        return plan_patch(stored, patch, partial(new_keys, source.keys))

    return plan_patch(
        stored,
        patch,
        lambda _, count: [f"{uuid7()}.{source.format}" for _ in range(count)],
    )


def _after[V](
    source: Source, stored: Casebase[FileKey, V], writes: Writes[FileKey, V]
) -> frozendict[FileKey, V]:
    """The cases once the writes are applied, renumbered if keyed by position, as reading the file renumbers them after a removal.

    Raises:
        cbrkit.errors.Refused: If a removal comes with a case under a new key, whose position it would shift.
    """
    cases = writes.apply(stored)

    if source.mapping or source.key_column is not None or not writes.deleted:
        return cases

    check_positions(list(stored))

    if not writes.written.keys() <= stored.keys():
        raise Refused(
            "Cases keyed by position cannot be removed and added in one mutation"
        )

    return frozendict.adopt(dict(enumerate(cases[key] for key in sorted_keys(cases))))


def _contents[V](
    path: Path,
    source: Source,
    stored: Casebase[Any, V],
    writes: Writes[FileKey, V],
    original: bytes | None,
    limits: Limits = Limits(),
) -> dict[Path, bytes | None]:
    """The files that writing and deleting cases produces, a single record file with an `original` keeping its untouched records verbatim.

    The records are written whole if the format cannot keep them, see `patch_records`,
    and for removed cases keyed by position, which renumber the cases after them.
    """
    if source.folder:
        return file_contents(path, source, writes.written, writes.deleted)

    cases = _after(source, stored, writes)
    limits.check_cases(len(cases))

    if (
        original is not None
        and source.patchable
        and not (source.key_column is None and stored.keys() & writes.deleted)
        and (
            data := patch_records(
                source.format,
                original,
                list(stored),
                cases,
                writes.written.keys(),
                source.key_column,
            )
        )
        is not None
    ):
        return {path: data}

    return file_contents(path, source, cases)


def render[K: FileKey, V](
    path: FilePath,
    source: Source,
    stored: Casebase[K, V],
    patch: Patch[K, V],
    original: bytes | None = None,
) -> dict[Path, bytes | None]:
    """The contents of the files that applying a patch to a case base would write, None for a deleted file.

    Nothing is written, so a host can review the files before it saves them.

    Args:
        path: Path of the case base file or folder.
        source: How the case base is stored.
        stored: The stored cases.
        patch: The patch, such as `cbrkit.model.Changes.patch` of a retain or maintenance run.
        original: The current content of a single file case base, read as `stored`,
            whose untouched records a CSV or JSON Lines file keeps verbatim, see `patch_records`.

    Raises:
        cbrkit.errors.Conflict: If the stored cases differ from those the patch was planned on
            or hold the key of an insertion.
        cbrkit.errors.Refused: If the patch changes a case twice, for read-only formats and invalid folder member keys.

    Examples:
        >>> patch = Patch[int, dict](add=[{"a": 2}], expected=None)
        >>> render("cases.jsonl", Source(format="jsonl"), {0: {"a": 1}}, patch)
        {PosixPath('cases.jsonl'): b'{"a":1}\\n{"a":2}\\n'}
    """
    plan = _plan(source, stored, patch)

    return _contents(Path(path), source, stored, plan, original)


_LOCKS = WeakValueDictionary[Path, Lock]()
_LOCKS_GUARD = Lock()


def _lock_of(path: Path) -> Lock:
    """The lock that every storage on the same file of this process shares."""
    resolved = path.resolve()

    with _LOCKS_GUARD:
        lock = _LOCKS.get(resolved)

        if lock is None:
            lock = _LOCKS[resolved] = Lock()

        return lock


type _Stamp = tuple[int, int] | None
"""The modification time and size of a file, None if it is missing."""


def _stamp(path: Path) -> _Stamp:
    try:
        status = path.stat()
    except FileNotFoundError:
        return None

    return status.st_mtime_ns, status.st_size


@dataclass(slots=True, eq=False)
class FileStorage[K: FileKey = Any, V = Any](SnapshotIndex[K, V], Storage[K, V]):
    """The single case base file of a specification as a storage, in a writable format that is no folder.

    It reloads the cases whenever the stamp of the file, its modification time and size, changed,
    and writes by replacing the file atomically, keeping the records that a mutation leaves alone verbatim where the format can.
    The lock is shared by every storage on the same file in this process and serializes their writers,
    and a write refuses with `cbrkit.errors.Conflict` if the file changed since the cases it plans on were loaded.
    Writers in several processes are not supported, since a write of another process that lands
    between this check and the replacement is lost, so only one process may write a file.
    A write refuses with `cbrkit.errors.Refused` if the file would exceed `limits.max_cases` or `limits.max_bytes`.
    A missing file holds no cases and is created by the first write.
    Its methods run the file I/O in a worker thread of the default pool of anyio.

    Args:
        path: Path of the case base file.
        source: How the case base is stored, see `detect`, which also decides the type of its keys, see `Source.keys`.
        limits: The limits that reading and writing the file obey.

    Raises:
        cbrkit.errors.Refused: If the source is a folder or not writable.

    Examples:
        >>> import asyncio
        >>> import tempfile
        >>> path = Path(tempfile.mkdtemp()) / "cases.jsonl"
        >>> storage = FileStorage(path=path, source=Source(format="jsonl"))
        >>> asyncio.run(storage.patch_index(Patch(upsert={0: {"price": 10}}, expected=None)))
        []
        >>> asyncio.run(storage.patch_index(Patch(add=[{"price": 30}], expected=None)))
        [1]
        >>> path.read_text().splitlines()
        ['{"price":10}', '{"price":30}']
    """

    path: Path
    source: Source
    limits: Limits = Limits()
    _snapshot: tuple[_Stamp, frozendict[K, V]] | None = field(
        default=None, init=False, repr=False
    )
    _lock: Lock = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.source.folder or not self.source.writable:
            raise Refused("A file storage needs a writable format and no folder")

        self._lock = _lock_of(self.path)

    @property
    @override
    def key_type(self) -> type[K]:
        """The type of the keys of the case base."""
        return cast(type[K], self.source.keys)

    def _current(self) -> tuple[_Stamp, frozendict[K, V]]:
        """The stamp and the cases of the file, loaded again if it changed, which needs the lock."""
        stamp = _stamp(self.path)

        if self._snapshot is None or self._snapshot[0] != stamp:
            self._snapshot = (
                stamp,
                frozendict()
                if stamp is None
                else frozendict(load(self.path, self.source, self.limits)),
            )

        return self._snapshot

    def _read(self) -> Casebase[K, V]:
        with self._lock:
            return self._current()[1]

    @override
    async def get_index(self) -> Casebase[K, V]:
        """The current cases."""
        return await anyio.to_thread.run_sync(self._read)

    def _patch(self, patch: Patch[K, V]) -> Sequence[K]:
        with self._lock:
            stamp, stored = self._current()
            writes = _plan(self.source, stored, patch)

            if patch.empty:
                return []

            original = (
                self.path.read_bytes()
                if stamp is not None and self.source.patchable
                else None
            )
            files = _contents(
                self.path, self.source, stored, writes, original, self.limits
            )
            written = files[self.path]

            if written is not None and self.limits.max_bytes is not None:
                if self.source.format in ("csv", "parquet"):
                    # A decoded table can be larger than its serialized bytes.
                    load_files({self.path.name: written}, self.source, self.limits)
                else:
                    self.limits.check_bytes(len(written))

            if _stamp(self.path) != stamp:
                raise Conflict("The file changed since its cases were loaded")

            if written is not None:
                atomic_write(self.path, written)

            self._snapshot = None

        return cast(Sequence[K], writes.keys)

    @override
    async def patch_index(self, patch: Patch[K, V], /) -> Sequence[K]:
        """Insert, replace, delete, and add cases as one mutation, the keys of the added cases as the next positions or integers, or new UUIDv7 strings."""
        if patch.empty and patch.expected is None:
            return []

        return await anyio.to_thread.run_sync(self._patch, patch)
