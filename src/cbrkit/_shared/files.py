"""Durable file writes: atomic replacement, folder syncs, and the partial files an interruption leaves behind.

`atomic_write` writes a file durably and atomically,
or `stage_write`, `durable_rename`, and `sync_directory` for a caller that renames many files itself,
and `is_partial` recognizes the file an interrupted write left behind.
"""

import os
import secrets
import stat
from collections.abc import Iterable
from pathlib import Path

__all__ = [
    "atomic_write",
    "durable_rename",
    "is_partial",
    "partial_name",
    "stage_write",
    "sync_directory",
]

_PARTIAL_PREFIX = ".~"
_PARTIAL_SUFFIX = ".partial"
_PARTIAL_BYTES = 8


def sync_directory(path: Path) -> None:
    """Flushes the entries of a folder to disk, so a rename or removal in it survives a power loss.

    Does nothing where a folder cannot be opened, which is anywhere but posix.
    """
    if os.name != "posix":
        return

    folder = os.open(path, os.O_RDONLY)

    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def durable_rename(source: Path, target: Path, /) -> None:
    """Renames a path, replacing the target, and syncs the folders of both."""
    _ = source.replace(target)
    sync_directory(target.parent)

    if source.parent != target.parent:
        sync_directory(source.parent)


def partial_name() -> str:
    """A fresh unique name of a partial file, of constant length and unrelated to the file it is written for, which `is_partial` recognizes."""
    return f"{_PARTIAL_PREFIX}{secrets.token_hex(_PARTIAL_BYTES)}{_PARTIAL_SUFFIX}"


def is_partial(name: str, /) -> bool:
    """Whether a file name is exactly that of a partial file `stage_write` left behind when interrupted.

    Examples:
        >>> is_partial(".~0123456789abcdef.partial")
        True
        >>> is_partial(".~notes.partial"), is_partial(".~0123456789ABCDEF.partial")
        (False, False)
    """
    token = name.removeprefix(_PARTIAL_PREFIX).removesuffix(_PARTIAL_SUFFIX)

    return (
        name == f"{_PARTIAL_PREFIX}{token}{_PARTIAL_SUFFIX}"
        and len(token) == 2 * _PARTIAL_BYTES
        and all(char in "0123456789abcdef" for char in token)
    )


def stage_write(path: Path, data: bytes | str | Iterable[bytes]) -> Path:
    """Writes a file durably to a unique sibling of `path` and returns it, ready to replace `path` by a rename.

    The sibling has a name of constant length unrelated to the target, so every valid target name works,
    and `is_partial` recognizes one an interruption left behind.
    Creates the missing parent folders, writes text as UTF-8, and streams an iterable of chunks,
    keeps the read, write, and execute permissions of a regular file at `path` whatever the umask,
    gives any other one the mode `open` would,
    and syncs the sibling to disk, which it removes again if the write fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        status = path.lstat()
    except FileNotFoundError:
        mode = None
    else:
        # a symlink is replaced rather than written through, so the file it points to lends no permissions
        mode = status.st_mode & 0o777 if stat.S_ISREG(status.st_mode) else None

    partial = path.with_name(partial_name())
    chunks = (
        [data.encode() if isinstance(data, str) else data]
        if isinstance(data, bytes | str)
        else data
    )

    try:
        fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)

        with os.fdopen(fd, "wb") as file:
            if mode is not None:
                # `open` applies the umask, which the mode of the replaced file already passed.
                os.fchmod(file.fileno(), mode)

            for chunk in chunks:
                _ = file.write(chunk)

            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        partial.unlink(missing_ok=True)
        raise

    return partial


def atomic_write(
    path: Path, data: bytes | str | Iterable[bytes], *, sync_folder: bool = True
) -> None:
    """Writes a file durably and atomically through `stage_write` and a rename, so readers never see a partial file.

    A symlink at `path` is replaced by the file rather than written through,
    so a write never lands outside the folder of `path`.
    A caller that writes many files into a folder sets `sync_folder` to false and syncs it once with `sync_directory`.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     path = Path(folder, "a", "b.txt")
        ...     atomic_write(path, "hello")
        ...     path.read_text()
        'hello'
    """
    partial = stage_write(path, data)

    try:
        _ = partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)

    if sync_folder:
        sync_directory(path.parent)
