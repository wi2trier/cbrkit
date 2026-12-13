import asyncio
import io
import stat
import threading
import zipfile
from collections.abc import Callable, Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import anyio
import anyio.to_thread
import pytest
from pydantic import TypeAdapter, ValidationError

from cbrkit._shared.aio import gather, run_sync, shielded, to_thread
from cbrkit._shared.bounded import zip_size
from cbrkit._shared.files import atomic_write, durable_rename
from cbrkit._shared.models import PythonOnly, serializable


async def _thread() -> threading.Thread:
    return threading.current_thread()


async def test_bounded_gather_isolates_each_call_from_the_iterator() -> None:
    marker = ContextVar("marker", default="caller")

    def items() -> Iterator[int]:
        with marker.set("iterator"):
            yield from range(2)

    async def read_then_set(item: int) -> str:
        previous = marker.get()
        marker.set(str(item))

        return previous

    assert await gather(read_then_set, items(), limit=1) == ["iterator", "iterator"]
    assert marker.get() == "caller"


async def test_gather_keeps_the_order_within_the_limit() -> None:
    in_flight: list[int] = []
    counts: list[int] = []

    async def double(item: int) -> int:
        in_flight.append(item)
        counts.append(len(in_flight))
        await anyio.sleep(0.01 * (5 - item))
        in_flight.remove(item)

        return 2 * item

    assert await gather(double, range(5), limit=2) == [0, 2, 4, 6, 8]
    assert max(counts) == 2

    with pytest.raises(ValueError):
        _ = await gather(double, [1], limit=0)


async def test_gather_raises_the_first_error_itself_and_cancels_the_rest() -> None:
    cancelled: list[int] = []

    async def fail(item: int) -> int:
        if item == 0:
            raise KeyError(item)

        try:
            await anyio.sleep(10)
        except anyio.get_cancelled_exc_class():
            cancelled.append(item)
            raise

        return item

    with pytest.raises(KeyError):
        _ = await gather(fail, range(3))

    assert sorted(cancelled) == [1, 2]


async def test_gather_raises_the_cancellation_of_a_call() -> None:
    async def cancel(item: int) -> int:
        if item == 1:
            raise anyio.get_cancelled_exc_class()

        return item

    with pytest.raises(anyio.get_cancelled_exc_class()):
        _ = await gather(cancel, range(2))


async def test_to_thread_runs_beside_the_loop_and_run_sync_awaits_on_it() -> None:
    def work() -> threading.Thread:
        return run_sync(_thread())

    beside = threading.current_thread()

    assert await to_thread(threading.current_thread) is not beside
    assert await to_thread(work) is beside

    with pytest.raises(RuntimeError):
        run_sync(_thread())


def test_run_sync_runs_on_a_fresh_loop_without_one() -> None:
    assert run_sync(_thread()) is threading.current_thread()


async def test_to_thread_never_starves_the_default_thread_limiter() -> None:
    anyio.to_thread.current_default_thread_limiter().total_tokens = 2

    async def embed(value: int) -> int:
        return await anyio.to_thread.run_sync(lambda: value)

    def measure(value: int) -> int:
        return run_sync(embed(value))

    with anyio.fail_after(10):
        assert await gather(lambda value: to_thread(measure, value), range(4)) == [
            0,
            1,
            2,
            3,
        ]


async def test_task_group_raises_every_error_of_its_tasks() -> None:
    async def fail(error: Exception) -> None:
        if isinstance(error, ValueError):
            # outlives the cancellation by the first error
            with anyio.CancelScope(shield=True):
                await anyio.sleep(0.01)

        raise error

    with pytest.raises(KeyError):
        _ = await gather(fail, [KeyError(0)])

    with pytest.raises(ExceptionGroup) as raised:
        _ = await gather(fail, [KeyError(0), ValueError(1)])

    assert {type(error) for error in raised.value.exceptions} == {KeyError, ValueError}


def test_durable_rename_replaces_the_target(tmp_path: Path) -> None:
    source = tmp_path / "a"
    target = tmp_path / "b"
    _ = source.write_text("new")
    _ = target.write_text("old")

    durable_rename(source, target)

    assert target.read_text() == "new"
    assert not source.exists()


def test_stage_write_lends_no_special_or_linked_permissions(tmp_path: Path) -> None:
    opened = tmp_path / "opened"
    _ = opened.write_text("")
    regular = tmp_path / "regular"
    _ = regular.write_text("old")
    regular.chmod(0o4750)
    linked = tmp_path / "linked"
    _ = linked.write_text("old")
    linked.chmod(0o777)
    link = tmp_path / "link"
    link.symlink_to(linked)

    atomic_write(regular, "new")
    atomic_write(link, "new")

    assert stat.S_IMODE(regular.stat().st_mode) == 0o750
    assert not link.is_symlink() and linked.read_text() == "old"
    assert stat.S_IMODE(link.stat().st_mode) == stat.S_IMODE(opened.stat().st_mode)


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class _Tokenized:
    n: int
    tokenizer: PythonOnly[Callable[[str], Sequence[str]] | None] = None


def test_shielded_work_completes_through_a_native_cancel() -> None:
    log: list[str] = []

    async def commit() -> None:
        await asyncio.sleep(0.05)
        log.append("committed")

    async def caller() -> None:
        await shielded(commit())
        log.append("returned")

    async def main() -> None:
        task = asyncio.create_task(caller())
        await asyncio.sleep(0.01)
        _ = task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())

    assert log == ["committed"]


async def test_shielded_raises_the_cancellation_of_its_work() -> None:
    async def cancel() -> None:
        raise anyio.get_cancelled_exc_class()

    with pytest.raises(anyio.get_cancelled_exc_class()):
        await shielded(cancel())


def test_python_only_fields_refuse_validated_input() -> None:
    adapter = TypeAdapter(_Tokenized)
    tokenized = _Tokenized(n=2, tokenizer=str.split)

    with pytest.raises(ValidationError):
        _ = adapter.validate_json('{"n": 2, "tokenizer": "os.system"}')

    assert adapter.validate_json('{"n": 2}') == _Tokenized(n=2)
    assert adapter.validate_python(tokenized) is tokenized


def test_packed_documents_declare_their_unpacked_size() -> None:
    archive = io.BytesIO()

    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as file:
        file.writestr("sheet.xml", "x" * 100_000)

    assert zip_size(archive.getvalue()) == 100_000

    with pytest.raises(ValueError):
        _ = zip_size(b"no zip")
