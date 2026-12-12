"""Async plumbing on anyio: effects are asynchronous and pure functions are synchronous.

Functions with effects, such as models and storages, are coroutine functions that callers await.
A pure function that must not block the event loop runs with `to_thread`, on a limiter of its own
so that the library I/O of the default limiter of anyio cannot starve it.
A pure function that needs an effect calls `run_sync`, which awaits on the event loop of its caller.
The private pool therefore runs pure functions, which may wait on effects via `run_sync`,
so the blocking work of an effect runs on the default pool of anyio, `anyio.to_thread.run_sync`, and never on it.
`task_group` is a task group that raises a single error as itself,
`gather` runs a coroutine function on many items in one, with bounded concurrency,
and `shielded` finishes a critical section, such as a commit, through the cancellation of its caller.
"""

from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Sequence,
)
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from functools import partial
from typing import Any, Concatenate

import anyio
import anyio.from_thread
import anyio.to_thread
from anyio.abc import TaskGroup
from anyio.lowlevel import RunVar

__all__ = [
    "gather",
    "invoke_counted",
    "run_sync",
    "shielded",
    "task_group",
    "to_thread",
]

_LIMITER = RunVar[anyio.CapacityLimiter]("thread_limiter")
_THREADS = 40
"""Most worker threads of `to_thread` in an event loop."""


async def to_thread[**P, R](
    func: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> R:
    """Runs a pure synchronous function in a worker thread of anyio and returns its result.

    The threads are bounded by a limiter of their own per event loop, not the default one of anyio,
    since a function blocked in `run_sync` holds its thread while the awaited work may need one of the default limiter.
    A cancelled caller keeps waiting until the function settles.
    Only pure functions belong here, which may wait on effects via `run_sync`.
    The blocking work of an effect, such as file or model I/O that it awaits, runs on the default pool
    with `anyio.to_thread.run_sync` and never on this one, which the pure functions that wait on it would exhaust.

    Examples:
        >>> anyio.run(to_thread, abs, -3)
        3
    """
    limiter = _LIMITER.get(None)

    if limiter is None:
        limiter = anyio.CapacityLimiter(_THREADS)
        _LIMITER.set(limiter)

    return await anyio.to_thread.run_sync(
        partial(func, *args, **kwargs), limiter=limiter
    )


def run_sync[T](coroutine: Coroutine[Any, Any, T], /) -> T:
    """Awaits a coroutine from synchronous code, such as a measure that embeds or generates.

    In a worker thread that an event loop started, such as of `to_thread`, it runs on that loop,
    so the clients of the loop keep working, and otherwise on a fresh event loop.

    Raises:
        RuntimeError: If an event loop runs in the current thread, which the call would block.

    Examples:
        >>> async def double(value: int) -> int:
        ...     return 2 * value
        >>> run_sync(double(2))
        4
        >>> async def run() -> int:
        ...     return await to_thread(run_sync, double(3))
        >>> anyio.run(run)
        6
    """

    async def wait() -> T:
        return await coroutine

    try:
        try:
            return anyio.from_thread.run(wait)
        except anyio.NoEventLoopError:
            return anyio.run(wait)
    except RuntimeError:
        # never started, so it does not warn that it was never awaited
        coroutine.close()

        raise


async def invoke_counted[T, R, **P](
    func: Callable[Concatenate[Sequence[T], P], Awaitable[Sequence[R]]],
    inputs: Sequence[T],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> Sequence[R]:
    """Awaits a function that maps a sequence of inputs to a sequence of results, such as a model, and checks the count of its results.

    Raises:
        ValueError: If the function returns another number of results than inputs.

    Examples:
        >>> async def twice(texts: Sequence[str]) -> list[str]:
        ...     return [*texts, *texts]
        >>> anyio.run(invoke_counted, twice, ["a"])
        Traceback (most recent call last):
        ...
        ValueError: The function returned 2 results for 1 inputs
    """
    results = await func(inputs, *args, **kwargs)

    if len(results) != len(inputs):
        raise ValueError(
            f"The function returned {len(results)} results for {len(inputs)} inputs"
        )

    return results


@asynccontextmanager
async def task_group() -> AsyncGenerator[TaskGroup]:
    """A task group of anyio that raises a single error of its tasks or its block as itself, several as an exception group.

    The first error cancels the other tasks, so callers catch the error type they expect.

    Examples:
        >>> async def fail() -> None:
        ...     raise ValueError("failed")
        >>> async def run() -> None:
        ...     async with task_group() as group:
        ...         group.start_soon(fail)
        >>> anyio.run(run)
        Traceback (most recent call last):
        ...
        ValueError: failed
    """
    try:
        async with anyio.create_task_group() as group:
            yield group
    except BaseExceptionGroup as errors:
        if len(errors.exceptions) != 1 or isinstance(
            errors.exceptions[0], BaseExceptionGroup
        ):
            raise

        error = errors.exceptions[0]
    else:
        return

    # raised outside of the handler, so the error keeps its own context
    raise error


async def gather[T, R](
    func: Callable[[T], Awaitable[R]],
    items: Iterable[T],
    /,
    *,
    limit: int | None = None,
) -> list[R]:
    """Returns `func(item)` for every item in input order, run concurrently with at most `limit` in flight.

    The first error cancels the remaining calls and propagates as itself if it is the only one,
    otherwise as an exception group, so `func` should return its expected failures rather than raise them.
    A call cancelled on its own, such as by raising the cancellation exception, cancels the caller with it.

    Raises:
        ValueError: If `limit` is less than one, which would never start a call.

    Examples:
        >>> async def double(value: int) -> int:
        ...     return 2 * value
        >>> anyio.run(partial(gather, double, [1, 2, 3], limit=2))
        [2, 4, 6]
    """
    if limit is not None and limit < 1:
        raise ValueError(f"The concurrency limit must be at least 1, not {limit}")

    # without a limit, no limiter adds its checkpoint to every call
    limiter: AbstractAsyncContextManager[object] = (
        nullcontext() if limit is None else anyio.CapacityLimiter(limit)
    )
    results: dict[int, R] = {}
    cancelled: list[BaseException] = []

    async def run(index: int, item: T) -> None:
        try:
            async with limiter:
                results[index] = await func(item)
        except anyio.get_cancelled_exc_class() as cancellation:
            cancelled.append(cancellation)

            raise

    async with task_group() as group:
        for index, item in enumerate(items):
            group.start_soon(run, index, item)

    # the group swallows a cancellation that only its child saw, which then has no result
    if cancelled:
        raise cancelled[0]

    return [results[index] for index in range(len(results))]


async def shielded[T](work: Awaitable[T], /) -> T:
    """Awaits work to completion even if the caller is cancelled, then raises the cancellation.

    The work runs in a shielded cancel scope of a child task, which the task group of the caller awaits,
    so it also completes when the caller is cancelled natively, such as by `asyncio.Task.cancel`,
    which a cancel scope in the task of the caller cannot hold off.
    A cancellation of the caller takes precedence over an error of the work, which it keeps as its context.

    Examples:
        >>> async def commit() -> str:
        ...     await anyio.sleep(0.01)
        ...     return "committed"
        >>> anyio.run(shielded, commit())
        'committed'
    """
    results: list[T] = []
    errors: list[Exception] = []
    cancelled: list[BaseException] = []

    async def run() -> None:
        with anyio.CancelScope(shield=True):
            try:
                results.append(await work)
            except Exception as error:  # noqa: BLE001, raised once the caller is known not to be cancelled
                errors.append(error)
            except anyio.get_cancelled_exc_class() as cancellation:
                cancelled.append(cancellation)

                raise

    try:
        async with task_group() as group:
            group.start_soon(run)
    except BaseException as caller:
        if errors:
            caller.__context__ = errors[0]

        raise

    # the group swallows a cancellation that only its child saw, which then has no result
    if cancelled:
        raise cancelled[0]

    if errors:
        raise errors[0]

    return results[0]
