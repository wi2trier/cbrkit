"""Async plumbing on anyio: effects are asynchronous and pure functions are synchronous.

Functions with effects, such as the functions of the cycle and embedding and language models,
are coroutine functions that callers await,
while measures and adaptations are pure and synchronous.
`to_thread` runs a pure function in a worker thread, from which `run_sync` awaits an effect on the event loop of the caller,
so a measure such as `cbrkit.sim.embed.Embedding` embeds through the clients of that loop.
Blocking work of an effect runs on the default pool of anyio instead, see `anyio.to_thread.run_sync`.
`gather` runs a coroutine function on many items with bounded concurrency.
"""

from collections.abc import Awaitable, Callable, Sequence
from typing import Concatenate

from ._shared.aio import gather, run_sync, to_thread

__all__ = ["gather", "invoke_counted", "run_sync", "to_thread"]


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
        >>> import anyio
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
