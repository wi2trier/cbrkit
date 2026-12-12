"""Async plumbing on anyio: effects are asynchronous and pure functions are synchronous.

Functions with effects, such as the functions of the cycle and embedding and language models,
are coroutine functions that callers await,
while measures and adaptations are pure and synchronous.
`to_thread` runs a pure function in a worker thread, from which `run_sync` awaits an effect on the event loop of the caller,
so a measure such as `cbrkit.sim.embed.Embedding` embeds through the clients of that loop.
Blocking work of an effect runs on the default pool of anyio instead, see `anyio.to_thread.run_sync`.
`gather` runs a coroutine function on many items with bounded concurrency.
"""

from ._shared.aio import gather, run_sync, to_thread

__all__ = ["gather", "run_sync", "to_thread"]
