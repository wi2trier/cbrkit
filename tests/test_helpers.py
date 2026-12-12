import threading
from collections.abc import Sequence
from concurrent.futures import InterpreterPoolExecutor
from typing import Any

import pytest

from cbrkit.aio import run_sync, to_thread
from cbrkit.helpers import BatchFunc, batchify, get_attribute
from cbrkit.parallel import Parallel
from cbrkit.typing import Batch


def _pairs(pairs: Sequence[tuple[int, int]]) -> list[int]:
    return [case for case, _ in pairs]


def test_batchify_prefers_batch_over_columns_over_pairs() -> None:
    def single(*values: Any) -> int:
        return sum(values)

    class Scaled(BatchFunc[int, int]):
        def batch(self, pairs: Any) -> list[int]:
            return [2 * sum(pair) for pair in pairs]

    assert batchify(single)([(1, 2), (3, 4)]) == [3, 7]
    assert batchify(Scaled())([(1, 2)]) == [6]
    assert Scaled()(1, 2) == 6


async def test_thread_chunks_wait_on_the_loop_of_the_caller() -> None:
    async def embed(value: int) -> tuple[int, threading.Thread]:
        return value, threading.current_thread()

    def measure(pairs: Sequence[tuple[int, int]]) -> list[tuple[int, threading.Thread]]:
        return [run_sync(embed(case)) for case, _ in pairs]

    result = await to_thread(
        Parallel(threads=2, chunksize=1).map, [Batch({1: 1, 2: 2}, 0)], measure
    )
    loop = threading.current_thread()

    assert result == [{1: (1, loop), 2: (2, loop)}]


def test_interpreter_pool_is_no_context_pool() -> None:
    with InterpreterPoolExecutor(1) as pool:
        result = Parallel(executor=pool, chunksize=1).map([Batch({1: 1}, 0)], _pairs)

    assert result == [{1: 1}]


def test_get_attribute_only_hides_lookup_errors_of_a_custom_getter() -> None:
    def broken(obj: Any, name: str) -> Any:
        raise TypeError(name)

    def missing(obj: Any, name: str) -> Any:
        raise KeyError(name)

    assert get_attribute({}, "a", missing) is None

    with pytest.raises(TypeError):
        get_attribute({}, "a", broken)


def test_parallel_refuses_threads_with_an_executor() -> None:
    with (
        InterpreterPoolExecutor(1) as pool,
        pytest.raises(ValueError, match="not both"),
    ):
        Parallel(threads=2, executor=pool)


def test_get_attribute_reads_items_of_mappings_and_attributes_of_objects() -> None:
    class Car:
        price = 3

        def __getitem__(self, key: str) -> Any:
            raise TypeError(key)

    assert get_attribute({"price": 1}, "price") == 1
    assert get_attribute(Car(), "price") == 3
    assert get_attribute(Car(), "year") is None
