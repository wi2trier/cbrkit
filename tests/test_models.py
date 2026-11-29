"""The per-process cache of the models that providers load by name."""

import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from cbrkit._util import ModelCache, normalize_device


def load(name: str, device: str | None) -> object:
    return object()


def test_cache_keeps_recent_models_until_release() -> None:
    cache = ModelCache(maxsize=2)
    a = cache.load(load, "a", "cpu")

    assert cache.load(load, "a", "cpu") is a

    _ = cache.load(load, "b", "cpu")
    _ = cache.load(load, "c", "cpu")

    assert cache.load(load, "c", "cpu") is not a
    assert cache.load(load, "a", "cpu") is not a

    a = cache.load(load, "a", "cpu")
    cache.release()

    assert cache.load(load, "a", "cpu") is not a


def test_concurrent_loads_of_a_model_call_the_factory_once() -> None:
    cache = ModelCache()
    calls: list[str] = []

    def slow(name: str, device: str | None) -> object:
        calls.append(name)
        time.sleep(0.05)

        return object()

    with ThreadPoolExecutor(8) as pool:
        models = list(pool.map(lambda _: cache.load(slow, "a", "cpu"), range(8)))

    assert calls == ["a"]
    assert all(model is models[0] for model in models)


def test_loads_of_different_models_run_in_parallel() -> None:
    cache = ModelCache()
    started, finished = Event(), Event()

    def blocking(name: str, device: str | None) -> str:
        started.set()
        assert finished.wait(5)

        return name

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(cache.load, blocking, "a", "cpu")

        assert started.wait(5)
        assert cache.load(lambda name, device: name, "b", "cpu") == "b"

        finished.set()

        assert future.result() == "a"


def test_devices_are_normalized() -> None:
    torch = pytest.importorskip("torch")
    accelerator = torch.accelerator.current_accelerator(check_available=True)

    assert normalize_device(None) == normalize_device(
        accelerator.type if accelerator else "cpu"
    )
    assert normalize_device("cpu:0") == "cpu"
    assert normalize_device("cuda") == normalize_device("cuda:0") == "cuda:0"
