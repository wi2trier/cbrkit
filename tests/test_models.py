"""The per-process cache of the models that providers load by name."""

import pytest

from cbrkit.sim.embed import models
from cbrkit.sim.embed.models import Loader, load_model, normalize_device


def load(name: str, device: str | None) -> object:
    return object()


def test_models_are_shared_per_name_and_device_until_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(models, "MODELS", Loader(maxsize=2))
    a = load_model(load, "a", "cpu")

    assert load_model(load, "a", "cpu") is a
    assert load_model(load, "b", "cpu") is not a

    models.release()

    assert load_model(load, "a", "cpu") is not a


def test_a_model_passed_loaded_is_returned() -> None:
    model = object()

    assert load_model(load, model, "cpu") is model


def test_devices_are_normalized() -> None:
    torch = pytest.importorskip("torch")
    accelerator = torch.accelerator.current_accelerator(check_available=True)

    assert normalize_device(None) == normalize_device(
        accelerator.type if accelerator else "cpu"
    )
    assert normalize_device("cpu:0") == "cpu"
    assert normalize_device("cuda") == normalize_device("cuda:0") == "cuda:0"
