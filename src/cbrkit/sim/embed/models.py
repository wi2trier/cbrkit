"""Models that providers load by name, shared per process until released.

`SentenceTransformers`, `SparseEncoder`, and `cbrkit.retrieve.rerank.CrossEncoder` load their weights on the first call,
once per process for every instance on the same device, until `release` drops them.
"""

from collections.abc import Callable
from typing import Any, Literal

from ..._shared.loader import Loader

__all__ = [
    "MODELS",
    "encode",
    "load_model",
    "normalize_device",
    "release",
]


def normalize_device(device: str | None) -> str | None:
    """The device that a model loads on, with the index of the current device and the available accelerator or the CPU for None.

    Without torch, the device as it is.
    """
    try:
        import torch
    except ImportError:
        return device

    accelerator = torch.accelerator.current_accelerator(check_available=True)
    resolved = torch.device(device) if device else accelerator or torch.device("cpu")

    if resolved.type == "cpu":
        return "cpu"

    if resolved.index is not None:
        return str(resolved)

    current = accelerator is not None and accelerator.type == resolved.type
    index = torch.accelerator.current_device_index() if current else 0

    return f"{resolved.type}:{index}"


MODELS = Loader(maxsize=8)
"""The models of the process, shared by every instance of the providers that load them by name.

Loads of the same model wait for each other, while those of different models run in parallel.
A `maxsize` smaller than the number of models in use reloads them on every call.
"""


def load_model[M](factory: Callable[..., M], model: M | str, device: str | None) -> M:
    """The model `factory` loads by its name on `device` through `MODELS`, or `model` if it is loaded."""
    if not isinstance(model, str):
        return model

    return MODELS(factory, model, device=normalize_device(device))


def encode[M](
    factory: Callable[..., M],
    model: M | str,
    device: str | None,
    input_type: Literal["query", "document"],
    texts: list[str],
    /,
    **kwargs: Any,
) -> Any:
    """The `texts` encoded by `encode_query` or `encode_document` of the sentence-transformers model of `load_model`."""
    loaded: Any = load_model(factory, model, device)
    encoder = loaded.encode_query if input_type == "query" else loaded.encode_document

    return encoder(texts, **kwargs)


def release() -> None:
    """Drops the models that providers loaded by name, such as those of `cbrkit.sim.embed.SentenceTransformers`.

    Instances load them again on their next call.
    Follow with `torch.cuda.empty_cache()` to return their memory to the GPU.
    """
    MODELS.release()
