# ruff: noqa: ANN401
"""Use a probly representer as the model of the explainer."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .imputer import to_numpy
from .measures import is_probly_representation

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["is_probly_representer", "representer_predict_samples"]


def is_probly_representer(model: Any) -> bool:
    """Whether ``model`` is a ``probly.representer.Representer`` (without importing probly)."""
    module = sys.modules.get("probly.representer")
    return module is not None and isinstance(model, module.Representer)


def _samples_to_numpy(sample: Any) -> Any:
    """Return the predictions of a probly ``Sample`` as ``(n_samples, n_inputs, n_outputs)``.

    The samples are arrays or tensors (e.g. logits) or categorical distributions (e.g. of a Laplace
    approximation), whose probabilities are used. Other representations, e.g. the Dirichlet
    distribution of an evidential model, are returned as they are, for ``probly.quantification``.
    """
    if not hasattr(sample, "samples") and is_probly_representation(sample):
        return sample
    samples = getattr(sample, "samples", sample)  # the sample axis comes first
    samples = getattr(samples, "probabilities", samples)
    if hasattr(samples, "shape"):
        return to_numpy(samples)
    return np.stack([to_numpy(s) for s in samples])


def _torch_modules(predictor: Any, torch: Any) -> list[Any]:
    """The torch modules of a probly predictor.

    These are the predictor itself, the members of an ensemble given as a list, or the model of a
    wrapper such as a Laplace approximation.
    """
    candidates = predictor if isinstance(predictor, list | tuple) else [predictor]
    candidates = [
        getattr(c, "model", c) if not isinstance(c, torch.nn.Module) else c for c in candidates
    ]
    return [c for c in candidates if isinstance(c, torch.nn.Module)]


def representer_predict_samples(representer: Any) -> Callable[[Any], Any]:
    """Return ``predict_samples`` for a probly representer: batch -> ``(n_samples, n_inputs, n_out)``.

    For torch models, array batches become tensors on the device of the model (floats in the dtype
    of its weights, integers such as token ids stay integers) and the model runs without gradients
    in evaluation mode, e.g. with fixed batch normalization; probly switches on random layers such
    as dropout itself while it samples. The modes of the model are restored after every call. A batch that is a dict (e.g. ``input_ids`` and
    ``attention_mask``) is passed as keyword arguments.
    """

    def call(batch: Any) -> Any:
        return representer(**batch) if isinstance(batch, dict) else representer(batch)

    torch = cast("Any", sys.modules.get("torch"))
    modules = (
        [] if torch is None else _torch_modules(getattr(representer, "predictor", None), torch)
    )
    if not modules:
        return lambda batch: _samples_to_numpy(call(batch))
    parts = [part for module in modules for part in module.modules()]

    weight = next(modules[0].parameters(), None)
    device = weight.device if weight is not None else torch.device("cpu")
    dtype = weight.dtype if weight is not None else torch.float32

    def to_tensor(a: Any) -> Any:
        if not isinstance(a, np.ndarray):
            return a
        tensor = torch.as_tensor(a)  # convert on the CPU: e.g. MPS has no float64
        return tensor.to(device, dtype) if tensor.is_floating_point() else tensor.to(device)

    def predict_samples(batch: Any) -> Any:
        modes = [part.training for part in parts]
        try:  # evaluation mode only while predicting: the user's model keeps its modes
            for part in parts:
                part.training = False
            with torch.no_grad():
                if isinstance(batch, dict):
                    sample = representer(**{key: to_tensor(value) for key, value in batch.items()})
                else:
                    sample = representer(to_tensor(batch))
        finally:
            for part, mode in zip(parts, modes, strict=True):
                part.training = mode
        return _samples_to_numpy(sample)

    return predict_samples
