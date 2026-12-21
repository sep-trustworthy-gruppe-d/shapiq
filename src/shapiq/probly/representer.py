# ruff: noqa: ANN401
"""Call a probly representer as the model of the explainer."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from probly.layers.torch import SharedMaskDropout
from probly.representation import Representation
from torch.nn.modules.dropout import _DropoutNd

from .measures import fixed_seed, to_numpy

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["predict"]


def _torch_modules(representer: Any) -> list[torch.nn.Module]:
    """The torch models of a representer: its predictor, ensemble members or a wrapped model."""
    predictor = getattr(representer, "predictor", None)
    members = predictor if isinstance(predictor, list | tuple) else [predictor]
    members = [m if isinstance(m, torch.nn.Module) else getattr(m, "model", None) for m in members]
    return [m for m in members if isinstance(m, torch.nn.Module)]


@contextlib.contextmanager
def _prediction_mode(modules: list[torch.nn.Module]) -> Iterator[None]:
    """Prepare the models for predicting coalitions and restore them afterwards.

    They run in evaluation mode (probly switches on its random layers itself). Their own dropout
    layers draw one mask per input, so they are replaced by layers that share it across the batch.
    Vision transformers without a mask token (e.g. classifiers) get a zero one, so that a token
    hidden by a :class:`~shapiq.probly.TokenMasker` keeps only its position.
    """
    parts: list[Any] = [part for module in modules for part in module.modules()]
    modes = [part.training for part in parts]
    dropouts = [
        (parent, name, child)
        for parent in parts
        for name, child in parent.named_children()
        if isinstance(child, _DropoutNd) and type(child).__module__ == _DropoutNd.__module__
    ]
    embeddings = [
        p for p in parts if hasattr(p, "cls_token") and getattr(p, "mask_token", 0) is None
    ]
    try:
        for part in parts:
            part.training = False
        for parent, name, child in dropouts:
            setattr(parent, name, SharedMaskDropout(p=child.p).eval())
        for part in embeddings:
            part.mask_token = torch.zeros_like(part.cls_token)
        yield
    finally:
        for part in embeddings:
            part.mask_token = None
        for parent, name, child in dropouts:
            setattr(parent, name, child)
        for part, mode in zip(parts, modes, strict=True):
            part.training = mode


def predict(representer: Any, batch: Any, seed: int) -> Any:
    """Predict a batch with a probly representer, always with the same random models.

    Args:
        representer: The probly representer.
        batch: An array, or a dict of arrays passed as keyword arguments. For torch models they
            become tensors on the device of the model, floats in the dtype of its weights.
        seed: The torch seed; the global random state is restored afterwards.

    Returns:
        The samples ``(n_samples, n_inputs, n_outputs)``, or another representation (Dirichlet
        distribution, credal set, ...) as it is.
    """
    modules = _torch_modules(representer)
    parameters = [p for module in modules for p in module.parameters()]
    weight = parameters[0] if parameters else torch.empty(0)

    def to_tensor(a: np.ndarray) -> Any:
        if not modules:  # no torch model
            return a
        tensor = torch.as_tensor(np.array(a))  # a copy: torch needs writable arrays
        return tensor.to(weight.device, weight.dtype if tensor.is_floating_point() else None)

    devices = [p.device for p in parameters]
    with torch.no_grad(), fixed_seed(seed, devices), _prediction_mode(modules):
        if isinstance(batch, dict):
            sample = representer(**{name: to_tensor(a) for name, a in batch.items()})
        else:
            sample = representer(to_tensor(batch))

    if not hasattr(sample, "samples") and isinstance(sample, Representation):
        return sample
    samples = getattr(sample, "samples", sample)  # the sample axis comes first
    samples = getattr(samples, "probabilities", samples)  # samples of distributions (Laplace)
    return to_numpy(samples) if hasattr(samples, "shape") else np.stack([*map(to_numpy, samples)])
