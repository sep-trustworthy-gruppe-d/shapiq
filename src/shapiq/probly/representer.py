# ruff: noqa: ANN401
"""Call a probly representer as the model of the explainer."""

from __future__ import annotations

import contextlib
import sys
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .measures import fixed_seed, is_probly_representation, to_numpy

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["check_representer", "logits_model", "representer_predict_samples", "to_numpy"]

_PIPELINE = (
    "Choose a probly method and build its representer, e.g.\n"
    "    from probly.method import dropout\n"
    "    from probly.representer import representer\n"
    "    rep = representer(dropout(model, p=0.1, shared_mask=True), num_samples=8)"
)


def logits_model(model: Any) -> Any:
    """Wrap a transformers model so that it returns its logits as a tensor.

    Methods that add a layer after the model (e.g. evidential ``dirichlet_exp_activation`` or
    conformal prediction) need a tensor, not a ``ModelOutput``.

    Example:
        >>> rep = representer(dirichlet_exp_activation(logits_model(vit)))

    Args:
        model: A transformers model, e.g. ``ViTForImageClassification``.

    Returns:
        A torch module with the model as ``model`` that returns the logits.
    """
    import torch
    from probly.integrations.transformers import extract_predictions

    class _LogitsModel(torch.nn.Module):
        def __init__(self, model: Any) -> None:
            super().__init__()
            self.model = model
            self.config = getattr(model, "config", None)  # e.g. the class names (id2label)

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return extract_predictions(self.model(*args, **kwargs))

    return _LogitsModel(model)


def check_representer(model: Any) -> Any:
    """Return ``model`` if it is a ``probly.representer.Representer``, else raise a ``TypeError``."""
    try:
        from probly.representer import Representer
    except ImportError as error:  # pragma: no cover - depends on the environment
        msg = "The ProblyExplainer needs probly: pip install 'shapiq[probly]'."
        raise ImportError(msg) from error
    if not isinstance(model, Representer):
        msg = f"The model must be a probly representer, got a {type(model).__name__}.\n{_PIPELINE}"
        raise TypeError(msg)
    return model


def _samples_to_numpy(sample: Any) -> Any:
    """The samples ``(n_samples, n_inputs, n_outputs)``, or another representation as it is.

    Samples of distributions (e.g. of a Laplace approximation) give their probabilities. Other
    representations (Dirichlet, credal sets, ...) are left for ``probly.quantification``.
    """
    if not hasattr(sample, "samples") and is_probly_representation(sample):
        return sample
    samples = getattr(sample, "samples", sample)  # the sample axis comes first
    samples = getattr(samples, "probabilities", samples)
    return to_numpy(samples) if hasattr(samples, "shape") else np.stack([*map(to_numpy, samples)])


def _torch_modules(predictor: Any, torch: Any) -> list[Any]:
    """The torch modules of a predictor: itself, the members of an ensemble or a wrapped model."""
    candidates = predictor if isinstance(predictor, list | tuple) else [predictor]
    candidates = [
        c if isinstance(c, torch.nn.Module) else getattr(c, "model", c) for c in candidates
    ]
    return [c for c in candidates if isinstance(c, torch.nn.Module)]


def _shared_mask_dropouts(parts: list[Any], torch: Any) -> list[tuple[Any, str, Any, Any]]:
    """The model's own dropout layers, each with a ``SharedMaskDropout`` of the same ``p``.

    They draw one mask per input, so a prediction would depend on its batch; while predicting they
    are replaced. Returns ``(parent, name, original, replacement)`` per layer.
    """
    from probly.layers.torch import SharedMaskDropout

    per_input = (
        torch.nn.Dropout,
        torch.nn.Dropout1d,
        torch.nn.Dropout2d,
        torch.nn.Dropout3d,
        torch.nn.AlphaDropout,
        torch.nn.FeatureAlphaDropout,
    )
    swaps = []
    for parent in parts:
        for name, child in parent.named_children():
            if type(child) in per_input and child.p > 0:
                replacement = SharedMaskDropout(p=child.p)
                replacement.training = False  # probly switches it on while it samples
                swaps.append((parent, name, child, replacement))
    return swaps


def _zero_mask_tokens(parts: list[Any], torch: Any) -> list[tuple[Any, Any]]:
    """Zero mask tokens for patch embeddings without one (as the classifiers of transformers).

    A token masked with ``bool_masked_pos`` then keeps only its position.
    """
    tokens = []
    for part in parts:
        if getattr(part, "mask_token", 0) is None and hasattr(part, "patch_embeddings"):
            reference = getattr(part, "cls_token", None)
            if reference is None:
                reference = next(part.parameters())
            size = int(getattr(getattr(part, "config", None), "hidden_size", reference.shape[-1]))
            zero = torch.zeros(1, 1, size, device=reference.device, dtype=reference.dtype)
            tokens.append((part, torch.nn.Parameter(zero, requires_grad=False)))
    return tokens


def _representer_error(representer: Any, error: Exception) -> RuntimeError:
    """Explain an error of the representer: mostly a probly method that does not fit the model."""
    predictor = type(getattr(representer, "predictor", representer)).__name__
    msg = (
        f"The probly representer ({type(representer).__name__} of a {predictor}) failed on the "
        f"input: {type(error).__name__}: {error}\n"
    )
    if "same device" in str(error):
        msg += (
            "Parts of the model are on different devices: some probly methods create new layers on "
            "the CPU. Apply the method first and move the result, e.g. "
            'representer(bayesian(model).to("mps"), num_samples=8).'
        )
    elif "ModelOutput" in str(error) or "ClassifierOutput" in str(error):
        msg += (
            "The method gets the output object of a transformers model, not its logits: wrap the "
            "model first, e.g. dirichlet_exp_activation(logits_model(vit))."
        )
    else:
        msg += (
            "The chosen probly method may not support this architecture (e.g. a model that reads "
            "the .weight of a layer the method replaced). Try another method or model."
        )
    return RuntimeError(msg)


def representer_predict_samples(representer: Any, seed: int | None = 0) -> Callable[[Any], Any]:
    """Return ``predict_samples`` for a probly representer: batch -> ``(n_samples, n_inputs, n_out)``.

    Arrays become tensors on the model's current device (floats in the dtype of its weights) and
    dicts are passed as keyword arguments. The model runs without gradients in evaluation mode
    (probly switches on its random layers itself), its own dropout layers share their mask across
    the batch (:func:`_shared_mask_dropouts`), and all modes are restored after every call.

    Args:
        representer: The probly representer.
        seed: With torch, every call runs with this seed (the global random state is restored
            afterwards), so that every batch sees the same random models. ``None`` draws new ones.
    """
    check_representer(representer)
    torch = cast("Any", sys.modules.get("torch"))
    modules = (
        [] if torch is None else _torch_modules(getattr(representer, "predictor", None), torch)
    )
    parts = [part for module in modules for part in module.modules()]
    shared = _shared_mask_dropouts(parts, torch) if parts else []
    weight = next(modules[0].parameters(), None) if modules else None

    def to_tensor(a: Any) -> Any:
        if not modules or not isinstance(a, np.ndarray):  # no torch model: inputs as they are
            return a
        # on the CPU (e.g. MPS has no float64); torch needs writable arrays, pandas' may be not
        tensor = torch.as_tensor(a if a.flags.writeable else a.copy())
        device = weight.device if weight is not None else "cpu"  # now: the model may have moved
        if not tensor.is_floating_point():
            return tensor.to(device)
        return tensor.to(device, weight.dtype if weight is not None else torch.float32)

    def predict_samples(batch: Any) -> Any:
        modes = [part.training for part in parts]
        mask_tokens = _zero_mask_tokens(parts, torch) if parts else []  # on the current device
        no_grad = torch.no_grad() if torch is not None else contextlib.nullcontext()
        devices = [p.device for m in modules for p in m.parameters()]
        try:  # evaluation mode only while predicting: the user's model keeps its modes
            for part in parts:
                part.training = False
            for parent, name, _, replacement in shared:
                setattr(parent, name, replacement)
            for module, token in mask_tokens:  # only used with a token mask (TokenMasker)
                module.mask_token = token
            with no_grad, fixed_seed(seed, devices):
                try:
                    if isinstance(batch, dict):
                        sample = representer(**{k: to_tensor(v) for k, v in batch.items()})
                    else:
                        sample = representer(to_tensor(batch))
                except (AttributeError, TypeError, ValueError, RuntimeError) as error:
                    raise _representer_error(representer, error) from error
        finally:
            for parent, name, original, _ in shared:
                setattr(parent, name, original)
            for module, _ in mask_tokens:  # as before: no parameter, a plain None
                del module.mask_token
                module.mask_token = None
            for part, mode in zip(parts, modes, strict=True):
                part.training = mode
        return _samples_to_numpy(sample)

    return predict_samples
