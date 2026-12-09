# ruff: noqa: ANN401
"""Call a probly representer as the model of the explainer."""

from __future__ import annotations

import contextlib
import sys
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .measures import is_probly_representation

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

__all__ = ["check_representer", "logits_model", "representer_predict_samples", "to_numpy"]

_PIPELINE = (
    "Choose a probly method and build its representer, e.g.\n"
    "    from probly.method import dropout\n"
    "    from probly.representer import representer\n"
    "    rep = representer(dropout(model, p=0.1, shared_mask=True), num_samples=8)"
)


def logits_model(model: Any) -> Any:
    """Wrap a transformers model so that it returns its logits as a tensor.

    Transformers models return a ``ModelOutput``. probly unwraps it when it predicts, but methods
    that add a layer after the model (e.g. evidential ``dirichlet_exp_activation`` or conformal
    prediction) need a tensor. The wrapper uses probly's own ``extract_predictions``.

    Example:
        >>> vit = logits_model(ViTForImageClassification.from_pretrained(name))
        >>> rep = representer(dirichlet_exp_activation(vit))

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


def to_numpy(a: Any) -> np.ndarray:
    """Convert arrays and ``torch`` tensors to a float NumPy array."""
    return np.asarray(a.detach().cpu().numpy() if hasattr(a, "detach") else a, dtype=float)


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
    """Return the predictions of a probly ``Sample`` as ``(n_samples, n_inputs, n_outputs)``.

    The samples are arrays or tensors (e.g. logits) or categorical distributions (e.g. of a Laplace
    approximation), whose probabilities are used. Other representations, e.g. the Dirichlet
    distribution of an evidential model or a credal set, are returned as they are, for
    ``probly.quantification``.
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


def _shared_mask_dropouts(parts: list[Any], torch: Any) -> list[tuple[Any, str, Any, Any]]:
    """The dropout layers of the model, each with probly's ``SharedMaskDropout`` to replace it.

    Models bring their own dropout layers (e.g. the classifier of VGG16, the hidden dropout of
    transformers models), which probly switches on while it samples. They draw one mask per input,
    so a prediction would depend on the other inputs of its batch. During a prediction they are
    replaced by a dropout with the same ``p`` whose mask is shared by the batch.

    Returns:
        ``(parent, name, original, replacement)`` for every such layer.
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


def _representer_error(representer: Any, error: Exception) -> RuntimeError:
    """Explain an error of the representer: mostly a probly method that does not fit the model."""
    predictor = type(getattr(representer, "predictor", representer)).__name__
    msg = (
        f"The probly representer ({type(representer).__name__} of a {predictor}) failed on the "
        f"input: {type(error).__name__}: {error}\n"
    )
    if "ModelOutput" in str(error) or "ClassifierOutput" in str(error):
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

    Every kind of probly representer works: samplers of random models (dropout, dropconnect,
    Bayesian, ...), ensembles, Laplace approximations (samples of distributions) and representers
    of models that predict a distribution or credal set (returned as they are, for
    ``probly.quantification``).

    For torch models, array batches become tensors on the device of the model (floats in the dtype
    of its weights, integers such as token ids stay integers) and the model runs without gradients
    in evaluation mode, e.g. with fixed batch normalization; probly switches on random layers such
    as dropout itself while it samples. The model's own dropout layers then share their mask
    across the batch (see :func:`_shared_mask_dropouts`), so that a prediction does not depend on
    the other inputs of its batch. The modes of the model are restored after every call. A
    batch that is a dict (e.g. ``input_ids`` and ``attention_mask``) is passed as keyword arguments.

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
    device = weight.device if weight is not None else "cpu"
    dtype = weight.dtype if weight is not None else None

    @contextlib.contextmanager
    def seeded() -> Iterator[None]:
        if torch is None or seed is None:
            yield
            return
        devices = {p.device for m in modules for p in m.parameters() if p.device.type != "cpu"}
        devices = sorted(devices, key=str)
        with torch.random.fork_rng(
            devices=devices, device_type=devices[0].type if devices else "cuda"
        ):
            torch.manual_seed(seed)
            yield

    def to_tensor(a: Any) -> Any:
        if not modules or not isinstance(a, np.ndarray):  # no torch model: inputs as they are
            return a
        tensor = torch.as_tensor(a)  # convert on the CPU: e.g. MPS has no float64
        if not tensor.is_floating_point():
            return tensor.to(device)
        return tensor.to(device, dtype or torch.float32)

    def predict_samples(batch: Any) -> Any:
        modes = [part.training for part in parts]
        no_grad = torch.no_grad() if torch is not None else contextlib.nullcontext()
        try:  # evaluation mode only while predicting: the user's model keeps its modes
            for part in parts:
                part.training = False
            for parent, name, _, replacement in shared:
                setattr(parent, name, replacement)
            with no_grad, seeded():
                try:
                    if isinstance(batch, dict):
                        inputs = {key: to_tensor(value) for key, value in batch.items()}
                        sample = representer(**inputs)
                    else:
                        sample = representer(to_tensor(batch))
                except (AttributeError, TypeError, ValueError, RuntimeError) as error:
                    raise _representer_error(representer, error) from error
        finally:
            for parent, name, original, _ in shared:
                setattr(parent, name, original)
            for part, mode in zip(parts, modes, strict=True):
                part.training = mode
        return _samples_to_numpy(sample)

    return predict_samples
