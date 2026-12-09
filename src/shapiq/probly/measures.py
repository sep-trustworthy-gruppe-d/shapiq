"""Uncertainty measures computed from repeated predictions of a model."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

UncertaintyKind = Literal["total", "aleatoric", "epistemic"]
Task = Literal["classification", "regression"]

_PREDS_NDIM = 3  # (n_samples, n_inputs, n_outputs)

__all__ = [
    "Task",
    "UnavailableUncertaintyError",
    "UncertaintyKind",
    "class_probabilities",
    "uncertainty",
]

_KINDS = ("total", "aleatoric", "epistemic")


class UnavailableUncertaintyError(ValueError):
    """probly gives this kind of uncertainty not for the representation of the method.

    E.g. DUQ gives only a total uncertainty, DDU an aleatoric and an epistemic one.
    """


def _entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy over the last axis."""
    p = np.clip(p, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _are_probabilities(preds: np.ndarray) -> bool:
    """Whether every prediction is a probability vector (non-negative, summing to one)."""
    return bool(np.all(preds >= 0) and np.allclose(preds.sum(axis=-1), 1.0, atol=1e-4))


def is_probly_representation(preds: Any) -> bool:  # noqa: ANN401
    """Whether ``preds`` is a probly representation, e.g. a Dirichlet distribution or credal set."""
    module = sys.modules.get("probly.representation")
    return module is not None and isinstance(preds, module.Representation)


def _distribution_probabilities(representation: Any) -> Any:  # noqa: ANN401
    """The class probabilities of a probly representation, or ``None``.

    A categorical distribution gives its own, a Dirichlet distribution those of its mean, a
    credal set those of its barycenter and DDU those of its softmax.
    """
    for candidate in (
        lambda: representation,
        lambda: representation.mean,
        lambda: representation.barycenter,
        lambda: representation.softmax,  # e.g. DDU
    ):
        try:
            return candidate().probabilities
        except (AttributeError, NotImplementedError, TypeError):
            continue
    return None


def class_probabilities(
    preds: Any,  # noqa: ANN401
    *,
    from_logits: bool | None = None,
) -> np.ndarray | None:
    """Return the mean class probabilities per input, ``(n_inputs, n_classes)``.

    Args:
        preds: Repeated predictions ``(n_samples, n_inputs, n_classes)`` (probabilities or logits),
            or a probly representation such as a Dirichlet distribution or a credal set.
        from_logits: Whether the predictions are logits. ``None`` detects it.

    Returns:
        The probabilities averaged over the samples, or ``None`` if the representation gives
        none.
    """
    if is_probly_representation(preds):
        probs = _distribution_probabilities(preds)
        if probs is None:
            return None
        probs = probs.detach().cpu().numpy() if hasattr(probs, "detach") else probs
        probs = np.asarray(probs, dtype=float)
        return probs.reshape(-1, probs.shape[-1])
    preds = preds.detach().cpu().numpy() if hasattr(preds, "detach") else preds
    preds = np.asarray(preds, dtype=float)
    if preds.ndim != _PREDS_NDIM:
        return None
    if from_logits is None:
        from_logits = not _are_probabilities(preds)
    return (_softmax(preds) if from_logits else preds).mean(axis=0)


def _probly_uncertainty(representation: Any, kind: str) -> np.ndarray:  # noqa: ANN401
    """The uncertainty of a probly representation per input, decomposed by ``probly.quantification``.

    Some decompositions draw random numbers, e.g. the Monte Carlo bounds of a Dirichlet level set
    credal set. They run with a fixed seed, so that every coalition is quantified alike.
    """
    from probly.quantification import quantify

    torch = sys.modules.get("torch")
    if torch is None:
        decomposition = quantify(representation)
        value = getattr(decomposition, kind, None)
    else:
        device = getattr(representation, "device", None)
        devices = [device] if device is not None and device.type != "cpu" else []
        with torch.random.fork_rng(
            devices=devices, device_type=devices[0].type if devices else "cuda"
        ):
            torch.manual_seed(0)
            decomposition = quantify(representation)
            value = getattr(decomposition, kind, None)  # computed lazily: inside the seed
    if value is None:
        available = [name for name in _KINDS if hasattr(decomposition, name)]
        msg = (
            f"probly gives no {kind!r} uncertainty for a {type(representation).__name__}, only "
            f"{', '.join(map(repr, available)) or 'none of total, aleatoric and epistemic'}. "
            "Choose one of these with uncertainty=..."
        )
        raise UnavailableUncertaintyError(msg)
    value = value.detach().cpu().numpy() if hasattr(value, "detach") else value
    return np.asarray(value, dtype=float).reshape(-1)


def uncertainty(
    preds: Any,  # noqa: ANN401
    kind: UncertaintyKind | Callable[[np.ndarray], np.ndarray] = "epistemic",
    task: Task = "classification",
    *,
    from_logits: bool | None = None,
) -> np.ndarray:
    """Compute one uncertainty value per input from repeated predictions.

    Classification uses the entropy decomposition: total is the entropy of the mean prediction,
    aleatoric the mean entropy of the single predictions, epistemic their difference. Regression
    uses the variance of the predicted means (epistemic) and the mean of the predicted variances
    (aleatoric, optional second output).

    Other probly representations, e.g. the Dirichlet distribution of an evidential model, are
    decomposed by ``probly.quantification.quantify``.

    Args:
        preds: Predictions of shape ``(n_samples, n_inputs, n_outputs)``. For classification the
            class probabilities (or logits with ``from_logits``), for regression the mean and
            optionally the variance. Or a probly representation with one entry per input.
        kind: ``"total"``, ``"aleatoric"``, ``"epistemic"``, or a function mapping ``preds`` to
            one value per input.
        task: ``"classification"`` or ``"regression"``.
        from_logits: Whether classification outputs are logits. ``None`` (default) treats them as
            logits unless they are probabilities (non-negative and summing to one), so the logits
            of torch and transformers models work directly.

    Returns:
        The uncertainty per input, shape ``(n_inputs,)``.

    Raises:
        ValueError: If the shape, ``kind`` or ``task`` is invalid.
    """
    if is_probly_representation(preds):
        return (
            np.asarray(kind(preds), dtype=float)
            if callable(kind)
            else _probly_uncertainty(preds, kind)
        )
    preds = preds.detach().cpu().numpy() if hasattr(preds, "detach") else preds
    preds = np.asarray(preds, dtype=float)
    if preds.ndim == _PREDS_NDIM - 1:  # a single output per input
        preds = preds[..., None]
    if preds.ndim != _PREDS_NDIM:
        msg = f"preds needs the shape (n_samples, n_inputs, n_outputs), got {preds.shape}."
        raise ValueError(msg)

    if callable(kind):
        return np.asarray(kind(preds), dtype=float).reshape(-1)

    if task == "classification":
        if from_logits is None:
            from_logits = not _are_probabilities(preds)
        probs = _softmax(preds) if from_logits else preds
        total = _entropy(probs.mean(axis=0))
        aleatoric = _entropy(probs).mean(axis=0)
        epistemic = total - aleatoric
    elif task == "regression":
        epistemic = preds[..., 0].var(axis=0)
        aleatoric = preds[..., 1].mean(axis=0) if preds.shape[-1] > 1 else np.zeros_like(epistemic)
        total = epistemic + aleatoric
    else:
        msg = f"task must be 'classification' or 'regression', got {task!r}."
        raise ValueError(msg)

    values = {"total": total, "aleatoric": aleatoric, "epistemic": epistemic}
    if kind not in values:
        msg = f"kind must be one of {list(values)} or a callable, got {kind!r}."
        raise ValueError(msg)
    return values[kind]
