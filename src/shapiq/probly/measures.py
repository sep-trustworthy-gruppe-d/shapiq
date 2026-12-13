"""Uncertainty measures computed from repeated predictions of a model."""

from __future__ import annotations

import contextlib
import sys
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

UncertaintyKind = Literal["total", "aleatoric", "epistemic"]
ValueKind = Literal["total", "aleatoric", "epistemic", "probability"]
"""What a game explains: an uncertainty, or the probability of a class."""
Task = Literal["classification", "regression"]

_PREDS_NDIM = 3  # (n_samples, n_inputs, n_outputs)
_KINDS = ("total", "aleatoric", "epistemic")

__all__ = [
    "Task",
    "UnavailableUncertaintyError",
    "UncertaintyKind",
    "ValueKind",
    "class_probabilities",
    "uncertainty",
]


class UnavailableUncertaintyError(ValueError):
    """probly gives this kind of uncertainty not for the method (e.g. DUQ gives only a total one)."""


def to_numpy(a: Any) -> np.ndarray:  # noqa: ANN401
    """Convert arrays and ``torch`` tensors to a float NumPy array."""
    return np.asarray(a.detach().cpu().numpy() if hasattr(a, "detach") else a, dtype=float)


@contextlib.contextmanager
def fixed_seed(seed: int | None, devices: Iterable[Any] = ()) -> Iterator[None]:
    """Run with this torch seed and restore the random state afterwards (``None``: no seed)."""
    torch = sys.modules.get("torch")
    if torch is None or seed is None:
        yield
        return
    devices = sorted({d for d in devices if d.type != "cpu"}, key=str)
    with torch.random.fork_rng(devices=devices, device_type=devices[0].type if devices else "cuda"):
        torch.manual_seed(seed)
        yield


def _entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy over the last axis."""
    p = np.clip(p, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _probabilities(preds: np.ndarray, from_logits: bool | None) -> np.ndarray:  # noqa: FBT001
    """Probabilities of samples that are logits or probabilities (``None``: detect it)."""
    if from_logits is None:  # probabilities are non-negative and sum to one
        from_logits = not (np.all(preds >= 0) and np.allclose(preds.sum(-1), 1.0, atol=1e-4))
    return _softmax(preds) if from_logits else preds


def is_probly_representation(preds: Any) -> bool:  # noqa: ANN401
    """Whether ``preds`` is a probly representation, e.g. a Dirichlet distribution or credal set."""
    module = sys.modules.get("probly.representation")
    return module is not None and isinstance(preds, module.Representation)


def _distribution_probabilities(representation: Any) -> Any:  # noqa: ANN401
    """The class probabilities of a probly representation (of its mean, barycenter, ...) or None."""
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
        The probabilities averaged over the samples, or ``None`` if the representation gives none.
    """
    if is_probly_representation(preds):
        probs = _distribution_probabilities(preds)
        return None if probs is None else to_numpy(probs).reshape(-1, probs.shape[-1])
    preds = to_numpy(preds)
    if preds.ndim != _PREDS_NDIM:
        return None
    return _probabilities(preds, from_logits).mean(axis=0)


def _probly_uncertainty(representation: Any, kind: str) -> np.ndarray:  # noqa: ANN401
    """The uncertainty of a probly representation per input, from ``probly.quantification``.

    Some decompositions draw random numbers (e.g. Monte Carlo bounds of a credal set): they run
    with a fixed seed, so that every coalition is quantified alike.
    """
    from probly.quantification import quantify

    device = getattr(representation, "device", None)
    with fixed_seed(0, [] if device is None else [device]):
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
    return to_numpy(value).reshape(-1)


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
    (aleatoric, optional second output). Other probly representations (e.g. the Dirichlet
    distribution of an evidential model) are decomposed by ``probly.quantification.quantify``.

    Args:
        preds: Predictions ``(n_samples, n_inputs, n_outputs)``: class probabilities or logits, or
            the mean and optionally the variance for regression. Or a probly representation.
        kind: ``"total"``, ``"aleatoric"``, ``"epistemic"``, or a function mapping ``preds`` to
            one value per input.
        task: ``"classification"`` or ``"regression"``.
        from_logits: Whether classification outputs are logits. ``None`` treats them as logits
            unless they are probabilities (non-negative and summing to one).

    Returns:
        The uncertainty per input, shape ``(n_inputs,)``.

    Raises:
        ValueError: If the shape, ``kind`` or ``task`` is invalid.
    """
    if is_probly_representation(preds):
        return to_numpy(kind(preds)) if callable(kind) else _probly_uncertainty(preds, kind)
    preds = to_numpy(preds)
    if preds.ndim == _PREDS_NDIM - 1:  # a single output per input
        preds = preds[..., None]
    if preds.ndim != _PREDS_NDIM:
        msg = f"preds needs the shape (n_samples, n_inputs, n_outputs), got {preds.shape}."
        raise ValueError(msg)
    if callable(kind):
        return to_numpy(kind(preds)).reshape(-1)

    if task == "classification":
        probs = _probabilities(preds, from_logits)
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
