"""Uncertainty measures computed from repeated predictions of a model."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from probly.quantification import quantify
from probly.representation import Representation

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

UncertaintyKind = Literal["total", "aleatoric", "epistemic"]
Task = Literal["classification", "regression"]

KINDS: tuple[UncertaintyKind, ...] = ("total", "aleatoric", "epistemic")
_PREDS_NDIM = 3  # (n_samples, n_inputs, n_outputs)

__all__ = [
    "KINDS",
    "Task",
    "UncertaintyKind",
    "class_probabilities",
    "uncertainties",
    "uncertainty",
]


def to_numpy(a: Any) -> np.ndarray:  # noqa: ANN401
    """Convert arrays and ``torch`` tensors to a float NumPy array."""
    return np.asarray(a.detach().cpu().numpy() if hasattr(a, "detach") else a, dtype=float)


@contextlib.contextmanager
def fixed_seed(seed: int, devices: Iterable[torch.device] = ()) -> Iterator[None]:
    """Run with this torch seed and restore the random state afterwards."""
    gpus: list[Any] = sorted({d for d in devices if d.type != "cpu"}, key=str)
    with torch.random.fork_rng(devices=gpus, device_type=gpus[0].type if gpus else "cuda"):
        torch.manual_seed(seed)
        yield


def _entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy over the last axis."""
    p = np.clip(p, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def _sample_probabilities(preds: np.ndarray) -> np.ndarray:
    """The probabilities of samples that are probabilities (they sum to one) or else logits."""
    if preds.shape[-1] == 1:
        msg = (
            "The classifier has a single output, so its classes are unknown. Return two: the "
            "probabilities [1 - p, p], or the logits [0, z]."
        )
        raise ValueError(msg)
    if np.all(preds >= 0) and np.allclose(preds.sum(axis=-1), 1.0, atol=1e-3):
        return preds
    e = np.exp(preds - preds.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def class_probabilities(preds: Any) -> np.ndarray | None:  # noqa: ANN401
    """Return the mean class probabilities per input, ``(n_inputs, n_classes)``.

    Args:
        preds: Predictions of a classifier, as for :func:`uncertainty`.

    Returns:
        The probabilities averaged over the samples (of the mean or barycenter of another
        representation), or ``None`` if the representation gives none.
    """
    if not isinstance(preds, Representation):
        return _sample_probabilities(to_numpy(preds)).mean(axis=0)
    for name in (None, "mean", "barycenter", "softmax"):  # Dirichlet, credal set, DDU
        try:
            probs = (preds if name is None else getattr(preds, name)).probabilities
        except (AttributeError, NotImplementedError, TypeError):
            continue
        return to_numpy(probs).reshape(-1, probs.shape[-1])
    return None


def uncertainties(preds: Any, task: Task = "classification") -> dict[str, np.ndarray]:  # noqa: ANN401
    """Return the uncertainties of :func:`uncertainty` by kind, those that probly gives."""
    if isinstance(preds, Representation):
        device = getattr(preds, "device", None)
        # some decompositions draw random numbers (and compute their values lazily): fix the seed
        with fixed_seed(0, [] if device is None else [device]):
            decomposition = quantify(preds)
            values = {kind: getattr(decomposition, kind, None) for kind in KINDS}
        return {k: to_numpy(v).reshape(-1) for k, v in values.items() if v is not None}

    preds = to_numpy(preds)
    if preds.ndim != _PREDS_NDIM:
        msg = f"preds needs the shape (n_samples, n_inputs, n_outputs), got {preds.shape}."
        raise ValueError(msg)
    if task == "classification":
        probs = _sample_probabilities(preds)
        total, aleatoric = _entropy(probs.mean(axis=0)), _entropy(probs).mean(axis=0)
        return {"total": total, "aleatoric": aleatoric, "epistemic": total - aleatoric}
    if task == "regression":
        epistemic = preds[..., 0].var(axis=0)
        aleatoric = preds[..., 1].mean(axis=0) if preds.shape[-1] > 1 else np.zeros_like(epistemic)
        return {"total": epistemic + aleatoric, "aleatoric": aleatoric, "epistemic": epistemic}
    msg = f"task must be 'classification' or 'regression', got {task!r}."
    raise ValueError(msg)


def uncertainty(
    preds: Any,  # noqa: ANN401
    kind: UncertaintyKind = "epistemic",
    task: Task = "classification",
) -> np.ndarray:
    """Compute one uncertainty value per input from repeated predictions.

    Classification uses the entropy decomposition: total is the entropy of the mean prediction,
    aleatoric the mean entropy of the single predictions, epistemic their difference. Regression
    uses the variance of the predicted means (epistemic) and the mean of the predicted variances
    (aleatoric, optional second output). Other probly representations (e.g. the Dirichlet
    distribution of an evidential model) are decomposed by ``probly.quantification.quantify``.

    Args:
        preds: Predictions ``(n_samples, n_inputs, n_outputs)``: class probabilities or logits
            (detected), or the mean and optionally the variance for regression. Or a probly
            representation.
        kind: ``"total"``, ``"aleatoric"`` or ``"epistemic"``.
        task: ``"classification"`` or ``"regression"``.

    Returns:
        The uncertainty per input, shape ``(n_inputs,)``.

    Raises:
        ValueError: If the shape or ``task`` is invalid, or probly does not give this ``kind``.
    """
    values = uncertainties(preds, task)
    if kind not in values:
        msg = f"kind must be one of {list(values)} for these predictions, got {kind!r}."
        raise ValueError(msg)
    return values[kind]
