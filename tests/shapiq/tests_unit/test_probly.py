"""Tests for the uncertainty explanations of shapiq.probly (without torch)."""

from __future__ import annotations

import numpy as np
import pytest

from shapiq.probly import FeatureMasker, PatchMasker, ProblyExplainer, uncertainty

N_FEATURES = 4
WEIGHTS = np.random.default_rng(0).normal(size=(8, N_FEATURES, 3))  # 8 fixed "ensemble members"


def predict_samples(batch: np.ndarray) -> np.ndarray:
    """Class probabilities ``(n_samples, n_inputs, n_classes)`` of a fixed linear ensemble."""
    x = np.asarray(batch).reshape(len(batch), -1)[:, :N_FEATURES]
    logits = np.einsum("ni,sic->snc", x, WEIGHTS)
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


@pytest.mark.parametrize("kind", ["total", "aleatoric", "epistemic"])
@pytest.mark.parametrize(("index", "max_order"), [("SV", 1), ("k-SII", 2)])
def test_values_add_up_to_uncertainty(kind: str, index: str, max_order: int) -> None:
    """With the exact approximator the values sum to the uncertainty of the whole input."""
    data = np.random.default_rng(1).normal(size=(20, N_FEATURES))
    explainer = ProblyExplainer(
        None,
        data=data,
        predict_samples=predict_samples,
        uncertainty=kind,
        approximator="exact",
        index=index,
        max_order=max_order,
    )
    x = data[0]
    interaction_values = explainer.explain(x)

    full = uncertainty(predict_samples(x[None]), kind)[0]
    assert interaction_values.n_players == N_FEATURES
    assert interaction_values.values.sum() == pytest.approx(full)
    assert explainer.baseline_value == pytest.approx(
        uncertainty(predict_samples(data.mean(axis=0)[None]), kind)[0]
    )


def test_refit_with_other_number_of_players() -> None:
    """fit() resizes the game for a new input and drops the cached values of the last one."""
    image = np.random.default_rng(2).normal(size=(3, 4, 4))
    explainer = ProblyExplainer(
        None, masker=PatchMasker(2), predict_samples=predict_samples, approximator="exact"
    )
    assert explainer.explain(image).n_players == 4
    imputer = explainer.imputer
    grand_value_4 = imputer.grand_coalition_value

    imputer.fit(image[:, :2, :2])  # one patch
    assert imputer.n_players == 1
    assert imputer.grand_coalition.shape == (1,)
    assert imputer.empty_coalition.shape == (1,)
    expected = uncertainty(predict_samples(image[None, :, :2, :2]))[0] - imputer.empty_prediction
    assert imputer.grand_coalition_value == pytest.approx(expected)
    assert imputer.grand_coalition_value != pytest.approx(grand_value_4)


def test_uncertainty_decomposition() -> None:
    """Identical predictions have no epistemic uncertainty; total = aleatoric + epistemic."""
    probs = np.array([[0.2, 0.8], [0.5, 0.5]])
    same = np.stack([probs] * 5)
    assert np.allclose(uncertainty(same, "epistemic"), 0)
    assert np.allclose(uncertainty(same, "total"), uncertainty(same, "aleatoric"))

    preds = predict_samples(np.ones((3, N_FEATURES)))
    total, aleatoric, epistemic = (
        uncertainty(preds, k) for k in ("total", "aleatoric", "epistemic")
    )
    assert np.allclose(total, aleatoric + epistemic)
    assert np.all(epistemic >= -1e-12)

    # regression: means and variances as the two outputs
    reg = np.array([[[1.0, 0.5]], [[3.0, 1.5]]])  # 2 samples, 1 input
    assert uncertainty(reg, "epistemic", "regression") == pytest.approx([1.0])
    assert uncertainty(reg, "aleatoric", "regression") == pytest.approx([1.0])
    assert uncertainty(reg, "total", "regression") == pytest.approx([2.0])


def test_maskers() -> None:
    """Absent players take the baseline; border patches may be smaller."""
    x = np.arange(4.0)
    masked = FeatureMasker(baseline=-1.0).mask(x, np.array([True, False, True, False]))
    assert masked.tolist() == [0.0, -1.0, 2.0, -1.0]

    masker = PatchMasker(2)
    image = np.ones((3, 5, 5))
    assert masker.n_players(image) == 9  # 3 x 3 patches, the last row and column are 1 pixel wide
    coalition = np.ones(9, dtype=bool)
    coalition[8] = False  # bottom-right patch: only pixel (4, 4)
    masked = masker.mask(image, coalition)
    assert masked.shape == image.shape
    assert masked.sum() == image.sum() - 3  # one pixel in each of the 3 channels


def test_invalid_input() -> None:
    """Missing masker data and unknown measures raise errors."""
    with pytest.raises(ValueError, match="masker"):
        ProblyExplainer(None, predict_samples=predict_samples)
    with pytest.raises(TypeError, match="predict_samples"):
        ProblyExplainer(object(), data=np.zeros((2, N_FEATURES)))
    with pytest.raises(ValueError, match="kind"):
        uncertainty(predict_samples(np.ones((1, N_FEATURES))), "unknown")  # type: ignore[arg-type]
