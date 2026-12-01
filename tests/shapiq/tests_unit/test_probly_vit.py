"""Tests for ProblyViT with a tiny randomly initialized vision transformer (no download)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("probly")

from shapiq.probly import ProblyExplainer, ProblyViT, uncertainty  # noqa: E402

IMAGE_SIZE, PATCH_SIZE, N_CLASSES = 24, 4, 3  # a 6 x 6 token grid, grouped into 3 x 3 players


@pytest.fixture
def token_model() -> SimpleNamespace:
    """A stand-in for ``ViTTokenModel`` with the attributes ProblyViT reads."""
    torch.manual_seed(0)
    config = transformers.ViTConfig(
        image_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=N_CLASSES,
    )
    vit = transformers.ViTForImageClassification(config).eval()
    # as ViTTokenModel: a zero mask token keeps only the position embedding of masked patches
    vit.vit.embeddings.mask_token = torch.nn.Parameter(torch.zeros(1, 1, config.hidden_size))

    def processor(images: list, return_tensors: str) -> dict:
        pixels = np.stack([np.asarray(i, dtype=np.float32) / 255 for i in images])
        return {"pixel_values": torch.as_tensor(pixels).permute(0, 3, 1, 2)}

    return SimpleNamespace(
        _torch=torch,
        _model=vit,
        _processor=processor,
        n_players=9,
        image=np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8),
        categories=[f"class {i}" for i in range(N_CLASSES)],
    )


@pytest.fixture
def image() -> np.ndarray:
    """A random RGB image."""
    return np.random.default_rng(0).integers(0, 256, (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)


def masked_batch(model: ProblyViT, tokens: np.ndarray) -> np.ndarray:
    """Tokens of three coalitions: all players, every second player, no player."""
    coalitions = [np.ones(9, bool), np.arange(9) % 2 == 0, np.zeros(9, bool)]
    return np.stack([model.masker.mask(tokens, c) for c in coalitions])


def test_seeded_predictions_repeat_and_ignore_the_batch(token_model, image) -> None:
    """With a seed the random models are fixed: same output per call and per batch size."""
    model = ProblyViT(method="dropout", p=0.5, n_samples=4, token_model=token_model)
    assert any(type(m).__name__ == "SharedDropout" for m in model.model.modules())

    batch = masked_batch(model, model.prepare(image))
    preds = model.predict_samples(batch)
    assert preds.shape == (4, 3, N_CLASSES)
    np.testing.assert_allclose(model.predict_samples(batch), preds)
    np.testing.assert_allclose(model.predict_samples(batch[:1]), preds[:, :1], atol=1e-6)
    assert not np.allclose(preds[0], preds[1])  # the samples are different random models


def test_unseeded_predictions_are_random(token_model, image) -> None:
    """Without a seed every call draws new dropout masks."""
    model = ProblyViT(method="dropout", p=0.5, random_state=None, token_model=token_model)
    tokens = model.prepare(image)[None]
    assert not np.allclose(model.predict_samples(tokens), model.predict_samples(tokens))


def test_ensemble_has_one_sample_per_member(token_model, image) -> None:
    """An ensemble predicts once per member, independent of n_samples."""
    model = ProblyViT(method="ensemble", num_members=3, n_samples=8, token_model=token_model)
    assert model.predict_samples(model.prepare(image)[None]).shape == (3, 1, N_CLASSES)


def test_explanation_adds_up_to_the_uncertainty_of_the_image(token_model, image) -> None:
    """End to end: the exact values sum to the uncertainty of the whole image."""
    model = ProblyViT(method="dropout", p=0.5, n_samples=4, token_model=token_model)
    explainer = ProblyExplainer(model, uncertainty="epistemic", approximator="exact")
    interaction_values = explainer.explain(image)

    full = uncertainty(model.predict_samples(model.prepare(image)[None]), "epistemic")[0]
    assert interaction_values.n_players == 9
    assert interaction_values.values.sum() == pytest.approx(full, abs=1e-6)


def test_invalid_method(token_model) -> None:
    """Only the supported probly methods are accepted."""
    with pytest.raises(ValueError, match="method"):
        ProblyViT(method="unknown", token_model=token_model)
