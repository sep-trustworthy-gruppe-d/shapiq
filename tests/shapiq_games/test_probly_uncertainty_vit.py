"""Variant B: the vision transformer predictor, tested with a tiny random ViT (no download)."""

from __future__ import annotations

import itertools
import os

import numpy as np
import pytest

from shapiq import ExactComputer
from shapiq_games.probly_uncertainty import ProblyUncertaintyGame, ProblyViT

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("probly")

N_PLAYERS = 4
ALL_COALITIONS = np.array(list(itertools.product([False, True], repeat=N_PLAYERS)))


def _tiny_vit(**config):
    """A ViT on 32 x 32 images with 8 x 8 patches, i.e. a 4 x 4 patch grid, and 5 classes."""
    torch.manual_seed(0)
    settings = {
        "image_size": 32,
        "patch_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "intermediate_size": 32,
        "num_labels": 5,
        **config,
    }
    return transformers.ViTForImageClassification(transformers.ViTConfig(**settings)).eval()


def _pixel_values():
    return torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(1))


def _predictor(model=None, **kwargs) -> ProblyViT:
    arguments = {"grid": 2, "p": 0.3, "num_samples": 5, **kwargs}
    return ProblyViT(model or _tiny_vit(), _pixel_values(), **arguments)


def test_probabilities_have_one_row_per_coalition_member_and_class() -> None:
    probabilities = _predictor()(ALL_COALITIONS)
    assert probabilities.shape == (len(ALL_COALITIONS), 5, 5)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, rtol=1e-5)


def test_the_given_model_stays_unchanged() -> None:
    model = _tiny_vit()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    _predictor(model)(ALL_COALITIONS[:2])
    assert model.vit.embeddings.mask_token is None
    assert not model.training
    assert len(list(model.modules())) == len(list(_tiny_vit().modules()))  # no dropout added
    after = model.state_dict()
    assert before.keys() == after.keys()
    assert all(torch.equal(before[name], after[name]) for name in before)


@pytest.mark.parametrize("dropout", [0.0, 0.5])
def test_a_coalition_gets_the_same_members_in_every_call_and_batch(dropout: float) -> None:
    model = _tiny_vit(hidden_dropout_prob=dropout)  # the model's own dropout must not matter
    predictor = _predictor(model, batch_size=5)
    together = predictor(ALL_COALITIONS)
    again = predictor(ALL_COALITIONS)
    one_by_one = np.concatenate([predictor(row[None]) for row in ALL_COALITIONS])
    reversed_order = predictor(ALL_COALITIONS[::-1])[::-1]
    np.testing.assert_allclose(together, again)
    np.testing.assert_allclose(together, one_by_one, rtol=1e-5)
    np.testing.assert_allclose(together, reversed_order, rtol=1e-5)


def test_the_members_differ_and_hiding_patches_changes_the_prediction() -> None:
    probabilities = _predictor()(ALL_COALITIONS[[0, -1]])  # empty and grand coalition
    assert not np.allclose(probabilities[1, 0], probabilities[1, 1])
    assert not np.allclose(probabilities[0], probabilities[1])


def test_the_call_does_not_change_the_global_random_state() -> None:
    predictor = _predictor()  # building the model draws its own random weights
    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)
    predictor(ALL_COALITIONS[:3])
    assert torch.equal(torch.rand(1), expected)


@pytest.mark.parametrize(
    ("grid", "expected"),
    [
        (1, np.zeros((4, 4), dtype=int)),
        (2, np.array([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]])),
        (3, np.array([[0, 0, 1, 2], [0, 0, 1, 2], [3, 3, 4, 5], [6, 6, 7, 8]])),
        (4, np.arange(16).reshape(4, 4)),
    ],
)
def test_the_players_are_a_grid_over_the_patches(grid: int, expected: np.ndarray) -> None:
    predictor = _predictor(grid=grid)
    assert predictor.n_players == grid * grid
    np.testing.assert_array_equal(predictor.patch_players, expected)


def test_the_categories_come_from_the_model_config() -> None:
    assert _predictor().categories == [f"LABEL_{i}" for i in range(5)]


def test_the_game_with_the_vit_is_efficient_and_additive() -> None:
    predictor = _predictor()
    phi = {}
    for name in ("total", "aleatoric", "epistemic"):
        game = ProblyUncertaintyGame(predictor, N_PLAYERS, uncertainty=name)
        values = ExactComputer(game, N_PLAYERS)(index="SV", order=1)
        phi[name] = np.array([values[(i,)] for i in range(N_PLAYERS)])
        grand = game(np.ones((1, N_PLAYERS), dtype=bool))[0]
        assert phi[name].sum() == pytest.approx(grand, abs=1e-6)
    np.testing.assert_allclose(phi["total"], phi["aleatoric"] + phi["epistemic"], atol=1e-6)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"grid": 0}, "between 1 and 4"),
        ({"grid": 5}, "between 1 and 4"),
        ({"num_samples": 0}, "at least one"),
    ],
)
def test_invalid_arguments_are_rejected(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _predictor(**kwargs)


@pytest.mark.skipif(
    os.environ.get("SHAPIQ_RUN_HEAVY_TESTS") != "1",
    reason="set SHAPIQ_RUN_HEAVY_TESTS=1 to run tests that download models and data",
)
def test_the_pretrained_vit_has_a_12_by_12_patch_grid() -> None:
    image = np.random.default_rng(0).integers(0, 256, size=(100, 120, 3), dtype=np.uint8)
    predictor = ProblyViT.from_pretrained(image, grid=2, p=0.1, num_samples=2)
    assert predictor.patch_players.shape == (12, 12)
    assert len(predictor.categories) == 1000
    probabilities = predictor(np.array([[True, False, False, True]]))
    assert probabilities.shape == (1, 2, 1000)
