"""Variants A and B give the same game when they are set up with the same model and settings.

Variant A is built here by hand, as its docstring describes: wrap the Hugging Face model such that
it returns logits, give it a mask token, insert probly's dropout, and build a representer. The
test does not reuse any of variant B's code for this, so it checks that B wires the model, the
mask, the players, and the seed the same way.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from shapiq_games.probly_uncertainty import (
    ProblyUncertaintyGame,
    ProblyViT,
    RepresenterPredictor,
)
from shapiq_games.vision._regions import token_players

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("probly")

GRID = 2
N_PLAYERS = GRID * GRID
SETTINGS = {"p": 0.3, "num_samples": 5, "seed": 7, "batch_size": 4}
ALL_COALITIONS = np.array(list(itertools.product([False, True], repeat=N_PLAYERS)))


def _tiny_vit():
    """A ViT on 32 x 32 images with 8 x 8 patches, i.e. a 4 x 4 patch grid, and 5 classes."""
    torch.manual_seed(0)
    config = transformers.ViTConfig(
        image_size=32,
        patch_size=8,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=5,
    )
    return transformers.ViTForImageClassification(config).eval()


def _pixel_values():
    return torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(1))


class Logits(torch.nn.Module):
    """Return the logits of a Hugging Face vision transformer as a tensor."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values, bool_masked_pos=None):
        return self.model(pixel_values=pixel_values, bool_masked_pos=bool_masked_pos).logits


def _variant_a(seed: int = SETTINGS["seed"]) -> RepresenterPredictor:
    from probly import method
    from probly.representer import representer

    model = _tiny_vit()
    model.vit.embeddings.mask_token = torch.nn.Parameter(torch.zeros(1, 1, 16))
    predictor = method.dropout(
        Logits(model), p=SETTINGS["p"], predictor_type="logit_classifier", shared_mask=True
    )
    members = representer(predictor, num_samples=SETTINGS["num_samples"])
    return RepresenterPredictor(
        members,
        _pixel_values(),
        token_players(4, GRID, GRID),
        seed=seed,
        batch_size=SETTINGS["batch_size"],
    )


def _variant_b() -> ProblyViT:
    return ProblyViT(_tiny_vit(), _pixel_values(), grid=GRID, **SETTINGS)


def test_both_variants_give_the_same_members() -> None:
    np.testing.assert_array_equal(_variant_a()(ALL_COALITIONS), _variant_b()(ALL_COALITIONS))


@pytest.mark.parametrize("uncertainty", ["total", "aleatoric", "epistemic"])
def test_both_variants_give_the_same_game(uncertainty: str) -> None:
    game_a = ProblyUncertaintyGame(_variant_a(), N_PLAYERS, uncertainty=uncertainty)
    game_b = ProblyUncertaintyGame(_variant_b(), N_PLAYERS, uncertainty=uncertainty)
    assert game_a.empty_value == game_b.empty_value
    np.testing.assert_array_equal(game_a(ALL_COALITIONS), game_b(ALL_COALITIONS))


def test_another_seed_gives_other_members() -> None:
    """Guards the tests above: the members depend on the seed, so equality is not trivial."""
    assert not np.allclose(_variant_a(seed=8)(ALL_COALITIONS), _variant_b()(ALL_COALITIONS))
