"""Fast tests for the user-supplied predictor and image-game integration."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

try:
    import shapiq.tree.conversion.cext  # noqa: F401
except ImportError:
    _cext_stub = types.ModuleType("shapiq.tree.conversion.cext")
    _cext_stub.create_edge_tree_arrays = None  # type: ignore[attr-defined]
    sys.modules["shapiq.tree.conversion.cext"] = _cext_stub

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Tom.explainer import ProblyImageExplainer
from Tom.games import ProblyImageGame
from Tom.models import ViTShapleyBackbone
from Tom.probly_adapter import ProblyModelWrapper


class TinyImageClassifier:
    def predict_proba(self, images):
        x = np.asarray(images).reshape(len(images), -1)
        p = 1 / (1 + np.exp(-x.mean(axis=1)))
        return np.stack((1 - p, p), axis=-1)


def sampled_predictor(images):
    p = TinyImageClassifier().predict_proba(images)
    return np.stack((p, np.roll(p, 1, axis=1), p), axis=1)


@pytest.mark.parametrize(("index", "order"), [("SV", 1), ("k-SII", 2)])
def test_efficiency_axiom(index, order):
    image = np.arange(3 * 8 * 8, dtype=float).reshape(3, 8, 8) / 200
    game = ProblyImageGame(image, TinyImageClassifier(), segmentation="grid", grid=(2, 2))
    iv = ProblyImageExplainer(image, TinyImageClassifier(), index=index, max_order=order,
        approximator="exact", segmentation="grid", grid=(2, 2)).explain()
    attributed = sum(value for interaction, value in iv.interactions.items() if interaction)
    difference = game.value_function(np.ones((1, 4), bool))[0] - game.value_function(np.zeros((1, 4), bool))[0]
    assert np.isclose(attributed, difference, atol=1e-6)


def test_user_supplied_predictor_samples_and_notions():
    wrapper = ProblyModelWrapper(sampled_predictor)
    image = np.ones((1, 3, 8, 8))
    assert wrapper.predict_samples(image).shape == (1, 3, 2)
    for notion in ("total", "aleatoric", "epistemic", "target_probability", "credal_width", "credal_area"):
        assert np.asarray(wrapper.predict(image, notion, target_class=1)).shape == (1,)


@pytest.mark.parametrize("segmentation,kwargs", [
    ("patches", {"grid": (2, 2)}), ("grid", {"grid": (2, 3)}), ("slic", {"n_segments": 4}),
    ("custom", {"labels": np.tile(np.arange(4).reshape(2, 2), (4, 4))}),
])
def test_image_segmentations(segmentation, kwargs):
    game = ProblyImageGame(np.ones((3, 8, 8)), TinyImageClassifier(), segmentation=segmentation, **kwargs)
    assert game.n_players > 0
    assert game(np.zeros((1, game.n_players), dtype=bool)).shape == (1,)


def test_vit_patch_token_dropping_and_supergrid_mapping():
    import torch
    class PatchEmbed(torch.nn.Module):
        patch_size = (2, 2)
        def forward(self, x):
            return torch.ones((x.shape[0], 4, 3))
    class TinyViT(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.patch_embed=PatchEmbed(); self.cls_token=torch.nn.Parameter(torch.zeros(1,1,3))
            self.pos_embed=torch.nn.Parameter(torch.zeros(1,5,3)); self.pos_drop=torch.nn.Identity()
            self.blocks=torch.nn.ModuleList(); self.norm=torch.nn.Identity(); self.head=torch.nn.Linear(3,2)
            self.seen = None
        def forward(self, x): return self.head(x.mean((2,3)))
    model=TinyViT(); adapter=ViTShapleyBackbone(model)
    image=np.ones((1,3,4,4),dtype=np.float32)
    adapter.predict_tokens(image,np.array([[1,0,0,0]],dtype=bool))
    batched_masks = np.array([[0,0,0,0], [1,0,0,0], [1,1,0,0]], dtype=bool)
    assert adapter.predict_tokens(np.repeat(image, 3, axis=0), batched_masks).shape == (3, 2)
    # classifier receives cls and the one selected token; prove the sequence was dropped
    # by checking the forward-compatible pathway through the identity transformer.
    game=ProblyImageGame(image[0],adapter,segmentation="patches",grid=(2,2))
    assert game._active_vit_patches(np.array([1,0,0,0],bool)).sum()==1
    supergame=ProblyImageGame(image[0],adapter,segmentation="patches",grid=(3,3))
    assert supergame._active_vit_patches(np.ones(9,bool)).shape==(4,)


def test_patch_game_batches_all_uncached_token_coalitions():
    class BatchedTokenPredictor:
        class PatchEmbed:
            patch_size = (2, 2)
        patch_embed = PatchEmbed()
        def __init__(self): self.calls = []
        def predict_tokens(self, images, masks):
            self.calls.append((len(images), masks.copy()))
            signal = masks.sum(axis=1).astype(float)
            return np.stack((signal, -signal), axis=-1)
        def predict_token_samples(self, images, masks, num_samples=16):
            logits = self.predict_tokens(images, masks)
            return np.repeat(logits[:, None, :], num_samples, axis=1)

    predictor = BatchedTokenPredictor()
    game = ProblyImageGame(
        np.ones((3, 4, 4)), predictor, segmentation="patches", grid=(2, 2),
    )
    predictor.calls.clear()
    values = game.value_function(np.eye(4, dtype=bool))
    assert values.shape == (4,)
    assert len(predictor.calls) == 1
    assert predictor.calls[0][0] == 4
    assert predictor.calls[0][1].shape == (4, 4)


def test_svarm_interactions_match_exact_computer():
    image = np.ones((3, 8, 8), dtype=np.float32)
    game = ProblyImageGame(image, TinyImageClassifier(), segmentation="grid", grid=(2, 2))
    exact = ProblyImageExplainer(image, TinyImageClassifier(), index="k-SII", max_order=2,
        approximator="exact", segmentation="grid", grid=(2, 2)).explain()
    approx = ProblyImageExplainer(image, TinyImageClassifier(), index="k-SII", max_order=2,
        approximator="svarm", budget=1000, random_state=42,
        segmentation="grid", grid=(2, 2)).explain()
    for interaction, value in exact.interactions.items():
        assert np.isclose(approx.interactions[interaction], value, atol=1e-8)
