"""CPU integration coverage for Probly's ViT bridge and this Shapiq explainer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROBLY_TOM = Path(__file__).resolve().parents[4] / "probly" / "experiments" / "group-d_experiments" / "Tom"
if not PROBLY_TOM.is_dir():
    pytest.skip("sibling probly repository is not available", allow_module_level=True)
sys.path.insert(0, str(PROBLY_TOM))

pytest.importorskip("timm")
import timm

from vit_probly_bridge import build_probly_vit
from Tom import ProblyImageExplainer, ProblyModelWrapper


def test_probly_vit_runs_through_shapiq_image_explainer():
    model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=False,
        img_size=24,
        patch_size=8,
        embed_dim=24,
        depth=1,
        num_heads=2,
        num_classes=3,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
    )
    predictor = build_probly_vit(model, num_samples=2, dropout_p=0.2, device="cpu")
    image = np.random.default_rng(42).random((24, 24, 3), dtype=np.float32)
    wrapper = ProblyModelWrapper(predictor, num_samples=2)
    explainer = ProblyImageExplainer(
        image,
        wrapper,
        notion="epistemic",
        segmentation="patches",
        grid=(3, 3),
        index="k-SII",
        max_order=2,
        approximator="regression",
        budget=32,
        random_state=0,
    )
    values = explainer.explain()
    assert values is not None
    assert explainer.game.n_players == 9
