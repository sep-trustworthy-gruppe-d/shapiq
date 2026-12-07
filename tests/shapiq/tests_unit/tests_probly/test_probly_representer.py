"""Tests for explaining probly representers with a tiny vision transformer (no download)."""

from __future__ import annotations

import matplotlib as mpl
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("probly")

from probly.representer import Representer, representer  # noqa: E402
from probly.transformation import dropout, ensemble  # noqa: E402

from shapiq.probly import CallableMasker, ProblyExplainer, uncertainty  # noqa: E402
from shapiq.probly.plot import player_images  # noqa: E402
from shapiq.probly.representer import is_probly_representer  # noqa: E402

mpl.use("Agg")

IMAGE_SIZE, GRID, N_CLASSES = 24, 3, 3  # 3 x 3 regions are the players


class ViTLogits(torch.nn.Module):
    """A tiny randomly initialized ViT that returns its logits."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        config = transformers.ViTConfig(
            image_size=IMAGE_SIZE,
            patch_size=4,
            num_channels=3,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            num_labels=N_CLASSES,
        )
        self.vit = transformers.ViTForImageClassification(config).eval()

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vit(pixel_values=pixel_values).logits


@pytest.fixture
def image() -> np.ndarray:
    """Random pixel values ``(C, H, W)`` as a ViT expects them."""
    return np.random.default_rng(0).normal(size=(3, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)


def test_representers_are_recognized() -> None:
    rep = representer(ensemble(ViTLogits(), num_members=2))
    assert is_probly_representer(rep)
    assert not is_probly_representer(ViTLogits())
    assert not is_probly_representer(lambda x: x)


def test_ensemble_explanation_adds_up_to_the_uncertainty_of_the_image(image) -> None:
    rep = representer(ensemble(ViTLogits(), num_members=3))  # deterministic
    explainer = ProblyExplainer(
        rep, grid=GRID, uncertainty="total", index="SV", approximator="exact"
    )
    interaction_values = explainer.explain(image)
    assert interaction_values.n_players == GRID**2
    # the logits are detected and turned into probabilities
    with torch.no_grad():
        logits = rep(torch.as_tensor(image[None])).samples.numpy()
    full = uncertainty(logits, "total", from_logits=True)[0]
    assert interaction_values.values.sum() == pytest.approx(full, abs=1e-5)


def test_mc_dropout_representer(image) -> None:
    rep = representer(dropout(ViTLogits(), p=0.2, shared_mask=True), num_samples=4)
    explainer = ProblyExplainer(rep, data=image[None], patch_size=8, index="k-SII", max_order=2)
    interaction_values = explainer.explain(image, budget=2**9)
    assert np.all(np.isfinite(interaction_values.values))
    assert explainer.baseline_value >= 0


def test_plots_of_image_explanations(image) -> None:
    rep = representer(ensemble(ViTLogits(), num_members=2))
    explainer = ProblyExplainer(rep, grid=GRID, index="k-SII", max_order=2)
    interaction_values = explainer.explain(image, budget=2**9)
    fig, _ = explainer.plot(interaction_values, top_k=3)
    assert fig is not None
    photo = np.zeros((100, 120, 3), np.uint8)  # the original photo, larger than the input
    fig, _ = explainer.plot(interaction_values, photo)
    assert fig is not None
    fig, _ = explainer.plot_network(interaction_values, photo)
    assert fig is not None


def test_plots_with_own_regions(image) -> None:
    """Any partition of the pixels, e.g. superpixels, is drawn by both plots."""
    rep = representer(ensemble(ViTLogits(), num_members=2))
    regions = np.zeros((IMAGE_SIZE, IMAGE_SIZE), int)
    regions[:, 10:] = 1
    regions[15:, 10:] = 2  # an L-shaped split into 3 regions
    explainer = ProblyExplainer(rep, regions=regions, index="k-SII", max_order=2)
    interaction_values = explainer.explain(image)
    assert interaction_values.n_players == 3
    assert explainer.plot(interaction_values)[0] is not None
    overview, crops = player_images(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8), regions)
    assert overview.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert [crop.size for crop in crops] == [(10, 24), (14, 15), (14, 9)]
    assert explainer.plot_network(interaction_values)[0] is not None


def test_plot_needs_image_players() -> None:
    rep = representer(ensemble(ViTLogits(), num_members=2))
    explainer = ProblyExplainer(rep, masker=CallableMasker(2, lambda x, c: x))
    with pytest.raises(TypeError, match="ImageMasker"):
        explainer.plot(None)


class TokenRepresenter(Representer):
    """A representer of a text model that takes keyword inputs, as transformers models do."""

    def represent(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        assert input_ids.dtype == torch.long  # token ids stay integers
        hidden = self.predictor(input_ids) * attention_mask[..., None]
        logits = hidden.mean(dim=1)
        return torch.stack([logits, 2 * logits])  # two "models"


def test_dict_inputs_of_text_models() -> None:
    torch.manual_seed(0)
    rep = TokenRepresenter(torch.nn.Embedding(10, N_CLASSES))
    tokens = {"input_ids": np.array([1, 5, 7, 2]), "attention_mask": np.ones(4, np.int64)}

    def mask(x: dict, coalition: np.ndarray) -> dict:
        return {"input_ids": x["input_ids"], "attention_mask": coalition.astype(np.int64)}

    explainer = ProblyExplainer(
        rep, masker=CallableMasker(4, mask), uncertainty="epistemic", approximator="exact"
    )
    interaction_values = explainer.explain(tokens)
    assert interaction_values.n_players == 4
    assert np.all(np.isfinite(interaction_values.values))


def test_logits_are_detected() -> None:
    logits = np.random.default_rng(0).normal(size=(5, 4, 3))
    probs = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    expected = uncertainty(probs, "total", from_logits=False)
    np.testing.assert_allclose(uncertainty(logits, "total"), expected)
    np.testing.assert_allclose(uncertainty(probs, "total"), expected)


def _uncertainty_representer():
    """``probly.representer.uncertainty_representer`` (probly > 0.9.1), else skip."""
    return pytest.importorskip("probly.representer").__dict__.get("uncertainty_representer") or (
        pytest.skip("needs probly with uncertainty_representer")
    )


@pytest.mark.parametrize("method", ["dropout", "ensemble"])
def test_raw_transformers_vit_with_uncertainty_representer(image, method) -> None:
    """A transformers model works directly: its ModelOutput is unwrapped by probly."""
    uncertainty_representer = _uncertainty_representer()
    kwargs = {"p": 0.2} if method == "dropout" else {"num_members": 2}
    rep = uncertainty_representer(ViTLogits().vit, method=method, num_samples=4, **kwargs)
    explainer = ProblyExplainer(rep, grid=GRID, uncertainty="total", approximator="exact")
    first, second = explainer.explain(image), explainer.explain(image)
    np.testing.assert_allclose(first.values, second.values)  # deterministic
    full = explainer.imputer(np.ones((1, 9), bool))[0] + explainer.baseline_value
    assert first.values.sum() == pytest.approx(full, abs=1e-6)


def test_own_dropout_of_the_model_does_not_depend_on_the_batch() -> None:
    """Like VGG16, the model brings dropout layers (here 0.5) that sampling switches on."""
    uncertainty_representer = _uncertainty_representer()
    torch.manual_seed(0)
    cnn = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Flatten(),
        torch.nn.Dropout(0.5),
        torch.nn.Linear(4 * 8 * 8, N_CLASSES),
    ).eval()
    rep = uncertainty_representer(cnn, p=0.1, num_samples=4)
    explainer = ProblyExplainer(rep, grid=2, uncertainty="epistemic")
    explainer.explain(np.random.default_rng(1).normal(size=(3, 8, 8)), budget=4)
    coalitions = np.random.default_rng(2).random((8, 4)) > 0.5
    explainer.imputer.batch_size = 8
    together = explainer.imputer.value_function(coalitions)
    explainer.imputer.batch_size = 1
    np.testing.assert_allclose(explainer.imputer.value_function(coalitions), together, atol=1e-7)


def test_laplace_representer_with_distribution_samples() -> None:
    uncertainty_representer = _uncertainty_representer()
    laplace = pytest.importorskip("laplace")
    import probly.method.laplace  # noqa: F401

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))
    data = torch.utils.data.TensorDataset(torch.randn(32, 4), torch.randint(0, 3, (32,)))
    la = laplace.Laplace(model, "classification", subset_of_weights="last_layer")
    la.fit(torch.utils.data.DataLoader(data, batch_size=8))
    rep = uncertainty_representer(la, method=None, num_samples=6, pred_type="nn")
    x = np.random.default_rng(0).normal(size=4).astype(np.float32)
    explainer = ProblyExplainer(rep, data=np.zeros((1, 4)), index="SV", approximator="exact")
    values = explainer.explain(x).values
    np.testing.assert_allclose(values, explainer.explain(x).values)
    full = explainer.imputer(np.ones((1, 4), bool))[0] + explainer.baseline_value
    assert values.sum() == pytest.approx(full, abs=1e-6)


def _small_cnn(*, softmax: bool = False) -> torch.nn.Module:
    torch.manual_seed(0)
    layers = [
        torch.nn.Conv2d(3, 16, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Flatten(),
        torch.nn.Linear(16 * 8 * 8, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, N_CLASSES),
    ]
    return torch.nn.Sequential(*layers, *([torch.nn.Softmax(-1)] if softmax else [])).eval()


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("dirichlet_exp_activation", {}),  # evidential: a Dirichlet distribution per input
        ("bayesian_ensemble", {"num_members": 2, "predictor_type": "logit_classifier"}),  # a list
        ("interval_classifier", {"predictor_type": "logit_classifier"}),  # batch normalization
        ("conformal_total_variation", {}),  # a credal set, calibrated first
    ],
)
@pytest.mark.parametrize("kind", ["total", "aleatoric", "epistemic"])
def test_other_probly_methods(method, kwargs, kind) -> None:
    """Distributions and credal sets are quantified by probly, deterministically."""
    uncertainty_representer = _uncertainty_representer()
    import probly.transformation

    if method.startswith("conformal"):
        from probly.calibrator import calibrate

        model = getattr(probly.transformation, method)(_small_cnn(softmax=True))
        data = torch.randn(32, 3, 8, 8), torch.randint(0, N_CLASSES, (32,))
        rep = uncertainty_representer(calibrate(model, 0.1, data[1], data[0]), method=None)
    else:
        rep = uncertainty_representer(_small_cnn(), method=method, num_samples=3, **kwargs)
    x = np.random.default_rng(0).normal(size=(3, 8, 8)).astype(np.float32)
    explainer = ProblyExplainer(rep, grid=2, uncertainty=kind, approximator="exact")
    values = explainer.explain(x).values
    np.testing.assert_allclose(values, explainer.explain(x).values)
    full = explainer.imputer(np.ones((1, 4), bool))[0] + explainer.baseline_value
    assert values.sum() == pytest.approx(full, abs=1e-5)


def test_the_model_keeps_its_training_mode(image) -> None:
    """Predictions run in evaluation mode, but the model passed in is not changed."""
    model = ViTLogits().train()
    rep = representer(ensemble(model, num_members=2))
    members = list(rep.predictor)
    for member in members:
        member.train()
    explainer = ProblyExplainer(rep, grid=GRID, approximator="exact")
    explainer.explain(image)
    assert all(member.training for member in members)
