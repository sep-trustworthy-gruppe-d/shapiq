"""Tests for explaining probly representers with a tiny vision transformer (no download)."""

from __future__ import annotations

import warnings

import matplotlib as mpl
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("probly")

import probly.method  # noqa: E402
import probly.transformation  # noqa: E402
from probly.method import dropout, ensemble  # noqa: E402
from probly.representer import Representer, representer  # noqa: E402

from shapiq.probly import CallableMasker, ProblyExplainer, logits_model, uncertainty  # noqa: E402
from shapiq.probly.plot import player_images  # noqa: E402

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


def test_only_representers_are_accepted() -> None:
    with pytest.raises(TypeError, match="probly representer"):
        ProblyExplainer(ViTLogits(), grid=GRID)  # a plain model: build its representer first
    with pytest.raises(TypeError, match="probly representer"):
        ProblyExplainer(ensemble(ViTLogits(), num_members=2), grid=GRID)  # the method alone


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
        explainer.plot(None, np.zeros((4, 4)))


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


def _calibrated(method):
    """A conformal model, calibrated before its representer is built."""
    from probly.calibrator import calibrate

    model = method(_small_cnn(softmax=True))
    data = torch.randn(32, 3, 8, 8), torch.randint(0, N_CLASSES, (32,))
    return calibrate(model, 0.1, data[1], data[0])


def _swag():
    """A SWAG model with weight snapshots, as collected along the training."""
    from probly.method.swag import collect_swag, swag

    model = swag(_small_cnn())
    for _ in range(3):
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.05 * torch.randn_like(parameter))
        collect_swag(model)
    return model


# The pipeline of probly: choose a method, then ``representer(model, ...)``. Every kind of
# representer it returns is explained: a Sampler, an IterableSampler, a DummyRepresenter, ...
METHODS = {
    "dropout": (
        lambda: probly.method.dropout(_small_cnn(), p=0.2, shared_mask=True),
        {"num_samples": 3},
    ),
    "dropconnect": (lambda: probly.method.dropconnect(_small_cnn(), p=0.2), {"num_samples": 3}),
    "bayesian": (lambda: probly.method.bayesian(_small_cnn()), {"num_samples": 3}),
    "ensemble": (lambda: probly.method.ensemble(_small_cnn(), num_members=2), {}),
    "bayesian_ensemble": (
        lambda: probly.transformation.bayesian_ensemble(
            _small_cnn(), num_members=2, predictor_type="logit_classifier"
        ),
        {},
    ),
    "evidential": (lambda: probly.transformation.dirichlet_exp_activation(_small_cnn()), {}),
    "interval_classifier": (
        lambda: probly.transformation.interval_classifier(
            _small_cnn(), predictor_type="logit_classifier"
        ),
        {},
    ),
    "conformal": (lambda: _calibrated(probly.method.conformal_total_variation), {}),
    "masksembles": (lambda: probly.method.masksembles(_small_cnn(), num_masks=4), {}),
    "batchensemble": (lambda: probly.method.batchensemble(_small_cnn(), num_members=3), {}),
    "subensemble": (lambda: probly.method.subensemble(_small_cnn(), num_heads=3), {}),
    "swag": (_swag, {"num_samples": 3}),
}


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("kind", ["total", "aleatoric", "epistemic"])
def test_every_probly_method(method, kind) -> None:
    """Samples, distributions and credal sets are explained, deterministically (seeded)."""
    make_model, representer_kwargs = METHODS[method]
    rep = representer(make_model(), **representer_kwargs)
    x = np.random.default_rng(0).normal(size=(3, 8, 8)).astype(np.float32)
    explainer = ProblyExplainer(rep, grid=2, uncertainty=kind, approximator="exact")
    values = explainer.explain(x).values
    np.testing.assert_allclose(values, explainer.explain(x).values)
    full = explainer.imputer(np.ones((1, 4), bool))[0] + explainer.baseline_value
    assert values.sum() == pytest.approx(full, abs=1e-5)


def test_seed_none_draws_new_random_models(image) -> None:
    rep = representer(probly.method.dropout(ViTLogits(), p=0.5, shared_mask=True), num_samples=4)
    seeded = ProblyExplainer(rep, grid=GRID, uncertainty="total", approximator="exact")
    np.testing.assert_allclose(seeded.explain(image).values, seeded.explain(image).values)
    unseeded = ProblyExplainer(rep, grid=GRID, uncertainty="total", approximator="exact", seed=None)
    assert not np.allclose(unseeded.explain(image).values, unseeded.explain(image).values)


def test_laplace_representer_with_distribution_samples() -> None:
    laplace = pytest.importorskip("laplace")
    import probly.method.laplace  # noqa: F401

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))
    data = torch.utils.data.TensorDataset(torch.randn(32, 4), torch.randint(0, 3, (32,)))
    la = laplace.Laplace(model, "classification", subset_of_weights="last_layer")
    la.fit(torch.utils.data.DataLoader(data, batch_size=8))
    rep = representer(la, num_samples=6, pred_type="nn")
    x = np.random.default_rng(0).normal(size=4).astype(np.float32)
    explainer = ProblyExplainer(rep, data=np.zeros((1, 4)), index="SV", approximator="exact")
    values = explainer.explain(x).values
    np.testing.assert_allclose(values, explainer.explain(x).values)
    full = explainer.imputer(np.ones((1, 4), bool))[0] + explainer.baseline_value
    assert values.sum() == pytest.approx(full, abs=1e-6)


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


def test_plots_show_the_prediction(image) -> None:
    """The predicted class and its mean probability are shown at the top right of all plots."""
    model = ViTLogits()
    model.vit.config.id2label = {0: "cat", 1: "dog", 2: "bird"}
    rep = representer(ensemble(model, num_members=2))
    explainer = ProblyExplainer(rep, grid=GRID, index="k-SII", max_order=2, approximator="exact")
    interaction_values = explainer.explain(image)
    with torch.no_grad():
        logits = rep(torch.as_tensor(image[None])).samples.numpy()  # (members, 1, classes)
    probs = (np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)).mean(axis=0)[0]
    index, probability = explainer.prediction
    assert index == probs.argmax()
    assert probability == pytest.approx(probs.max(), abs=1e-6)
    text = f"prediction: {['cat', 'dog', 'bird'][index]} (p = {probability:.1%})"
    assert explainer.prediction_text() == text

    badge = f"predicted class: {['cat', 'dog', 'bird'][index]}  ({probability:.1%})"

    def shown(fig) -> list[str]:
        return [t.get_text() for t in fig.texts if t.get_gid() == "prediction"]

    fig, _ = explainer.plot(interaction_values, title="mine")
    assert fig._suptitle.get_text().startswith("mine   |   ")
    assert shown(fig) == [badge]
    fig, _ = explainer.plot_network(interaction_values, title="mine")
    assert fig._suptitle.get_text() == "mine"
    assert shown(fig) == [badge]
    fig, axes = explainer.plot_heatmap(explainer.explain_decomposition(image))
    assert shown(fig) == [badge]
    assert axes[0].artists  # the regions of the image label the rows and columns
    for plot in (explainer.plot, explainer.plot_network, explainer.plot_heatmap):
        fig, _ = plot(interaction_values, show_prediction=False)
        assert shown(fig) == []


def test_class_names_and_other_representations() -> None:
    """Dirichlet distributions and credal sets give their probabilities; names can be passed."""
    x = np.random.default_rng(0).normal(size=(3, 8, 8)).astype(np.float32)
    for method in ("evidential", "conformal", "dropout"):
        make_model, representer_kwargs = METHODS[method]
        rep = representer(make_model(), **representer_kwargs)
        explainer = ProblyExplainer(rep, grid=2, approximator="exact", class_names=["a", "b", "c"])
        explainer.explain(x)
        index, probability = explainer.prediction
        assert 0 <= index < N_CLASSES
        assert 0 < probability <= 1
        assert explainer.prediction_text().startswith(f"prediction: {'abc'[index]} (p = ")


def _cnn_with_own_dropout() -> torch.nn.Module:
    """Like VGG16, the model brings dropout layers (here 0.5) that sampling switches on."""
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Flatten(),
        torch.nn.Dropout(0.5),
        torch.nn.Linear(4 * 8 * 8, N_CLASSES),
    ).eval()


@pytest.mark.parametrize(
    "make",
    [
        lambda m: representer(dropout(m, p=0.1, shared_mask=True), num_samples=4),
        lambda m: representer(probly.method.dropconnect(m, p=0.1), num_samples=4),
        lambda m: representer(probly.method.sngp(m), num_samples=4),  # random draws per input
    ],
)
def test_predictions_do_not_depend_on_the_batch(make) -> None:
    """Own dropout layers share their mask; per-input random draws are predicted one by one."""
    model = _cnn_with_own_dropout()
    rep = make(model)
    explainer = ProblyExplainer(rep, grid=2, uncertainty="total")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer.explain(np.random.default_rng(1).normal(size=(3, 8, 8)), budget=4)
    coalitions = np.random.default_rng(2).random((8, 4)) > 0.5
    imputer = explainer.imputer
    imputer.batch_size = 8
    together = imputer.value_function(coalitions)
    imputer.fit(imputer.x)
    imputer.batch_size = 1
    np.testing.assert_allclose(imputer.value_function(coalitions), together, atol=1e-6)
    assert all(
        type(layer) is torch.nn.Dropout
        for layer in model.modules()
        if "Dropout" in type(layer).__name__
    )


def test_random_draws_per_input_are_detected() -> None:
    rep = representer(probly.method.sngp(_small_cnn()), num_samples=4)
    explainer = ProblyExplainer(rep, grid=2, approximator="exact")
    with pytest.warns(UserWarning, match="predicted alone"):
        explainer.explain(np.random.default_rng(0).normal(size=(3, 8, 8)))
    rep = representer(dropout(_small_cnn(), p=0.2, shared_mask=True), num_samples=4)
    explainer = ProblyExplainer(rep, grid=2, approximator="exact")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning: shared masks do not depend on the batch
        explainer.explain(np.random.default_rng(0).normal(size=(3, 8, 8)))


@pytest.mark.parametrize(
    ("method", "available"),
    [
        ("duq", ["total"]),
        ("ddu", ["aleatoric", "epistemic"]),
        ("evidential_classification", ["epistemic"]),
    ],
)
def test_methods_with_some_uncertainties(method, available) -> None:
    """Only the uncertainties that probly gives for the method are explained."""
    rep = representer(getattr(probly.method, method)(_small_cnn()))
    x = np.random.default_rng(0).normal(size=(3, 8, 8)).astype(np.float32)
    explainer = ProblyExplainer(rep, grid=2, approximator="exact", uncertainty=available[0])
    assert list(explainer.explain_decomposition(x)) == available
    assert np.isfinite(explainer.explain(x).values).all()
    # DUQ gives kernel values per class, no probabilities: no prediction in the plots
    assert (explainer.prediction is None) == (method == "duq")
    missing = next(kind for kind in ("total", "aleatoric", "epistemic") if kind not in available)
    with pytest.raises(ValueError, match=f"only '{available[0]}'"):
        ProblyExplainer(rep, grid=2, approximator="exact", uncertainty=missing).explain(x)


@pytest.mark.parametrize("method", ["dirichlet_exp_activation", "conformal"])
def test_transformers_model_with_methods_that_add_a_layer(image, method) -> None:
    """logits_model gives the logits of a transformers model to methods that add a layer."""
    vit = logits_model(ViTLogits().vit)
    if method == "conformal":
        from probly.calibrator import calibrate

        model = probly.method.conformal_total_variation(
            torch.nn.Sequential(vit, torch.nn.Softmax(-1))
        )
        data = torch.randn(8, 3, IMAGE_SIZE, IMAGE_SIZE), torch.randint(0, N_CLASSES, (8,))
        model = calibrate(model, 0.1, data[1], data[0])
    else:
        model = probly.transformation.dirichlet_exp_activation(vit)
    explainer = ProblyExplainer(representer(model), grid=GRID, approximator="exact")
    assert np.isfinite(explainer.explain(image).values).all()
    assert explainer.prediction_text().startswith("prediction: LABEL_")


def test_errors_of_the_representer_are_explained(image) -> None:
    rep = representer(probly.transformation.dirichlet_exp_activation(ViTLogits().vit))
    explainer = ProblyExplainer(rep, grid=GRID)
    with pytest.raises(RuntimeError, match="logits_model"):
        explainer.explain(image)


def test_network_plot_without_any_effect() -> None:
    """Identical members: every value is zero, the plots still work."""
    model = _small_cnn()
    rep = representer(ensemble(model, num_members=2, reset_params=False))
    for member in rep.predictor:
        member.load_state_dict(model.state_dict())
    explainer = ProblyExplainer(rep, grid=2, uncertainty="epistemic", index="k-SII", max_order=2)
    interaction_values = explainer.explain(np.random.default_rng(0).normal(size=(3, 8, 8)))
    assert explainer.plot_network(interaction_values)[0] is not None
    assert explainer.plot(interaction_values)[0] is not None
