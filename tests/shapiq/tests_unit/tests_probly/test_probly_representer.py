"""Tests for explaining probly representers with a tiny vision transformer (no download)."""

from __future__ import annotations

import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("probly")

import probly.method  # noqa: E402
import probly.transformation  # noqa: E402
from probly.method import dropout, ensemble  # noqa: E402
from probly.representer import Representer, representer  # noqa: E402

from shapiq.probly import (  # noqa: E402
    ImageMasker,
    Masker,
    ProblyExplainer,
    TokenMasker,
    uncertainty,
)
from shapiq.probly.measures import class_probabilities  # noqa: E402
from shapiq.probly.plot import player_crops  # noqa: E402

mpl.use("Agg")

IMAGE_SIZE, GRID, N_CLASSES = 24, 3, 3  # 3 x 3 regions are the players
TOKEN = 4  # 6 x 6 tokens


def tiny_vit() -> transformers.ViTForImageClassification:
    """A tiny randomly initialized Hugging Face ViT classifier (without a mask token)."""
    torch.manual_seed(0)
    config = transformers.ViTConfig(
        image_size=IMAGE_SIZE,
        patch_size=TOKEN,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=N_CLASSES,
    )
    vit = transformers.ViTForImageClassification(config).eval()
    with torch.no_grad():  # as after training: a black patch is no zero token
        vit.vit.embeddings.patch_embeddings.projection.bias.normal_(0.0, 1.0)
    return vit


class ViTLogits(torch.nn.Module):
    """The tiny ViT, returning its logits."""

    def __init__(self) -> None:
        super().__init__()
        self.vit = tiny_vit()

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vit(pixel_values=pixel_values).logits


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def image() -> np.ndarray:
    """Random pixel values ``(C, H, W)`` as a ViT expects them."""
    return np.random.default_rng(0).normal(size=(3, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)


def test_only_representers_are_accepted() -> None:
    with pytest.raises(TypeError, match="probly representer"):
        ProblyExplainer(
            ViTLogits(), masker=ImageMasker(grid=GRID)
        )  # a plain model: build its representer first
    with pytest.raises(TypeError, match="probly representer"):
        ProblyExplainer(
            ensemble(ViTLogits(), num_members=2), masker=ImageMasker(grid=GRID)
        )  # the method alone


def test_ensemble_explanation_adds_up_to_the_uncertainty_of_the_image(image) -> None:
    rep = representer(ensemble(ViTLogits(), num_members=3))  # deterministic
    explainer = ProblyExplainer(
        rep, masker=ImageMasker(grid=GRID), uncertainty="total", index="SV", approximator="exact"
    )
    interaction_values = explainer.explain(image)
    assert interaction_values.n_players == GRID**2
    # the logits are detected and turned into probabilities
    with torch.no_grad():
        logits = rep(torch.as_tensor(image[None])).samples.numpy()
    full = uncertainty(logits, "total")[0]
    assert interaction_values.values.sum() == pytest.approx(full, abs=1e-5)


class TokenRepresenter(Representer):
    """A representer of a text model that takes keyword inputs, as transformers models do."""

    def represent(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        assert input_ids.dtype == torch.long  # token ids stay integers
        hidden = self.predictor(input_ids) * attention_mask[..., None]
        logits = hidden.mean(dim=1)
        return torch.stack([logits, 2 * logits])  # two "models"


class TextMasker(Masker):
    """A masker for other data: every token of a text is a player."""

    def n_players(self, x: dict) -> int:
        return len(x["input_ids"])

    def mask(self, x: dict, coalition: np.ndarray) -> dict:
        return {"input_ids": x["input_ids"], "attention_mask": coalition.astype(np.int64)}


def test_dict_inputs_of_text_models() -> None:
    torch.manual_seed(0)
    rep = TokenRepresenter(torch.nn.Embedding(10, N_CLASSES))
    tokens = {"input_ids": np.array([1, 5, 7, 2]), "attention_mask": np.ones(4, np.int64)}

    explainer = ProblyExplainer(rep, masker=TextMasker(), approximator="exact")
    interaction_values = explainer.explain(tokens)
    assert interaction_values.n_players == 4
    assert np.all(np.isfinite(interaction_values.values))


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
    explainer = ProblyExplainer(
        rep, masker=ImageMasker(grid=2), uncertainty=kind, approximator="exact"
    )
    values = explainer.explain(x).values
    np.testing.assert_allclose(values, explainer.explain(x).values)
    full = explainer.imputer(np.ones((1, 4), bool))[0] + explainer.baseline_value
    assert values.sum() == pytest.approx(full, abs=1e-5)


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
    explainer = ProblyExplainer(rep, masker=ImageMasker(grid=GRID), approximator="exact")
    explainer.explain(image)
    assert all(member.training for member in members)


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
        lambda m: representer(dropout(m, p=0.1), num_samples=4),  # one mask per input
    ],
)
def test_predictions_do_not_depend_on_the_batch(make) -> None:
    """Own dropout layers share their mask; per-input random draws are predicted one by one."""
    model = _cnn_with_own_dropout()
    rep = make(model)
    explainer = ProblyExplainer(rep, masker=ImageMasker(grid=2), uncertainty="total")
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
    explainer = ProblyExplainer(rep, masker=ImageMasker(grid=2), approximator="exact")
    with pytest.warns(UserWarning, match="predicted alone"):
        explainer.explain(np.random.default_rng(0).normal(size=(3, 8, 8)))
    rep = representer(dropout(_small_cnn(), p=0.2, shared_mask=True), num_samples=4)
    explainer = ProblyExplainer(rep, masker=ImageMasker(grid=2), approximator="exact")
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
    explainer = ProblyExplainer(
        rep, masker=ImageMasker(grid=2), approximator="exact", uncertainty=available[0]
    )
    assert list(explainer.explain_decomposition(x)) == available
    assert np.isfinite(explainer.explain(x).values).all()
    # DUQ gives kernel values per class, no probabilities: no prediction in the plots
    assert (explainer.prediction is None) == (method == "duq")
    missing = next(kind for kind in ("total", "aleatoric", "epistemic") if kind not in available)
    with pytest.raises(ValueError, match="gives only"):
        ProblyExplainer(
            rep, masker=ImageMasker(grid=2), approximator="exact", uncertainty=missing
        ).explain(x)


# --- tokens of vision transformers --------------------------------------------------------------


def test_token_masker_groups_tokens(image) -> None:
    masker = TokenMasker(TOKEN, grid=3)
    players = masker.token_players(image)
    assert players.shape == (6, 6)
    assert masker.n_players(image) == 9
    assert players[0, 0] == players[1, 1] == 0
    assert players[5, 5] == 8
    pixels = masker.player_regions(image)  # the plots see every pixel in its token's player
    assert pixels.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert np.array_equal(pixels[::TOKEN, ::TOKEN], players)
    masked = masker.mask(image, np.arange(9) == 0)
    assert np.array_equal(masked["pixel_values"], image)
    hidden = masked["bool_masked_pos"]
    assert hidden.shape == (36,)
    assert not hidden[0]  # token (0, 0) belongs to the present player 0
    assert hidden.sum() == 36 - 4


def test_token_masker_regions_and_errors(image) -> None:
    regions = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=int)
    regions[:, IMAGE_SIZE // 2 :] = 1
    masker = TokenMasker(TOKEN, regions=regions)
    assert masker.n_players(image) == 2
    assert masker.token_players(image)[0].tolist() == [0, 0, 0, 1, 1, 1]
    with pytest.raises(ValueError, match="does not split"):
        TokenMasker(7, grid=2).n_players(image)
    with pytest.raises(ValueError, match="center"):
        TokenMasker(TOKEN, grid=7).n_players(image)
    tiny = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=int)
    tiny[0, 0] = 1  # no token center in player 1
    with pytest.raises(ValueError, match="center"):
        TokenMasker(TOKEN, regions=tiny).n_players(image)


@pytest.mark.parametrize(
    "make",
    [
        lambda: representer(ensemble(tiny_vit(), num_members=2, reset_params=False)),
        lambda: representer(dropout(tiny_vit(), p=0.2, shared_mask=True), num_samples=3),
    ],
)
def test_explainer_masks_tokens(image, make) -> None:
    """Absent regions become the (zero) mask token; the model keeps no mask token afterwards."""
    rep = make()
    kwargs = {"uncertainty": "total", "approximator": "exact"}
    explainer = ProblyExplainer(rep, masker=TokenMasker(TOKEN, grid=3), **kwargs)
    tokens = explainer.explain(image)
    assert tokens.values.sum() == pytest.approx(explainer.imputer.full_values["total"], abs=1e-5)
    assert np.allclose(explainer.explain(image).values, tokens.values)  # deterministic
    models = rep.predictor if isinstance(rep.predictor, list | tuple) else [rep.predictor]
    embeddings = [m for model in models for m in model.modules() if hasattr(m, "mask_token")]
    assert embeddings
    assert all(m.mask_token is None for m in embeddings)
    pixels = ProblyExplainer(rep, masker=ImageMasker(grid=3), **kwargs)
    assert not np.allclose(pixels.explain(image).values, tokens.values)  # another game
    assert explainer.plot(tokens)[0] is not None  # the regions of the tokens on the image


# --- the prediction and the spread over seeds ---------------------------------------------------


def test_probability_explains_the_prediction(image) -> None:
    rep = representer(ensemble(ViTLogits(), num_members=2))
    explainer = ProblyExplainer(
        rep, masker=ImageMasker(grid=2), uncertainty="probability", approximator="exact"
    )
    interaction_values = explainer.explain(image)
    with torch.no_grad():
        probs = class_probabilities(rep(torch.as_tensor(image[None])).samples)[0]
    name, probability = explainer.prediction
    assert name == f"class {probs.argmax()}"
    assert probability == pytest.approx(probs.max(), abs=1e-6)
    # the Shapley values add up to the probability of the predicted class
    assert interaction_values.values.sum() == pytest.approx(probability, abs=1e-5)
    _, (_, right) = explainer.plot(interaction_values)
    assert right.get_xlabel() == f"effect on p({name})"
    # the decomposition gives the same, and labels every panel by what it explains
    ivs = explainer.explain_decomposition(image, probability=True)
    assert list(ivs) == ["total", "aleatoric", "epistemic", "probability"]
    assert np.allclose(ivs["probability"].values, interaction_values.values)
    assert explainer.imputer.uncertainty == "probability"  # restored
    _, axes = explainer.plot_heatmap(ivs)
    legends = [ax.get_legend().get_title().get_text() for ax in axes]  # own scales
    assert legends == ["effect on uncertainty"] * 3 + [f"effect on p({name})"]
    _, axes = explainer.plot_heatmap({"mean": interaction_values, "other": interaction_values})
    assert axes[-1].get_legend().get_title().get_text() == f"effect on p({name})"


def test_probability_needs_class_probabilities() -> None:
    rep = representer(ensemble(torch.nn.Linear(4, 1), num_members=2))
    data = np.random.default_rng(0).normal(size=(9, 4)).astype(np.float32)
    explainer = ProblyExplainer(rep, data, task="regression", uncertainty="probability")
    with pytest.raises(ValueError, match="gives only"):
        explainer.explain(data[0])
    explainer = ProblyExplainer(rep, data, task="regression", approximator="exact")
    values = explainer.explain(data[0]).values
    assert values.sum() == pytest.approx(explainer.imputer.full_values["epistemic"])
    assert explainer.prediction is None
    with pytest.raises(ValueError, match="single output"):
        ProblyExplainer(rep, data).explain(data[0])  # as a classifier


def test_explain_over_seeds(image) -> None:
    rep = representer(dropout(ViTLogits(), p=0.3, shared_mask=True), num_samples=3)
    kwargs = {"masker": ImageMasker(grid=2), "uncertainty": "total", "approximator": "exact"}
    runs = [ProblyExplainer(rep, seed=seed, **kwargs).explain(image).values for seed in range(3)]
    explainer = ProblyExplainer(rep, seed=7, **kwargs)
    mean, spread = explainer.explain_over_seeds(image, n_seeds=3)
    assert np.allclose(mean.values, np.mean(runs, axis=0))
    assert np.allclose(spread.values, np.std(runs, axis=0, ddof=1))
    assert spread.values.max() > 0  # other masks, other values
    assert explainer.imputer.seed == 7  # restored
    fixed = ProblyExplainer(representer(ensemble(ViTLogits(), num_members=2)), **kwargs)
    assert np.allclose(fixed.explain_over_seeds(image, n_seeds=2)[1].values, 0)  # nothing random
    with pytest.raises(ValueError, match="two seeds"):
        fixed.explain_over_seeds(image, n_seeds=1)


# --- plots --------------------------------------------------------------------------------------


def test_plots_of_images(image) -> None:
    """The plots draw the regions on the input or a photo of any size, with the prediction."""
    rep = representer(ensemble(ViTLogits(), num_members=2))
    explainer = ProblyExplainer(
        rep,
        masker=ImageMasker(grid=GRID),
        index="k-SII",
        max_order=2,
        class_names=["cat", "dog", "bird"],
    )
    interaction_values = explainer.explain(image)
    name, probability = explainer.prediction
    badge = f"predicted class: {name}  ({probability:.1%})"
    photo = np.zeros((100, 120, 3), np.uint8)
    for plot in (explainer.plot, explainer.plot_heatmap):
        for picture in (None, photo, photo[..., 0]):
            fig, _ = plot(interaction_values, picture)
            assert [t.get_text() for t in fig.texts if t.get_gid() == "prediction"] == [badge]
        fig, _ = plot(interaction_values, prediction=None)
        assert not [t for t in fig.texts if t.get_gid() == "prediction"]
    _, ax = explainer.plot_heatmap(interaction_values)
    assert ax.artists  # the regions of the image label the rows and columns


def test_crops_of_own_regions() -> None:
    regions = np.zeros((24, 24), int)
    regions[:, 10:] = 1
    regions[15:, 10:] = 2  # an L-shaped split into 3 regions
    crops = player_crops(np.zeros((24, 24, 3), np.uint8), regions)
    assert [crop.shape for crop in crops] == [(24, 10, 3), (15, 14, 3), (9, 14, 3)]


def test_plots_without_any_effect() -> None:
    """Identical members: every value is zero, the plots still work."""
    model = _small_cnn()
    rep = representer(ensemble(model, num_members=2, reset_params=False))
    explainer = ProblyExplainer(rep, masker=ImageMasker(grid=2), index="k-SII", max_order=2)
    interaction_values = explainer.explain(np.random.default_rng(0).normal(size=(3, 8, 8)))
    assert np.allclose(interaction_values.values, 0)
    assert explainer.plot(interaction_values)[0] is not None
    assert explainer.plot_heatmap(interaction_values)[0] is not None
    assert interaction_values.plot_network(show=False) is not None
