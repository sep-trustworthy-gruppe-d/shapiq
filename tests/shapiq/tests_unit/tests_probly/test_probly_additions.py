"""Tests for token masking, explaining the prediction itself and the spread over seeds."""

from __future__ import annotations

import matplotlib as mpl
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("probly")

from probly.method import dropout, ensemble  # noqa: E402
from probly.representer import representer  # noqa: E402

from shapiq.plot import heatmap_plot  # noqa: E402
from shapiq.probly import ImageMasker, ProblyExplainer, TokenMasker  # noqa: E402
from shapiq.probly.measures import class_probabilities  # noqa: E402

mpl.use("Agg")

IMAGE_SIZE, TOKEN, N_CLASSES = 24, 4, 3  # a 6 x 6 grid of tokens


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
        id2label={0: "tabby, tabby cat", 1: "dog", 2: "bird"},
        label2id={"tabby, tabby cat": 0, "dog": 1, "bird": 2},
    )
    vit = transformers.ViTForImageClassification(config).eval()
    with torch.no_grad():  # as after training: a black patch is no zero token
        vit.vit.embeddings.patch_embeddings.projection.bias.normal_(0.0, 1.0)
    return vit


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.fixture
def image() -> np.ndarray:
    return np.random.default_rng(0).normal(size=(3, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)


# --- TokenMasker ----------------------------------------------------------------------------------


def test_token_masker_groups_tokens(image) -> None:
    masker = TokenMasker(grid=3, token_size=TOKEN)
    players = masker.token_players(image)
    assert players.shape == (6, 6)
    assert masker.n_players(image) == 9
    assert players[0, 0] == players[1, 1] == 0
    assert players[5, 5] == 8
    pixels = masker.player_regions(image)  # the plots see every pixel in its token's player
    assert pixels.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert np.array_equal(pixels[::TOKEN, ::TOKEN], players)
    coalition = np.zeros(9, dtype=bool)
    coalition[0] = True
    masked = masker.mask(image, coalition)
    assert masked["pixel_values"] is not image or np.array_equal(masked["pixel_values"], image)
    hidden = masked["bool_masked_pos"]
    assert hidden.shape == (36,)
    assert not hidden[0]  # token (0, 0) belongs to the present player 0
    assert hidden.sum() == 36 - 4


def test_token_masker_regions_and_errors(image) -> None:
    regions = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=int)
    regions[:, IMAGE_SIZE // 2 :] = 1
    masker = TokenMasker(regions=regions, token_size=TOKEN)
    assert masker.n_players(image) == 2
    assert masker.token_players(image)[0].tolist() == [0, 0, 0, 1, 1, 1]
    with pytest.raises(ValueError, match="token_size"):
        TokenMasker(grid=2).n_players(image)
    with pytest.raises(ValueError, match="grid needs"):
        TokenMasker(grid=7, token_size=TOKEN).n_players(image)
    with pytest.raises(ValueError, match="smaller than one token"):
        TokenMasker(grid=1, token_size=64).n_players(image)
    tiny = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=int)
    tiny[0, 0] = 1  # no token center in player 1
    with pytest.raises(ValueError, match="center"):
        TokenMasker(regions=tiny, token_size=TOKEN).n_players(image)


def test_explainer_masks_tokens(image) -> None:
    """Absent regions become the (zero) mask token; the model keeps no mask token afterwards."""
    vit = tiny_vit()
    rep = representer(ensemble(vit, num_members=2, reset_params=False))
    explainer = ProblyExplainer(
        rep, grid=3, mask="tokens", uncertainty="total", approximator="exact"
    )
    masker = explainer.imputer.masker
    assert isinstance(masker, TokenMasker)
    assert masker.token_size == TOKEN  # from the config of the model
    tokens = explainer.explain(image)
    grand = explainer.imputer.value_function(np.ones((1, 9), dtype=bool))[0]
    assert tokens.values.sum() == pytest.approx(grand, abs=1e-5)  # efficiency
    for member in rep.predictor:
        assert member.vit.embeddings.mask_token is None
        assert not [name for name, _ in member.named_parameters() if "mask_token" in name]
    pixels = ProblyExplainer(rep, grid=3, uncertainty="total", approximator="exact")
    assert not np.allclose(pixels.explain(image).values, tokens.values)  # another game
    assert explainer.plot(tokens)[0] is not None  # the regions of the tokens on the image


def test_token_mask_with_mc_dropout_is_deterministic(image) -> None:
    rep = representer(dropout(tiny_vit(), p=0.2, shared_mask=True), num_samples=3)
    explainer = ProblyExplainer(rep, grid=2, mask="tokens", approximator="exact")
    first = explainer.explain(image).values
    assert np.allclose(explainer.explain(image).values, first)


def test_mask_option_errors() -> None:
    rep = representer(ensemble(tiny_vit(), num_members=2, reset_params=False))
    with pytest.raises(ValueError, match="grid, regions or superpixels"):
        ProblyExplainer(rep, patch_size=8, mask="tokens")
    with pytest.raises(ValueError, match="'pixels' or 'tokens'"):
        ProblyExplainer(rep, grid=2, mask="token")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="TokenMasker"):
        ProblyExplainer(rep, masker=ImageMasker(grid=2), mask="tokens")


# --- the probability of the predicted class -----------------------------------------------------


def test_probability_explains_the_prediction(image) -> None:
    rep = representer(ensemble(tiny_vit(), num_members=2, reset_params=False))
    explainer = ProblyExplainer(rep, grid=2, uncertainty="probability", approximator="exact")
    interaction_values = explainer.explain(image)
    index, probability = explainer.prediction
    assert explainer.imputer.target == index
    # the Shapley values add up to the probability of the predicted class
    assert interaction_values.values.sum() == pytest.approx(probability, abs=1e-5)
    other = (index + 1) % N_CLASSES
    chosen = ProblyExplainer(
        rep, grid=2, uncertainty="probability", target_class=other, approximator="exact"
    )
    with torch.no_grad():
        logits = rep(torch.as_tensor(image[None])).samples.numpy()
    expected = class_probabilities(logits, from_logits=True)[0, other]
    assert chosen.explain(image).values.sum() == pytest.approx(expected, abs=1e-5)
    _, (_, right) = explainer.plot(interaction_values)
    assert right.get_xlabel() == f"effect on p({explainer.class_name(index)})"


def test_decomposition_with_probability_predicts_once(image) -> None:
    rep = representer(ensemble(tiny_vit(), num_members=2, reset_params=False))
    explainer = ProblyExplainer(rep, grid=2, approximator="exact")
    plain = explainer.explain_decomposition(image)  # also checks the batch once
    imputer = explainer.imputer
    predict = imputer._predict_samples
    calls: list[int] = []
    imputer._predict_samples = lambda batch: calls.append(1) or predict(batch)
    explainer.explain_decomposition(image)
    assert not calls  # the same input again: nothing is predicted anew
    imputer._clear()
    explainer.explain_decomposition(image)
    without = len(calls)
    calls.clear()
    imputer._clear()
    ivs = explainer.explain_decomposition(image, probability=True)
    assert list(ivs) == ["total", "aleatoric", "epistemic", "probability"]
    assert len(calls) <= without + 1  # one prediction per coalition, and the whole input once
    for kind, values in plain.items():  # the same as without the probability
        assert np.allclose(ivs[kind].values, values.values)
    assert explainer.imputer.uncertainty == "epistemic"  # restored
    _, axes = explainer.plot_heatmap(ivs)
    legends = [ax.get_legend().get_title().get_text() for ax in axes]
    assert legends[0] == "effect on uncertainty"  # own scales: a probability is no entropy
    assert legends[-1].startswith("effect on p(")


def test_probability_needs_class_probabilities() -> None:
    rep = representer(ensemble(torch.nn.Linear(4, 1), num_members=2))
    explainer = ProblyExplainer(
        rep,
        data=np.zeros((2, 4), dtype=np.float32),
        task="regression",
        uncertainty="probability",
    )
    with pytest.raises(ValueError, match="class probabilities"):
        explainer.explain(np.ones(4, dtype=np.float32))


# --- the spread over seeds ----------------------------------------------------------------------


def test_explain_over_seeds(image) -> None:
    rep = representer(dropout(tiny_vit(), p=0.3, shared_mask=True), num_samples=3)
    explainer = ProblyExplainer(rep, grid=2, uncertainty="total", approximator="exact")
    single = {seed: explainer.explain(image) for seed in (0, 1, 2)[:1]}
    mean, spread = explainer.explain_over_seeds(image, seeds=[0, 1, 2])
    per_seed = []
    for seed in (0, 1, 2):
        explainer.imputer.use_seed(seed)
        per_seed.append(explainer.explain(image).values)
    explainer.imputer.use_seed(0)
    assert np.allclose(mean.values, np.mean(per_seed, axis=0))
    assert np.allclose(spread.values, np.std(per_seed, axis=0, ddof=1))
    assert spread.values.max() > 0  # other masks, other values
    assert explainer.imputer.seed == 0  # restored
    assert np.allclose(explainer.explain(image).values, single[0].values)
    ensemble_rep = representer(ensemble(tiny_vit(), num_members=2, reset_params=False))
    fixed = ProblyExplainer(ensemble_rep, grid=2, approximator="exact")
    _, spread = fixed.explain_over_seeds(image, seeds=2)
    assert np.allclose(spread.values, 0)  # an ensemble draws nothing at random
    with pytest.raises(ValueError, match="two seeds"):
        fixed.explain_over_seeds(image, seeds=1)


def test_labels_of_mean_and_spread_follow_the_explained_value(image) -> None:
    rep = representer(dropout(tiny_vit(), p=0.3, shared_mask=True), num_samples=3)
    explainer = ProblyExplainer(rep, grid=2, uncertainty="probability", approximator="exact")
    mean, spread = explainer.explain_over_seeds(image, seeds=2)
    _, axes = explainer.plot_heatmap({"mean": mean, "spread": spread}, share_scale=False)
    titles = [ax.get_legend().get_title().get_text() for ax in axes]
    assert titles == [f"effect on p({explainer.class_name(explainer.imputer.target)})"] * 2


def test_batch_check_runs_once_a_seed_is_set(image) -> None:
    rep = representer(dropout(tiny_vit(), p=0.3, shared_mask=True), num_samples=3)
    explainer = ProblyExplainer(rep, grid=2, seed=None, approximator="exact")
    explainer.explain(image)
    assert explainer.imputer._per_input is None  # not checkable without a seed
    explainer.explain_over_seeds(image, seeds=2)
    assert explainer.imputer._per_input is False  # checked with the seeds


# --- plots --------------------------------------------------------------------------------------


def test_class_names_and_badge(image) -> None:
    rep = representer(ensemble(tiny_vit(), num_members=2, reset_params=False))
    explainer = ProblyExplainer(rep, grid=2)
    assert explainer.class_name(0) == "tabby"  # the first of a list of synonyms
    fig, _ = heatmap_plot(
        explainer.explain(image, budget=8), prediction=("a" * 60, 0.5), value_label="x"
    )
    badge = next(t.get_text() for t in fig.texts if t.get_gid() == "prediction")
    assert len(badge) < 70
    assert "…" in badge


# --- superpixels ----------------------------------------------------------------------------------


def test_superpixels_follow_the_image() -> None:
    pytest.importorskip("skimage")
    picture = np.zeros((3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    picture[:, :, IMAGE_SIZE // 2 :] = 1.0  # two halves of different color
    masker = ImageMasker(superpixels=2)
    regions = masker.player_regions(picture)
    assert masker.n_players(picture) == 2
    left, right = regions[:, : IMAGE_SIZE // 2], regions[:, IMAGE_SIZE // 2 :]
    assert len(np.unique(left)) == len(np.unique(right)) == 1  # the edge of the halves
    assert masker.player_regions(picture) is regions  # segmented once per image
    with pytest.raises(ValueError, match="exactly one"):
        ImageMasker(grid=2, superpixels=4)
    with pytest.raises(ValueError, match="at least 1"):
        ImageMasker(superpixels=0)


def test_explainer_with_superpixels(image) -> None:
    pytest.importorskip("skimage")
    rep = representer(dropout(tiny_vit(), p=0.2, shared_mask=True), num_samples=3)
    for mask in ("pixels", "tokens"):
        explainer = ProblyExplainer(
            rep, superpixels=4, mask=mask, index="k-SII", max_order=2, approximator="exact"
        )
        iv = explainer.explain(image)
        assert iv.n_players == 4
        fig, _ = explainer.plot(iv)
        assert fig is not None


def test_predictions_of_the_same_input_are_kept(image) -> None:
    rep = representer(dropout(tiny_vit(), p=0.3, shared_mask=True), num_samples=8)
    explainer = ProblyExplainer(rep, grid=2, approximator="exact")
    first = explainer.explain(image)
    known = explainer.imputer._known
    explainer.explain_decomposition(image)  # reuses the predictions of explain
    assert explainer.imputer._known is known
    explainer.explain(image + 1.0)  # another input: predicted anew
    assert explainer.imputer._known is not known
    assert np.allclose(explainer.explain(image).values, first.values)
    fresh = ProblyExplainer(rep, grid=2, approximator="exact", seed=None)
    fresh.explain(image)
    known = fresh.imputer._known
    fresh.explain(image)  # without a seed every call draws new random models
    assert fresh.imputer._known is not known


def test_warnings_for_few_samples_and_ignored_token_masks(image) -> None:
    few = representer(dropout(tiny_vit(), p=0.3, shared_mask=True), num_samples=4)
    with pytest.warns(UserWarning, match="only 4 samples"):
        ProblyExplainer(few, grid=2)

    class IgnoresMask(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vit = tiny_vit()
            self.config = self.vit.config

        def forward(self, pixel_values, bool_masked_pos=None):
            return self.vit(pixel_values=pixel_values).logits

    rep = representer(ensemble(IgnoresMask(), num_members=2, reset_params=False))
    explainer = ProblyExplainer(rep, grid=2, mask="tokens", uncertainty="total")
    with pytest.warns(UserWarning, match="ignore 'bool_masked_pos'"):
        explainer.explain(image)


def test_blur_baseline(image) -> None:
    masker = ImageMasker(grid=2, baseline="blur")
    full = masker.mask(image, np.ones(4, dtype=bool))
    assert np.array_equal(full, image)
    none = masker.mask(image, np.zeros(4, dtype=bool))
    assert none.shape == image.shape
    assert none.std() < image.std() / 2  # the details are gone
    assert np.allclose(none.mean(axis=(1, 2)), image.mean(axis=(1, 2)), atol=0.1)  # colors kept
    left = np.array([True, False, True, False])  # the left half is present
    half = masker.mask(image, left)
    assert np.array_equal(half[:, :, : IMAGE_SIZE // 2], image[:, :, : IMAGE_SIZE // 2])
    assert np.allclose(half[:, :, IMAGE_SIZE // 2 :], none[:, :, IMAGE_SIZE // 2 :])
    hwc = ImageMasker(grid=2, baseline="blur").mask(np.moveaxis(image, 0, -1), np.zeros(4, bool))
    assert np.allclose(np.moveaxis(hwc, -1, 0), none)  # no blur across the channels
    with pytest.raises(ValueError, match="'blur'"):
        ImageMasker(grid=2, baseline="gray")  # type: ignore[arg-type]
