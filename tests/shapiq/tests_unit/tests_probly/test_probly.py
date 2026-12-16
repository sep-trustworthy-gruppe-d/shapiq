"""Tests for the uncertainty explanations of shapiq.probly (a NumPy representer, without torch)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("probly")

from probly.representer import Representer

from shapiq.probly import FeatureMasker, ImageMasker, ProblyExplainer, uncertainty

N_FEATURES = 4
WEIGHTS = np.random.default_rng(0).normal(size=(8, N_FEATURES, 3))  # 8 fixed "ensemble members"


def predict_samples(batch: np.ndarray) -> np.ndarray:
    """Class probabilities ``(n_samples, n_inputs, n_classes)`` of a fixed linear ensemble."""
    x = np.asarray(batch).reshape(len(batch), -1)[:, :N_FEATURES]
    logits = np.einsum("ni,sic->snc", x, WEIGHTS)
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class LinearEnsemble(Representer):
    """A probly representer of the fixed linear ensemble that counts the inputs it predicts."""

    def __init__(self) -> None:
        super().__init__(predict_samples)
        self.n_predicted = 0

    def represent(self, batch: np.ndarray) -> np.ndarray:
        self.n_predicted += len(batch)
        return predict_samples(batch)


@pytest.mark.parametrize("kind", ["total", "aleatoric", "epistemic"])
@pytest.mark.parametrize(("index", "max_order"), [("SV", 1), ("k-SII", 2)])
def test_values_add_up_to_uncertainty(kind: str, index: str, max_order: int) -> None:
    """With the exact approximator the values sum to the uncertainty of the whole input."""
    data = np.random.default_rng(1).normal(size=(20, N_FEATURES))
    explainer = ProblyExplainer(
        LinearEnsemble(),
        data=data,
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
        LinearEnsemble(),
        masker=ImageMasker(patch_size=2),
        approximator="exact",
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

    masker = ImageMasker(patch_size=2)
    image = np.ones((3, 5, 5))
    assert masker.n_players(image) == 9  # 3 x 3 patches, the last row and column are 1 pixel wide
    coalition = np.ones(9, dtype=bool)
    coalition[8] = False  # bottom-right patch: only pixel (4, 4)
    masked = masker.mask(image, coalition)
    assert masked.shape == image.shape
    assert masked.sum() == image.sum() - 3  # one pixel in each of the 3 channels


@pytest.mark.parametrize("shape", [(3, 224, 224), (224, 224, 3), (224, 224), (1, 384, 384)])
def test_grid_is_the_same_for_every_image(shape) -> None:
    """A grid has the same players for every size and layout of the image."""
    assert ImageMasker(grid=3).n_players(np.ones(shape)) == 9
    assert ImageMasker(grid=(2, 4)).n_players(np.ones(shape)) == 8


def test_grid_patches_and_regions_split_the_image() -> None:
    image = np.ones((3, 4, 6))
    grid = ImageMasker(grid=(2, 3)).player_regions(image)
    np.testing.assert_array_equal(grid, [[0, 0, 1, 1, 2, 2]] * 2 + [[3, 3, 4, 4, 5, 5]] * 2)
    patches = ImageMasker(patch_size=(2, 4)).player_regions(image)
    np.testing.assert_array_equal(patches, [[0] * 4 + [1] * 2] * 2 + [[2] * 4 + [3] * 2] * 2)

    regions = np.array([[0, 0, 1], [2, 2, 1]])
    masker = ImageMasker(regions=regions)
    assert masker.n_players(np.ones((2, 3))) == 3
    masked = masker.mask(np.ones((2, 3)), np.array([True, False, True]))
    np.testing.assert_array_equal(masked, [[1, 1, 0], [1, 1, 0]])
    with pytest.raises(ValueError, match="shape"):
        masker.mask(np.ones((4, 4)), np.ones(3, bool))


def test_channels_and_baselines() -> None:
    """The order of the channels is detected; the baseline may be a value per channel."""
    first = ImageMasker(grid=(1, 2), baseline=[-1.0, -2.0, -3.0])
    masked = first.mask(np.zeros((3, 2, 4)), np.array([True, False]))
    np.testing.assert_array_equal(masked[:, 0, 2], [-1, -2, -3])
    masked = first.mask(np.zeros((2, 4, 3)), np.array([True, False]))  # channels last
    np.testing.assert_array_equal(masked[0, 2], [-1, -2, -3])
    assert masked[0, 0].sum() == 0
    # an ambiguous 3 x 3 x 3 image is (C, H, W) unless told otherwise
    assert ImageMasker(grid=(1, 3)).player_regions(np.ones((3, 3, 3))).shape == (3, 3)
    last = ImageMasker(grid=(1, 3), channels_first=False)
    np.testing.assert_array_equal(last.mask(np.ones((3, 3, 3)), np.zeros(3, bool)), 0)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({}, "exactly one"),
        ({"grid": 2, "patch_size": 3}, "exactly one"),
        ({"grid": 0}, "positive"),
        ({"patch_size": (2, 0)}, "positive"),
        ({"regions": np.array([[0, 2]])}, "every player"),
        ({"regions": np.array([[0.0, 1.0]])}, "int"),
    ],
)
def test_invalid_image_maskers(options, match) -> None:
    with pytest.raises(ValueError, match=match):
        ImageMasker(**options)
    with pytest.raises(ValueError, match="at least"):
        ImageMasker(grid=5).n_players(np.ones((4, 4)))


def test_explainer_image_options() -> None:
    """grid, patch_size and regions choose an ImageMasker, with the mean of the data as baseline."""
    data = np.random.default_rng(0).normal(size=(5, 3, 4, 4))
    explainer = ProblyExplainer(LinearEnsemble(), data, grid=2)
    masker = explainer.imputer.masker
    assert isinstance(masker, ImageMasker)
    assert masker.grid == (2, 2)
    np.testing.assert_allclose(masker.baseline, data.mean(axis=0))
    regions = np.repeat([[0, 1], [2, 2]], 2, axis=0).repeat(2, axis=1)
    explainer = ProblyExplainer(LinearEnsemble(), regions=regions)
    assert explainer.explain(data[0]).n_players == 3
    with pytest.raises(ValueError, match="exactly one"):
        ProblyExplainer(LinearEnsemble(), grid=2, patch_size=2)
    with pytest.raises(ValueError, match="grid"):
        ProblyExplainer(LinearEnsemble(), data)  # images without regions


def test_invalid_input() -> None:
    """Missing masker data and unknown measures raise errors."""
    with pytest.raises(ValueError, match="masker"):
        ProblyExplainer(LinearEnsemble())
    with pytest.raises(TypeError, match="probly representer"):
        ProblyExplainer(predict_samples, data=np.zeros((2, N_FEATURES)))  # a function is none
    with pytest.raises(ValueError, match="kind"):
        uncertainty(predict_samples(np.ones((1, N_FEATURES))), "unknown")  # type: ignore[arg-type]


def make_explainer(model: LinearEnsemble, **kwargs: object) -> ProblyExplainer:
    data = np.random.default_rng(1).normal(size=(20, N_FEATURES))
    # not random: no seed, so the explainer needs no check whether it depends on the batch
    return ProblyExplainer(model, data=data, seed=None, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(("index", "max_order"), [("SV", 1), ("k-SII", 2)])
def test_decomposition_equals_three_explanations(index: str, max_order: int) -> None:
    """explain_decomposition gives the same values as three explanations, with a third of the calls."""
    x = np.random.default_rng(2).normal(size=N_FEATURES)
    model = LinearEnsemble()
    explainer = make_explainer(model, index=index, max_order=max_order, approximator="exact")
    ivs = explainer.explain_decomposition(x)
    assert list(ivs) == ["total", "aleatoric", "epistemic"]
    assert model.n_predicted == 2**N_FEATURES  # every coalition once
    np.testing.assert_allclose(
        ivs["total"].values, ivs["aleatoric"].values + ivs["epistemic"].values, atol=1e-10
    )
    for kind, iv in ivs.items():
        alone = make_explainer(
            LinearEnsemble(),
            index=index,
            max_order=max_order,
            approximator="exact",
            uncertainty=kind,
        ).explain(x)
        np.testing.assert_allclose(iv.values, alone.values, atol=1e-10)
        assert iv.baseline_value == pytest.approx(alone.baseline_value)


@pytest.mark.parametrize(("index", "max_order"), [("SV", 1), ("k-SII", 2)])
def test_decomposition_with_an_approximator(index: str, max_order: int) -> None:
    """Sampling approximators draw the same coalitions for all three: one budget of model calls."""
    x = np.random.default_rng(2).normal(size=N_FEATURES)
    model = LinearEnsemble()
    kwargs = {"index": index, "max_order": max_order, "approximator": "regression"}
    ivs = make_explainer(model, **kwargs).explain_decomposition(x, budget=10, random_state=7)
    assert model.n_predicted <= 10 + 2  # the budget once (and the empty and full coalition)
    for kind, iv in ivs.items():
        alone = make_explainer(LinearEnsemble(), uncertainty=kind, **kwargs).explain(
            x, budget=10, random_state=7
        )
        np.testing.assert_allclose(iv.values, alone.values, atol=1e-10)
    if index == "SV":  # a linear approximator: the values add up as well
        np.testing.assert_allclose(
            ivs["total"].values, ivs["aleatoric"].values + ivs["epistemic"].values, atol=1e-8
        )


def test_decomposition_keeps_the_chosen_uncertainty() -> None:
    x = np.random.default_rng(2).normal(size=N_FEATURES)
    model = LinearEnsemble()
    explainer = make_explainer(model, uncertainty="aleatoric", approximator="exact")
    explainer.explain_decomposition(x)
    assert explainer.imputer.uncertainty == "aleatoric"
    calls = model.n_predicted
    expected = make_explainer(LinearEnsemble(), uncertainty="aleatoric", approximator="exact")
    np.testing.assert_allclose(explainer.explain(x).values, expected.explain(x).values)
    assert model.n_predicted == 2 * calls  # a new explanation of the input predicts again


def test_predictions_are_not_reused_for_another_input() -> None:
    model = LinearEnsemble()
    explainer = make_explainer(model, approximator="exact")
    first = explainer.explain(np.ones(N_FEATURES)).values
    second = explainer.explain(-np.ones(N_FEATURES)).values
    assert not np.allclose(first, second)
    assert model.n_predicted == 2 * 2**N_FEATURES


def test_a_coalition_asked_twice_is_predicted_once() -> None:
    model = LinearEnsemble()
    explainer = make_explainer(model, approximator="exact")
    explainer.explain(np.ones(N_FEATURES))
    imputer = explainer.imputer
    calls = model.n_predicted
    coalitions = np.array([[True, False, True, False]] * 3)
    values = imputer.value_function(coalitions)
    assert model.n_predicted == calls  # known from the explanation
    assert len(set(values)) == 1
    imputer.fit(np.zeros(N_FEATURES))
    calls = model.n_predicted
    imputer.value_function(coalitions)
    assert model.n_predicted == calls + 1  # three requests, one prediction


def test_tables_are_named_and_plotted() -> None:
    """Column names come from a DataFrame and label the bar, network and heatmap plots."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    columns = ["age", "income", "height", "weight"]
    data = pd.DataFrame(np.random.default_rng(1).normal(size=(20, N_FEATURES)), columns=columns)
    explainer = ProblyExplainer(
        LinearEnsemble(), data=data, seed=None, index="k-SII", max_order=2, approximator="exact"
    )
    assert explainer.feature_names == columns
    mean, spread = explainer.explain_over_seeds(data.to_numpy()[0], seeds=[0, 1])

    fig, ax = explainer.plot(mean, spread=spread, top_k=5)
    labels = [label.get_text() for label in ax.get_yticklabels()]
    assert len(labels) == 5
    assert set(" x ".join(labels).split(" x ")) <= set(columns)
    assert "features" in ax.get_title(loc="left")
    fig, ax = explainer.plot_network(mean)
    assert {text.get_text() for text in ax.texts} & set(columns)
    fig, _ = explainer.plot_heatmap(mean)
    shown = {label.get_text() for axis in fig.axes for label in axis.get_xticklabels()}
    assert set(columns) <= shown
    renamed = ProblyExplainer(LinearEnsemble(), data=data, feature_names=list("abcd"), seed=None)
    assert renamed.feature_names == list("abcd")
    plt.close("all")


def test_groups_of_columns_are_one_player() -> None:
    """Grouped columns (e.g. one-hot) are one player; the values still add up exactly."""
    import pandas as pd

    data = pd.DataFrame(
        np.random.default_rng(1).normal(size=(20, N_FEATURES)), columns=list("abcd")
    )
    explainer = ProblyExplainer(
        LinearEnsemble(), data=data, groups={"bc": ["b", "c"]}, approximator="exact", seed=None
    )
    assert explainer.feature_names == ["a", "bc", "d"]
    iv = explainer.explain(data.iloc[0])  # a row of the DataFrame
    full = uncertainty(predict_samples(data.to_numpy()[:1]), "epistemic")[0]
    assert iv.n_players == 3
    assert iv.values.sum() == pytest.approx(full)  # noqa: PD011 (no DataFrame)
    ivs = explainer.explain_X(data.iloc[:2])
    assert [iv.n_players for iv in ivs] == [3, 3]
    with pytest.raises(ValueError, match="unknown columns"):
        ProblyExplainer(LinearEnsemble(), data=data, groups={"x": ["b", "typo"]})
    with pytest.raises(ValueError, match="groups must be"):
        FeatureMasker(groups=[0, 2, 2, 3])  # player 1 is missing


def test_waterfall_starts_a_new_figure_after_another_plot() -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    explainer = make_explainer(LinearEnsemble(), approximator="exact")
    iv = explainer.explain(np.ones(N_FEATURES))
    heatmap, _ = explainer.plot_heatmap(iv)
    waterfall = iv.plot_waterfall(feature_names=list("abcd"), show=False)
    assert waterfall.get_figure() is not heatmap  # not drawn over the heatmap
    plt.close("all")


def test_bar_plot_starts_a_new_figure_after_another_plot() -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from shapiq.plot import bar_plot

    explainer = make_explainer(LinearEnsemble(), approximator="exact")
    rows = np.ones((2, N_FEATURES))
    heatmap, _ = explainer.plot_heatmap(explainer.explain(rows[0]))
    assert bar_plot(explainer.explain_X(rows)).get_figure() is not heatmap
    plt.close("all")
