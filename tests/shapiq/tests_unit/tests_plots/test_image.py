"""This module contains all tests for the image plot."""

from __future__ import annotations

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from shapiq.interaction_values import InteractionValues
from shapiq.plot import image_plot
from shapiq.plot.utils import format_scaled


def make_values(n_players: int, max_order: int = 2) -> InteractionValues:
    rng = np.random.default_rng(0)
    values = {
        interaction: float(rng.normal())
        for order in range(max_order + 1)
        for interaction in combinations(range(n_players), order)
    }
    return InteractionValues(
        values=values,
        index="k-SII",
        max_order=max_order,
        min_order=0,
        n_players=n_players,
        baseline_value=0.1,
    )


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def image() -> np.ndarray:
    return np.random.default_rng(1).integers(0, 255, size=(30, 30, 3), dtype=np.uint8)


def test_image_plot_grid_and_regions(image) -> None:
    fig, (_, right) = image_plot(make_values(9), image, grid=3, top_k=4)
    assert isinstance(fig, plt.Figure)
    assert len(right.patches) == 4
    regions = np.zeros((30, 30), int)
    regions[:, 15:] = 1
    regions[20:] = 2
    assert image_plot(make_values(3), image, regions=regions) is not None
    assert image_plot(make_values(4), image.mean(axis=-1)) is not None  # grayscale, square grid


def test_interaction_lines(image) -> None:
    iv = make_values(9)
    _, (left, _) = image_plot(iv, image, grid=3)
    assert len(left.lines) == 2 * 3  # by default the 3 strongest pairs
    _, (left, _) = image_plot(iv, image, grid=3, interactions=0)
    assert len(left.lines) == 0
    _, (left, _) = image_plot(iv, image, grid=3, interactions=4)
    assert len(left.lines) == 2 * 4  # every pair: a white halo and the colored line
    assert left.get_xlim() == (-0.5, 29.5)  # the lines keep the image in place
    _, (left, _) = image_plot(iv, image, grid=3, interactions=1000)  # all 36 pairs
    assert len(left.lines) == 2 * 36
    _, (left, _) = image_plot(make_values(9, max_order=1), image, grid=3, interactions=5)
    assert len(left.lines) == 0  # no pairs to draw


def test_focus_shows_the_interactions_with_one_region(image) -> None:
    iv = make_values(9, max_order=3)
    _, (left, right) = image_plot(iv, image, grid=3, focus=4, interactions=3)
    heat = left.images[1].get_array()
    limit = float(np.abs(heat).max())
    assert heat[15, 0] == pytest.approx(iv[(3, 4)])  # region 3 shows its interaction with 4
    assert heat[15, 15] == 0  # the focused region itself
    assert left.get_title(loc="left") == "Interactions with region 4"
    assert len(left.lines) == 2 * 3  # only pairs with region 4
    own = [t.get_text() for t in left.texts if t.get_text().startswith("own ")]
    assert len(own) == 1  # its own effect
    assert own[0] in {f"own {format_scaled(iv[(4,)], x)}" for x in (limit, *map(abs, iv.values))}
    labels = [t.get_text() for t in right.get_yticklabels()]
    assert all("4" in label for label in labels)  # only groups that contain region 4


def test_regions_without_pixels_are_skipped(image) -> None:
    regions = np.zeros((30, 30), int)
    regions[:, 15:] = 2  # player 1 has no pixels
    _, (left, _) = image_plot(make_values(3), image, regions=regions, interactions=3, focus=1)
    assert len(left.lines) == 0  # every pair of player 1 has no place on the image


def test_image_plot_invalid_input(image) -> None:
    iv = make_values(9)
    with pytest.raises(ValueError, match="interactions"):
        image_plot(iv, image, grid=3, interactions=-1)
    with pytest.raises(ValueError, match="focus"):
        image_plot(iv, image, grid=3, focus=9)
    with pytest.raises(ValueError, match="pairwise"):
        image_plot(make_values(9, max_order=1), image, grid=3, focus=0)
    with pytest.raises(ValueError, match="grid"):
        image_plot(iv, image, grid=2)


def test_plot_image_from_interaction_values(image) -> None:
    fig, _ = make_values(9).plot_image(image, grid=3, focus=0, show=False)
    assert isinstance(fig, plt.Figure)


def test_stronger_regions_are_colored_more_intensely(image) -> None:
    iv = make_values(9, max_order=1)
    iv[(0,)], iv[(1,)] = 5.0, 0.01
    _, (left, _) = image_plot(iv, image, grid=3)
    alpha = left.images[1].get_alpha()
    assert alpha[0, 0] > alpha[0, 15]  # region 0 is strong, region 1 is weak


def test_image_plot_shows_the_prediction(image) -> None:
    def badge(fig) -> list[str]:
        return [t.get_text() for t in fig.texts if t.get_gid() == "prediction"]

    fig, _ = image_plot(make_values(9), image, grid=3)
    assert badge(fig) == []
    fig, _ = image_plot(make_values(9), image, grid=3, prediction=("tabby cat", 0.873))
    assert badge(fig) == ["predicted class: tabby cat  (87.3%)"]
    fig, _ = image_plot(make_values(9), image, grid=3, prediction="dog")
    assert badge(fig) == ["predicted class: dog"]


def test_spread_draws_error_bars(image) -> None:
    iv = make_values(9)
    spread = InteractionValues(
        values=dict.fromkeys(iv.interaction_lookup, 0.5),
        index="k-SII",
        max_order=2,
        min_order=0,
        n_players=9,
        baseline_value=0.0,
    )
    _, (_, right) = image_plot(iv, image, grid=3, top_k=4, spread=spread)
    bars = [c for c in right.containers if type(c).__name__ == "ErrorbarContainer"]
    assert len(bars) == 1
    assert len(bars[0].lines[2][0].get_segments()) == 4  # an error bar per effect
    assert [t.get_text() for t in right.get_legend().get_texts()][-1] == "± spread"
    low, high = right.get_xlim()
    values = [patch.get_width() for patch in right.patches]
    assert low <= min(0.0, *(v - 0.5 for v in values))
    assert high >= max(0.0, *(v + 0.5 for v in values))
    _, (_, plain) = image_plot(iv, image, grid=3, top_k=4)
    assert len(plain.get_legend().get_texts()) == 2
    with pytest.raises(ValueError, match="spread has 4 players"):
        image_plot(iv, image, grid=3, spread=make_values(4))


def test_effects_plot_and_network_with_array_names() -> None:
    """The bar plot of tables, and the network plot takes names as an array."""
    from shapiq.plot import effects_plot, network_plot

    iv = InteractionValues(
        values=np.array([0.0, 0.3, -0.2, 0.1, 0.05]),
        index="k-SII",
        max_order=2,
        min_order=0,
        n_players=3,
        interaction_lookup={(): 0, (0,): 1, (1,): 2, (2,): 3, (0, 1): 4},
        baseline_value=0.0,
    )
    names = np.array(["a", "b", "c"])
    _, ax = effects_plot(iv, feature_names=names, top_k=3, prediction=("cat", 0.9))
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b", "c"]
    _, ax = network_plot(iv, feature_names=names)
    assert {"a", "b", "c"} <= {text.get_text() for text in ax.texts}
    plt.close("all")
