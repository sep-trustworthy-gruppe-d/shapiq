"""This module contains all tests for the heatmap plot."""

from __future__ import annotations

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from shapiq.interaction_values import InteractionValues
from shapiq.plot import heatmap_plot


def make_values(
    n_players: int, max_order: int = 2, min_order: int = 0, seed: int = 0
) -> InteractionValues:
    """Random interaction values of all coalitions from ``min_order`` to ``max_order``."""
    rng = np.random.default_rng(seed)
    values = {
        interaction: float(rng.normal())
        for order in range(min_order, max_order + 1)
        for interaction in combinations(range(n_players), order)
    }
    return InteractionValues(
        values=values,
        index="k-SII",
        max_order=max_order,
        min_order=min_order,
        n_players=n_players,
        baseline_value=0.5,
    )


def dots(ax) -> dict[tuple[int, int], float]:
    """The drawn dots: (row, column) -> marker area."""
    collection = ax.collections[1]  # the first collection is the gray background
    return {
        (round(y), round(x)): float(size)
        for (x, y), size in zip(collection.get_offsets(), collection.get_sizes(), strict=True)
    }


def labels(ax) -> dict[tuple[int, int], str]:
    """The values written into the cells: (row, column) -> text (without the details line)."""
    return {
        (round(t.get_position()[1]), round(t.get_position()[0])): t.get_text()
        for t in ax.texts
        if t.get_transform() == ax.transData
    }


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_heatmap_shows_main_effects_and_pairs() -> None:
    iv = make_values(4)
    fig, ax = heatmap_plot(iv, annotate=True)
    assert isinstance(fig, plt.Figure)
    shown = dots(ax)
    assert len(shown) == 10  # 4 first-order values and every pair once, in the lower triangle
    assert (2, 0) in shown
    assert (0, 2) not in shown
    assert len(labels(ax)) == 10
    _, ax = heatmap_plot(iv, triangle=False, annotate=True)
    assert len(dots(ax)) == 16  # the symmetric matrix
    assert labels(ax)[(0, 2)] == labels(ax)[(2, 0)]


def test_stronger_values_get_larger_dots() -> None:
    iv = make_values(3)
    iv[(0, 1)], iv[(0, 2)] = 2.0, -0.5
    _, ax = heatmap_plot(iv)
    shown = dots(ax)
    assert shown[(1, 0)] > shown[(2, 0)] > 0
    edges = ax.collections[1].get_edgecolors()
    assert len(edges) == len(shown)  # the first-order values are outlined


@pytest.mark.parametrize(
    ("max_order", "min_order"),
    [(1, 0), (2, 0), (2, 2), (3, 0), (4, 1)],
)
def test_heatmap_works_for_every_order(max_order: int, min_order: int) -> None:
    """First-order values only fill the diagonal; groups of more than two are left out."""
    fig, ax = heatmap_plot(make_values(5, max_order, min_order))
    assert len(ax.get_xticklabels()) == 5
    assert isinstance(fig, plt.Figure)


def test_heatmap_edge_cases() -> None:
    zeros = InteractionValues(
        values=np.zeros(4),
        interaction_lookup={(): 0, (0,): 1, (1,): 2, (0, 1): 3},
        index="SII",
        max_order=2,
        min_order=0,
        n_players=2,
        baseline_value=0.0,
    )
    assert heatmap_plot(zeros) is not None  # all values zero
    assert heatmap_plot(make_values(1)) is not None  # a single player
    sparse = InteractionValues(
        values={(0,): 1.0, (3,): -1.0, (1, 2): 0.5},  # most pairs missing
        index="k-SII",
        max_order=2,
        min_order=1,
        n_players=4,
        baseline_value=0.0,
    )
    _, ax = heatmap_plot(sparse, annotate=True)
    assert labels(ax)[(2, 1)] == "+0.5"
    assert labels(ax)[(3, 0)] == "0"


@pytest.mark.parametrize("sort", ["index", "importance", "cluster"])
@pytest.mark.parametrize("n_players", [1, 2, 3, 8])
def test_heatmap_sorting(sort: str, n_players: int) -> None:
    _, ax = heatmap_plot(make_values(n_players), sort=sort)
    names = sorted(int(t.get_text()) for t in ax.get_xticklabels())
    assert names == list(range(n_players))  # every player once


def test_heatmap_importance_puts_the_strongest_player_first() -> None:
    iv = make_values(4)
    iv[(2,)] = 100.0
    _, ax = heatmap_plot(iv, sort="importance")
    assert ax.get_xticklabels()[0].get_text() == "2"


def test_heatmap_many_players() -> None:
    iv = make_values(40)
    _, ax = heatmap_plot(iv)  # the 20 most important players, no annotations
    assert len(ax.get_xticklabels()) == 20
    assert not labels(ax)
    assert any("top 20 of 40" in t.get_text() for t in ax.texts)
    _, ax = heatmap_plot(iv, max_display=None, annotate=True)
    assert len(dots(ax)) == 40 * 41 // 2


def test_heatmap_options() -> None:
    iv = make_values(3)
    names = ["first feature", "second feature", "third feature"]
    _, ax = heatmap_plot(iv, feature_names=names, abbreviate=True, title="Title")
    assert ax.get_title(loc="left") == "Title"
    _, ax = heatmap_plot(iv, feature_names=np.array(names))
    assert ax.get_xticklabels()[0].get_text() == "first feature"
    _, ax = heatmap_plot(iv, feature_names={1: "b"}, value_label="uncertainty")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "b", "2"]
    assert ax.get_legend().get_title().get_text() == "effect on uncertainty"
    _, ax = heatmap_plot(iv, show_main_effects=False, annotate=False)
    assert (0, 0) not in dots(ax)
    assert not labels(ax)


def test_heatmaps_side_by_side() -> None:
    fig, axes = plt.subplots(1, 3)
    for seed, ax in enumerate(axes):
        returned_fig, returned_ax = heatmap_plot(make_values(4, seed=seed), ax=ax)
        assert returned_fig is fig
        assert returned_ax is ax


def test_heatmap_compares_explanations() -> None:
    """Several explanations share one scale and one order of the players."""
    ivs = {"total": make_values(5, seed=0), "aleatoric": make_values(5, seed=1)}
    ivs["aleatoric"][(3,)] = 50.0  # the strongest value of all
    fig, axes = heatmap_plot(ivs, sort="importance", value_label="uncertainty")
    assert isinstance(fig, plt.Figure)
    assert len(axes) == 2
    assert axes[0].get_title(loc="left") == "total"
    assert axes[0].get_legend() is None  # one legend for the shared scale
    assert axes[1].get_legend() is not None
    orders = [[t.get_text() for t in ax.get_xticklabels()] for ax in axes]
    assert orders[0] == orders[1]
    assert orders[0][0] == "3"  # the order fits both explanations
    # on the shared scale, the values of "total" are small next to 50
    assert max(dots(axes[0]).values()) < 0.2 * max(dots(axes[1]).values())
    _, axes = heatmap_plot([make_values(3), make_values(3, seed=2)], title="Classes")
    assert len(axes) == 2


def test_heatmap_own_scales() -> None:
    """share_scale=False gives every explanation its own scale and legend."""
    ivs = [make_values(4, seed=0), make_values(4, seed=1)]
    ivs[1][(0,)] = 50.0
    _, axes = heatmap_plot(ivs, share_scale=False)
    assert all(ax.get_legend() is not None for ax in axes)
    largest = [max(dots(ax).values()) for ax in axes]
    assert largest[0] == pytest.approx(largest[1])  # the strongest dot of each fills its cell


def test_heatmap_comparison_errors() -> None:
    with pytest.raises(ValueError, match="same number"):
        heatmap_plot([make_values(3), make_values(4)])
    with pytest.raises(ValueError, match="no interaction values"):
        heatmap_plot([])
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="single explanation"):
        heatmap_plot([make_values(3), make_values(3)], ax=ax)


def test_heatmap_from_interaction_values() -> None:
    fig, ax = make_values(3).plot_heatmap(show=False, sort="cluster")
    assert isinstance(fig, plt.Figure)
    assert ax.collections


def test_heatmap_invalid_input() -> None:
    iv = make_values(3)
    with pytest.raises(ValueError, match="sort"):
        heatmap_plot(iv, sort="random")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_display"):
        heatmap_plot(iv, max_display=0)
    with pytest.raises(ValueError, match="feature names"):
        heatmap_plot(iv, feature_names=["a"])


def test_heatmap_feature_images_and_prediction() -> None:
    from matplotlib.offsetbox import AnnotationBbox

    images = [np.full((8, 8, 3), 40 * i, dtype=np.uint8) for i in range(4)]
    fig, ax = heatmap_plot(make_values(4), feature_images=images, prediction=("cat", 0.5))
    boxes = [a for a in ax.artists if isinstance(a, AnnotationBbox)]
    assert len(boxes) == 2 * 4  # below every column and left of every row
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "1", "2", "3"]  # names stay
    assert [t.get_text() for t in fig.texts if t.get_gid() == "prediction"] == [
        "predicted class: cat  (50.0%)"
    ]
    assert any("strongest" in t.get_text() for t in ax.texts)
    with pytest.raises(ValueError, match="feature images"):
        heatmap_plot(make_values(4), feature_images=images[:2])
