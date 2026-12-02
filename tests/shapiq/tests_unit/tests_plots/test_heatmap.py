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


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_heatmap_shows_main_effects_and_pairs() -> None:
    iv = make_values(4)
    fig, ax = heatmap_plot(iv)
    assert isinstance(fig, plt.Figure)
    matrix = ax.images[0].get_array()
    assert matrix.shape == (4, 4)
    assert matrix[1, 1] == pytest.approx(iv[(1,)])
    assert matrix[0, 2] == pytest.approx(iv[(0, 2)])
    assert matrix[2, 0] == pytest.approx(iv[(0, 2)])  # symmetric
    assert len(ax.texts) == 16  # annotated for few players


@pytest.mark.parametrize(
    ("max_order", "min_order"),
    [(1, 0), (2, 0), (2, 2), (3, 0), (4, 1)],
)
def test_heatmap_works_for_every_order(max_order: int, min_order: int) -> None:
    """First-order values only fill the diagonal; groups of more than two are left out."""
    fig, ax = heatmap_plot(make_values(5, max_order, min_order))
    assert ax.images[0].get_array().shape == (5, 5)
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
    _, ax = heatmap_plot(sparse)
    assert ax.images[0].get_array()[1, 2] == pytest.approx(0.5)
    assert ax.images[0].get_array()[0, 3] == 0


@pytest.mark.parametrize("sort", ["index", "importance", "cluster"])
@pytest.mark.parametrize("n_players", [1, 2, 3, 8])
def test_heatmap_sorting(sort: str, n_players: int) -> None:
    _, ax = heatmap_plot(make_values(n_players), sort=sort)
    labels = sorted(int(t.get_text()) for t in ax.get_xticklabels())
    assert labels == list(range(n_players))  # every player once


def test_heatmap_importance_puts_the_strongest_player_first() -> None:
    iv = make_values(4)
    iv[(2,)] = 100.0
    _, ax = heatmap_plot(iv, sort="importance")
    assert ax.get_xticklabels()[0].get_text() == "2"


def test_heatmap_many_players() -> None:
    iv = make_values(40)
    _, ax = heatmap_plot(iv)  # the 20 most important players, no annotations
    assert ax.images[0].get_array().shape == (20, 20)
    assert len(ax.texts) == 0
    assert "top 20 of 40" in ax.get_title(loc="left")
    _, ax = heatmap_plot(iv, max_display=None, annotate=True)
    assert ax.images[0].get_array().shape == (40, 40)
    assert len(ax.texts) == 40 * 40


def test_heatmap_options() -> None:
    iv = make_values(3)
    names = ["first feature", "second feature", "third feature"]
    _, ax = heatmap_plot(iv, feature_names=names, abbreviate=True, title="Title")
    assert ax.get_title(loc="left").startswith("Title")
    _, ax = heatmap_plot(iv, feature_names=np.array(names))
    assert ax.get_xticklabels()[0].get_text() == "first feature"
    _, ax = heatmap_plot(iv, feature_names={1: "b"}, value_label="uncertainty")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "b", "2"]
    _, ax = heatmap_plot(iv, show_main_effects=False, annotate=False)
    assert np.ma.is_masked(ax.images[0].get_array()[0, 0])  # the hidden diagonal
    assert len(ax.texts) == 0


def test_heatmaps_side_by_side() -> None:
    fig, axes = plt.subplots(1, 3)
    for seed, ax in enumerate(axes):
        returned_fig, returned_ax = heatmap_plot(make_values(4, seed=seed), ax=ax)
        assert returned_fig is fig
        assert returned_ax is ax


def test_heatmap_from_interaction_values() -> None:
    fig, ax = make_values(3).plot_heatmap(show=False, sort="cluster")
    assert isinstance(fig, plt.Figure)
    assert ax.images


def test_heatmap_invalid_input() -> None:
    iv = make_values(3)
    with pytest.raises(ValueError, match="sort"):
        heatmap_plot(iv, sort="random")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_display"):
        heatmap_plot(iv, max_display=0)
    with pytest.raises(ValueError, match="feature names"):
        heatmap_plot(iv, feature_names=["a"])
