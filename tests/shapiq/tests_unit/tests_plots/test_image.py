"""This module contains all tests for the image plot."""

from __future__ import annotations

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from shapiq.interaction_values import InteractionValues
from shapiq.plot import image_plot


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
    assert heat[15, 0] == pytest.approx(iv[(3, 4)])  # region 3 shows its interaction with 4
    assert heat[15, 15] == 0  # the focused region itself
    assert left.get_title(loc="left") == "Interactions with region 4"
    assert len(left.lines) == 2 * 3  # only pairs with region 4
    assert any(t.get_text() == f"own {iv[(4,)]:+.3g}" for t in left.texts)  # its own effect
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
