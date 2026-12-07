"""This module contains the image plot."""

from __future__ import annotations

from math import isqrt
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from ._config import BLUE, LINES, NEUTRAL, RED
from .utils import player_names, strength_color

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import ArrayLike

    from shapiq.interaction_values import InteractionValues

__all__ = ["image_plot"]

_MAX_LABELED_PLAYERS = 16  # the regions are only labeled while the labels stay readable
_GRAYSCALE_NDIM = 2
_PAIR = 2


def _grid_regions(height: int, width: int, rows: int, cols: int) -> np.ndarray:
    """Number the cells of a ``rows x cols`` grid over an image row by row, from 0."""
    row = np.arange(height) * rows // height
    col = np.arange(width) * cols // width
    return row[:, None] * cols + col[None, :]


def _get_regions(
    image: np.ndarray,
    n_players: int,
    grid: int | tuple[int, int] | None,
    regions: np.ndarray | None,
) -> np.ndarray:
    """Return the player of every pixel, either given or as a grid over the image."""
    height, width = image.shape[:2]
    if regions is None:
        if grid is None:  # a square grid is the default
            grid = isqrt(n_players)
        rows, cols = (grid, grid) if isinstance(grid, int) else grid
        if rows * cols != n_players:
            msg = f"A {rows} x {cols} grid has {rows * cols} regions, but there are {n_players} players."
            raise ValueError(msg)
        return _grid_regions(height, width, rows, cols)
    if grid is not None:
        msg = "Pass either grid or regions, not both."
        raise ValueError(msg)
    regions = np.asarray(regions)
    if regions.shape != (height, width):
        msg = f"regions must have the shape of the image {(height, width)}, got {regions.shape}."
        raise ValueError(msg)
    if regions.min() < 0 or regions.max() >= n_players:
        msg = f"regions must contain player indices from 0 to {n_players - 1}."
        raise ValueError(msg)
    return regions


def _region_centers(
    regions: np.ndarray, n_players: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the mean ``x`` and ``y`` pixel position and the pixel count of every region."""
    ys, xs = np.indices(regions.shape)
    counts = np.bincount(regions.ravel(), minlength=n_players)
    centers_x = np.bincount(regions.ravel(), xs.ravel(), n_players) / np.maximum(counts, 1)
    centers_y = np.bincount(regions.ravel(), ys.ravel(), n_players) / np.maximum(counts, 1)
    return centers_x, centers_y, counts


def _value_color(value: float) -> str:
    """Red for positive and blue for negative values, as in the bar plot."""
    return RED.hex if value >= 0 else BLUE.hex


def _draw_regions(
    fig: Figure,
    ax: Axes,
    image: np.ndarray,
    *,
    regions: np.ndarray,
    values: np.ndarray,
    names: Sequence[str],
    limit: float,
    heading: str,
    colorbar_label: str,
    focus: int | None = None,
    focus_value: float = 0.0,
    compact: bool = False,
) -> None:
    """Draw the value of every region over the image and label the regions.

    The ``focus`` region is outlined and labeled with its own effect. With ``compact`` labels, a
    node at the center of every region shows its value as in the network plot (larger and more
    intense for stronger values), with the name above and the value below it, and the regions are
    colored more lightly, so that the lines between the nodes stand out.
    """
    cmap = LinearSegmentedColormap.from_list("image_plot", [BLUE.hex, NEUTRAL.hex, RED.hex])
    ax.imshow(image, cmap="gray" if image.ndim == _GRAYSCALE_NDIM else None)
    heat = ax.imshow(
        values[regions], cmap=cmap, vmin=-limit, vmax=limit, alpha=0.35 if compact else 0.55
    )
    if focus is not None and (regions == focus).any():
        ax.contour(regions == focus, levels=[0.5], colors="#333333", linewidths=2.5)
    if len(values) <= _MAX_LABELED_PLAYERS:  # label every region at its center
        centers_x, centers_y, counts = _region_centers(regions, len(values))
        for player in map(int, np.flatnonzero(counts)):
            x, y = centers_x[player], centers_y[player]
            is_focus = player == focus
            value = focus_value if is_focus else values[player]
            text = f"own {value:+.3g}" if is_focus else f"{value:+.3g}"
            box = {"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1.5}
            if compact:  # a node as in the network plot, name above and value below it
                strength = abs(value) / limit
                diameter = 10 + 24 * np.sqrt(min(strength, 1.0))
                ax.scatter(
                    x,
                    y,
                    s=diameter**2,
                    color=[strength_color(value, strength)],
                    edgecolors="black" if is_focus else "white",
                    linewidths=1.5,
                    zorder=6,
                )
                for label, shift, color, weight in (
                    (names[player], diameter / 2 + 7, "black", "bold"),
                    (text, -diameter / 2 - 7, _value_color(value), "normal"),
                ):
                    ax.annotate(
                        label,
                        (x, y),
                        xytext=(0, shift),
                        textcoords="offset points",
                        ha="center",
                        va="center",
                        fontsize=8,
                        fontweight=weight,
                        color=color,
                        zorder=7,
                        bbox=box,
                    )
            else:
                ax.text(
                    x,
                    y,
                    names[player],
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    zorder=6,
                    fontweight="bold",
                    bbox=box,
                )
                ax.text(
                    x,
                    y,
                    text,
                    ha="center",
                    va="top",
                    fontsize=9,
                    zorder=6,
                    color=_value_color(value),
                    bbox=box,
                )
    ax.set_axis_off()
    ax.set_title(heading, loc="left")
    colorbar = fig.colorbar(heat, ax=ax, fraction=0.046, pad=0.02)
    colorbar.set_label(colorbar_label)
    colorbar.outline.set_visible(False)


def _draw_lines(
    ax: Axes,
    regions: np.ndarray,
    pairs: dict[tuple[int, ...], float],
    limit: float,
    n_players: int,
) -> None:
    """Draw pairwise interactions as lines between the centers of their regions.

    As in the network plot, stronger interactions are wider and more opaque. The value of every
    line is written at its middle.
    """
    centers_x, centers_y, counts = _region_centers(regions, n_players)
    x_limits, y_limits = ax.get_xlim(), ax.get_ylim()
    for (i, j), value in pairs.items():
        if counts[i] == 0 or counts[j] == 0:  # a player without pixels has no place on the image
            continue
        strength = abs(value) / limit
        xs, ys = [centers_x[i], centers_x[j]], [centers_y[i], centers_y[j]]
        ax.plot(
            xs,
            ys,
            color="white",
            linewidth=3.5 + 6 * strength,
            alpha=0.7,
            solid_capstyle="round",
            zorder=3,
        )  # a halo, so that lines show on any image
        ax.plot(
            xs,
            ys,
            color=strength_color(value, strength, min_weight=0.35),
            linewidth=1.5 + 6 * strength,
            solid_capstyle="round",
            zorder=4,
        )
        ax.text(
            sum(xs) / 2,
            sum(ys) / 2,
            f"{value:+.2g}",
            ha="center",
            va="center",
            fontsize=7.5,
            color=_value_color(value),
            zorder=5,
            bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1},
        )
    ax.set_xlim(x_limits)
    ax.set_ylim(y_limits)


def _draw_effects(
    ax: Axes,
    effects: dict[tuple[int, ...], float],
    names: Sequence[str],
    limit: float,
    value_label: str | None,
) -> None:
    """Draw the strongest effects of single regions and of groups of regions as bars."""
    values = list(effects.values())
    bars = ax.barh(range(len(values)), values, height=0.55, color=[_value_color(v) for v in values])
    labels = ax.bar_label(bars, fmt="%+.3g", padding=3, fontsize=9)
    for label, value in zip(labels, values, strict=True):
        label.set_color(_value_color(value))
    ax.set_yticks(range(len(values)), [" x ".join(names[i] for i in key) for key in effects])
    ax.invert_yaxis()
    ax.axvline(0, color=LINES.hex, lw=1)
    ax.set_xlim(-limit * 1.6, limit * 1.6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#eeeeee", lw=1)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    what = "interaction value" if value_label is None else f"effect on {value_label}"
    positive = "positive" if value_label is None else f"raises {value_label}"
    negative = "negative" if value_label is None else f"lowers {value_label}"
    has_groups = any(len(key) > 1 for key in effects)
    ax.set_xlabel(what)
    ax.set_title(
        "Strongest effects" + (" (regions and groups A x B)" if has_groups else " (regions)"),
        loc="left",
    )
    ax.legend(
        handles=[Patch(color=RED.hex, label=positive), Patch(color=BLUE.hex, label=negative)],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=False,
    )


def image_plot(
    interaction_values: InteractionValues,
    image: ArrayLike,
    *,
    grid: int | tuple[int, int] | None = None,
    regions: np.ndarray | None = None,
    feature_names: Sequence[str] | Mapping[int, str] | None = None,
    top_k: int = 8,
    title: str | None = None,
    value_label: str | None = None,
    interactions: int = 0,
    focus: int | None = None,
    show: bool = False,
) -> tuple[Figure, tuple[Axes, Axes]] | None:
    """Plot the effects of the regions of an image on the image.

    The players are regions of the image: the cells of a grid or any other partition, e.g.
    superpixels. The left plot colors every region by its first-order value over the image
    (red for positive and blue for negative values), the right plot shows the ``top_k`` strongest
    effects of single regions and, if they were computed, of groups of regions.

    Interactions of pairs of regions can be drawn on the image as well: ``interactions`` draws the
    strongest ones as lines between the centers of the regions, and ``focus`` colors every region
    by its interaction with one region instead of its own effect, so that the image shows which
    regions act together with it.

    Args:
        interaction_values: The explanation of the regions as an InteractionValues object.
        image: The explained image, an array of shape ``(height, width)`` or ``(height, width, 3)``
            or anything that converts to it, e.g. a ``PIL`` image.
        grid: The regions are the cells of a grid over the image, numbered row by row from 0.
            An int ``g`` is a ``g x g`` grid, a tuple is ``(rows, columns)``. Defaults to a square
            grid if ``regions`` is not given.
        regions: Alternatively, an integer array of the shape of the image with the player of every
            pixel (e.g. from superpixels). Not together with ``grid``.
        feature_names: The names of the regions (list or dict mapping the player to its name). If
            no names are provided, the player indices are used. Defaults to ``None``.
        top_k: The number of effects in the bar chart. Defaults to ``8``.
        title: A headline, e.g. the predicted class. The index and the baseline value are
            appended. Defaults to ``None``.
        value_label: What the values explain, e.g. ``"uncertainty"`` or ``"the prediction"``. It
            appears in the axis label and the legend. Defaults to ``None``.
        interactions: The number of the strongest pairwise interactions to draw as lines between
            the centers of their regions (red for positive, blue for negative values, thicker for
            stronger ones). With ``focus``, only the interactions of the focused region. Needs
            interactions of order 2. Defaults to ``0`` (no lines).
        focus: A region whose interactions are shown: the regions are colored by their pairwise
            interaction with it, it is outlined, and the bar chart shows the effects of the groups
            that contain it. Needs interactions of order 2. Defaults to ``None`` (the first-order
            values).
        show: Whether to show the plot. Defaults to ``False``.

    Returns:
        A tuple of the figure and the two axes (regions, effects) if ``show`` is ``False``,
        otherwise ``None``.

    Raises:
        ValueError: If the regions do not match the image or the players, ``interactions`` is
            negative, ``focus`` is no player, or ``focus`` is given without pairwise interactions.

    Example:
        >>> iv = explainer.explain(image)  # an explanation with 9 players
        >>> fig, axes = image_plot(iv, image, grid=3, title="Predicted class: crocodile")
        >>> fig, axes = image_plot(iv, image, grid=3, interactions=5)  # the 5 strongest pairs
        >>> fig, axes = image_plot(iv, image, grid=3, focus=4)  # what acts together with region 4
    """
    n_players = interaction_values.n_players
    image = np.asarray(image)
    regions = _get_regions(image, n_players, grid, regions)
    names = player_names(feature_names, n_players)

    if interactions < 0:
        msg = f"interactions must be at least 0, got {interactions}."
        raise ValueError(msg)
    pairs = {k: float(v) for k, v in interaction_values.interactions.items() if len(k) == _PAIR}
    if focus is not None:
        if not 0 <= focus < n_players:
            msg = f"focus must be a player from 0 to {n_players - 1}, got {focus}."
            raise ValueError(msg)
        if not pairs:
            msg = "focus needs pairwise interactions, e.g. index='k-SII' with max_order=2."
            raise ValueError(msg)
        pairs = {k: v for k, v in pairs.items() if focus in k}

    ranked = sorted(
        (k for k in interaction_values.interaction_lookup if k and (focus is None or focus in k)),
        key=lambda k: -abs(interaction_values[k]),
    )
    effects = {key: float(interaction_values[key]) for key in ranked[:top_k]}
    lines = dict(sorted(pairs.items(), key=lambda kv: -abs(kv[1]))[:interactions])
    what = "interaction value" if value_label is None else f"effect on {value_label}"
    if focus is None:
        region_values = np.array([interaction_values[(i,)] for i in range(n_players)])
        heading, colorbar_label = "Effect of each region", what
    else:  # the interaction of every region with the focused one
        region_values = np.array(
            [interaction_values[(focus, i)] if i != focus else 0.0 for i in range(n_players)]
        )
        heading = f"Interactions with region {names[focus]}"
        colorbar_label = f"interaction with region {names[focus]}"
    limit = max(
        float(np.abs(region_values).max()),
        *map(abs, effects.values()),
        *map(abs, lines.values()),
        1e-12,
    )

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.15]}
    )
    _draw_regions(
        fig,
        left,
        image,
        regions=regions,
        values=region_values,
        names=names,
        limit=limit,
        heading=heading,
        colorbar_label=colorbar_label,
        focus=focus,
        focus_value=interaction_values[(focus,)] if focus is not None else 0.0,
        compact=bool(lines),
    )
    if lines:
        _draw_lines(left, regions, lines, limit, n_players)
    _draw_effects(right, effects, names, limit, value_label)
    headline = f"{title}   |   " if title else ""
    fig.suptitle(
        f"{headline}{interaction_values.index}, baseline value: {interaction_values.baseline_value:.4g}",
        x=0.02,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout()

    if not show:
        return fig, (left, right)
    plt.show()
    return None
