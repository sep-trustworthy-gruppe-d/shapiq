"""This module contains the image plot."""

from __future__ import annotations

from math import isqrt
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ._config import BLUE, NEUTRAL, RED
from .utils import add_prediction, format_scaled, player_names, strength_color

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import ArrayLike

    from shapiq.interaction_values import InteractionValues

    from .utils import Prediction

__all__ = ["effects_plot", "image_plot"]

_MAX_LABELED_PLAYERS = 16  # the regions are only labeled while the labels stay readable
_GRAYSCALE_NDIM = 2
_PAIR = 2
_AUTO_LINES = 3  # the strongest pairs drawn on the image by default
_MIN_ALPHA, _MAX_ALPHA = 0.12, 0.6  # the color of weak regions lets the image show through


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


def _outline(regions: np.ndarray) -> np.ndarray:
    """The pixels at the border of two regions."""
    outline = np.zeros(regions.shape, dtype=bool)
    outline[:, 1:] |= regions[:, 1:] != regions[:, :-1]
    outline[1:, :] |= regions[1:, :] != regions[:-1, :]
    return outline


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

    The ``focus`` region is outlined and labeled with its own effect. ``compact`` labels are nodes
    as in the network plot (name above, value below), over lighter regions, for the lines.
    """
    cmap = LinearSegmentedColormap.from_list("image_plot", [BLUE.hex, NEUTRAL.hex, RED.hex])
    ax.imshow(image, cmap="gray" if image.ndim == _GRAYSCALE_NDIM else None)
    # stronger regions are colored more intensely, weak ones keep the image visible
    strength = np.clip(np.abs(values) / limit, 0.0, 1.0)
    alpha = _MIN_ALPHA + (_MAX_ALPHA - _MIN_ALPHA) * strength
    heat = ax.imshow(
        values[regions],
        cmap=cmap,
        vmin=-limit,
        vmax=limit,
        alpha=(0.7 if compact else 1.0) * alpha[regions],
    )
    outline = _outline(regions)  # the borders of the regions, as in the network plot
    ax.imshow(
        np.ma.masked_where(~outline, outline.astype(float)),
        cmap=ListedColormap(["white"]),
        alpha=0.8,
        interpolation="nearest",
    )
    if focus is not None and (regions == focus).any():
        ax.contour(regions == focus, levels=[0.5], colors="#333333", linewidths=2.5)
    if len(values) <= _MAX_LABELED_PLAYERS:  # label every region at its center
        centers_x, centers_y, counts = _region_centers(regions, len(values))
        for player in map(int, np.flatnonzero(counts)):
            x, y = centers_x[player], centers_y[player]
            is_focus = player == focus
            value = focus_value if is_focus else values[player]
            text = format_scaled(value, limit)
            text = f"own {text}" if is_focus else text
            shift = 0.0  # the name above and the value below the center
            if compact:  # a node as in the network plot
                strength = abs(value) / limit
                diameter = 10 + 24 * np.sqrt(min(strength, 1.0))
                shift = diameter / 2 + 7
                ax.scatter(
                    x,
                    y,
                    s=diameter**2,
                    color=[strength_color(value, strength)],
                    edgecolors="black" if is_focus else "white",
                    linewidths=1.5,
                    zorder=6,
                )
            for label, sign, color, weight in (
                (names[player], 1, "black", "bold"),
                (text, -1, _value_color(value), "normal"),
            ):
                ax.annotate(
                    label,
                    (x, y),
                    xytext=(0, sign * shift),
                    textcoords="offset points",
                    ha="center",
                    va="center" if compact else ("bottom" if sign > 0 else "top"),
                    fontsize=8 if compact else 9,
                    fontweight=weight,
                    color=color,
                    zorder=7,
                    bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1.5},
                )
    ax.set_axis_off()
    ax.set_title(heading, loc="left", fontsize=12)
    scale = ScalarMappable(norm=heat.norm, cmap=cmap)  # the colorbar shows the full colors
    colorbar = fig.colorbar(scale, ax=ax, fraction=0.046, pad=0.02)
    colorbar.set_label(colorbar_label, fontsize=11)
    colorbar.ax.tick_params(labelsize=9, length=0)
    colorbar.outline.set_visible(False)


def _draw_lines(
    ax: Axes,
    regions: np.ndarray,
    pairs: dict[tuple[int, ...], float],
    limit: float,
    n_players: int,
) -> None:
    """Draw pairwise interactions as lines between the regions, wider for stronger ones."""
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
            format_scaled(value, limit),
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
    errors: list[float] | None = None,
    unit: str = "regions",
) -> None:
    """Draw the strongest effects of single players and of groups of them as in the bar plot.

    ``errors`` are drawn as error bars, e.g. the spread of the values over several runs. ``unit``
    names the players in the title, e.g. ``"regions"`` or ``"features"``.
    """
    values = list(effects.values())
    positions = range(len(values))
    spread = errors if errors is not None else [0.0] * len(values)
    ends = [0.0, *(v - e for v, e in zip(values, spread, strict=True))]
    ends += [v + e for v, e in zip(values, spread, strict=True)]
    ax.barh(
        positions,
        values,
        height=0.7,
        color=[_value_color(v) for v in values],
        zorder=2,
        xerr=errors,
        error_kw={"ecolor": "#333333", "elinewidth": 1.2, "capsize": 4, "zorder": 3},
    )
    for position, value, error in zip(positions, values, spread, strict=True):
        ax.text(
            value + (error + 0.02 * limit) * (1 if value >= 0 else -1),
            position,
            format_scaled(value, limit),
            ha="left" if value >= 0 else "right",
            va="center",
            fontsize=11,
            color=_value_color(value),
        )
    for position in positions:  # dotted lines between the rows, as in the bar plot
        ax.axhline(position + 0.5, color="#888888", lw=0.5, dashes=(1, 5), zorder=-1)
    ax.set_yticks(
        list(positions), [" x ".join(names[i] for i in key) for key in effects], fontsize=12
    )
    ax.invert_yaxis()
    ax.axvline(0, color="#000000", lw=1, zorder=1)
    low, high = min(ends), max(ends)
    padding = 0.3 * max(high - low, 1e-12)  # room for the labels
    ax.set_xlim(low - (padding if low < 0 else 0.05 * padding), high + padding)
    ax.tick_params("x", labelsize=11)
    ax.yaxis.set_ticks_position("none")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    what = "interaction value" if value_label is None else f"effect on {value_label}"
    positive = "positive" if value_label is None else f"raises {value_label}"
    negative = "negative" if value_label is None else f"lowers {value_label}"
    has_groups = any(len(key) > 1 for key in effects)
    ax.set_xlabel(what, fontsize=12)
    ax.set_title(
        f"Strongest effects ({unit}" + (" and groups A x B)" if has_groups else ")"),
        loc="left",
        fontsize=12,
    )
    handles: list[Any] = [
        Patch(color=RED.hex, label=positive),
        Patch(color=BLUE.hex, label=negative),
    ]
    if errors is not None:
        handles.append(Line2D([], [], color="#333333", marker="|", markersize=8, label="± spread"))
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=len(handles),
        frameon=False,
    )


def _top_effects(
    interaction_values: InteractionValues,
    top_k: int,
    spread: InteractionValues | None = None,
    focus: int | None = None,
) -> tuple[dict[tuple[int, ...], float], list[float] | None]:
    """The ``top_k`` strongest effects (of groups containing ``focus``) and their spread."""
    n_players = interaction_values.n_players
    ranked = sorted(
        (k for k in interaction_values.interaction_lookup if k and (focus is None or focus in k)),
        key=lambda k: -abs(interaction_values[k]),
    )
    effects = {key: float(interaction_values[key]) for key in ranked[:top_k]}
    if spread is None:
        return effects, None
    if spread.n_players != n_players:
        msg = f"spread has {spread.n_players} players, but the explanation has {n_players}."
        raise ValueError(msg)
    return effects, [abs(float(spread[key])) for key in effects]


def effects_plot(
    interaction_values: InteractionValues,
    *,
    feature_names: Sequence[str] | Mapping[int, str] | None = None,
    top_k: int = 10,
    title: str | None = None,
    value_label: str | None = None,
    prediction: Prediction | None = None,
    spread: InteractionValues | None = None,
    show: bool = False,
) -> tuple[Figure, Axes] | None:
    """Plot the strongest effects of features and groups of features, e.g. of a table.

    It is the right half of :func:`image_plot` for players without an image: the ``top_k``
    strongest values as bars, red positive and blue negative, optionally with error bars.

    Args:
        interaction_values: The explanation.
        feature_names: The names of the features (list, array or dict), else the player indices.
        top_k: The number of effects shown. Defaults to ``10``.
        title: A headline; the index and the baseline value are appended.
        value_label: What the values explain, e.g. ``"uncertainty"``, for the axis and legend.
        prediction: The predicted class, shown at the top right: a name or ``(name, probability)``.
        spread: The uncertainty of every value, drawn as error bars.
        show: Whether to show the plot. Defaults to ``False``.

    Returns:
        The figure and the axis if ``show`` is ``False``, otherwise ``None``.

    Raises:
        ValueError: If ``spread`` has other players.

    Example:
        >>> fig, ax = effects_plot(iv, feature_names=X.columns, value_label="uncertainty")
    """
    names = player_names(feature_names, interaction_values.n_players)
    effects, errors = _top_effects(interaction_values, top_k, spread)
    limit = max([*map(abs, effects.values()), 1e-12])
    fig, ax = plt.subplots(figsize=(9, 1.8 + 0.45 * max(len(effects), 1)))
    _draw_effects(ax, effects, names, limit, value_label, errors, unit="features")
    separator = "\n" if prediction is not None else "   |   "  # the prediction is at the top right
    headline = f"{title}{separator}" if title else ""
    fig.suptitle(
        f"{headline}{interaction_values.index}, baseline value: {interaction_values.baseline_value:.4g}",
        x=0.02,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout()
    add_prediction(fig, prediction)
    if not show:
        return fig, ax
    plt.show()
    return None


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
    interactions: int | None = None,
    focus: int | None = None,
    prediction: Prediction | None = None,
    spread: InteractionValues | None = None,
    show: bool = False,
) -> tuple[Figure, tuple[Axes, Axes]] | None:
    """Plot the effects of the regions of an image on the image.

    The players are regions of the image (a grid or e.g. superpixels). The left plot colors every
    region by its first-order value (red positive, blue negative, more intense when stronger) and
    draws the strongest pairwise interactions as lines between the regions; the right plot shows
    the ``top_k`` strongest effects of regions and groups as in the bar plot. Unlike the bar or
    network plot, it shows *where* the effects are; ``focus`` shows the interactions of one region.

    Args:
        interaction_values: The explanation of the regions.
        image: The image ``(height, width[, 3])``, or e.g. a ``PIL`` image.
        grid: The regions are a grid, ``g`` or ``(rows, columns)``, numbered row by row. Default:
            a square grid if ``regions`` is not given.
        regions: Alternatively, the player of every pixel, of the shape of the image.
        feature_names: The names of the regions (list or dict), else the player indices.
        top_k: The number of effects in the bar chart. Defaults to ``8``.
        title: A headline; the index and the baseline value are appended.
        value_label: What the values explain, e.g. ``"uncertainty"``, for the axis and legend.
        interactions: The number of strongest pairwise interactions drawn as lines (with
            ``focus``, of the focused region). ``None``: 3, ``0``: none.
        focus: A region whose interactions are shown: the regions are colored by their interaction
            with it, and the bar chart shows the groups that contain it. Needs order 2.
        prediction: The predicted class, shown at the top right: a name or ``(name, probability)``.
        spread: The uncertainty of every value (e.g. its standard deviation over several runs),
            drawn as error bars: an effect shorter than its error bar may be noise.
        show: Whether to show the plot. Defaults to ``False``.

    Returns:
        A tuple of the figure and the two axes (regions, effects) if ``show`` is ``False``,
        otherwise ``None``.

    Raises:
        ValueError: If the regions do not match the image or the players, ``interactions`` is
            negative, ``focus`` is no player, ``focus`` is given without pairwise interactions,
            or ``spread`` has other players.

    Example:
        >>> iv = explainer.explain(image)  # an explanation with 9 players
        >>> fig, axes = image_plot(iv, image, grid=3, prediction=("crocodile", 0.91))
        >>> fig, axes = image_plot(iv, image, grid=3, interactions=5)  # the 5 strongest pairs
        >>> fig, axes = image_plot(iv, image, grid=3, focus=4)  # what acts together with region 4
        >>> fig, axes = image_plot(mean, image, grid=3, spread=std)  # with error bars
    """
    n_players = interaction_values.n_players
    image = np.asarray(image)
    regions = _get_regions(image, n_players, grid, regions)
    names = player_names(feature_names, n_players)

    if interactions is None:
        interactions = _AUTO_LINES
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

    effects, errors = _top_effects(interaction_values, top_k, spread, focus)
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
    _draw_effects(right, effects, names, limit, value_label, errors)
    headline = f"{title}   |   " if title else ""
    fig.suptitle(
        f"{headline}{interaction_values.index}, baseline value: {interaction_values.baseline_value:.4g}",
        x=0.02,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout()
    add_prediction(fig, prediction)

    if not show:
        return fig, (left, right)
    plt.show()
    return None
