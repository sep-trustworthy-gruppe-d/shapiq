"""This module contains the interaction heatmap plot."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .utils import (
    abbreviate_feature_names,
    add_prediction,
    format_scaled,
    player_names,
    strength_color,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from shapiq.interaction_values import InteractionValues

    from .utils import Prediction

__all__ = ["heatmap_plot"]

_MAX_ANNOTATED_PLAYERS = 12  # values are written into the cells while they stay readable
_ANNOTATED_STRENGTH = 0.4  # with automatic annotation, the values of the dots they fit into
_MAX_UPRIGHT_LABEL = 4  # longer names on the x-axis are rotated
_PAIR = 2
_BACKGROUND = "lightgray"  # the empty matrix, as in the upset plot


def _interaction_matrix(interaction_values: InteractionValues) -> np.ndarray:
    """Return the first-order values on the diagonal and the pairwise interactions elsewhere."""
    n_players = interaction_values.n_players
    matrix = np.zeros((n_players, n_players))
    for interaction, value in interaction_values.interactions.items():
        if len(interaction) == 1:
            matrix[interaction[0], interaction[0]] = value
        elif len(interaction) == _PAIR:
            i, j = interaction
            matrix[i, j] = matrix[j, i] = value
    return matrix


def _player_order(
    matrix: np.ndarray,
    sort: Literal["index", "importance", "cluster"],
    max_display: int | None,
) -> np.ndarray:
    """Return the players to show, the most important ones if not all fit, in the chosen order.

    ``matrix`` may hold several explanations side by side (``(n_players, k * n_players)``); the
    order then fits all of them.
    """
    if sort not in ("index", "importance", "cluster"):
        msg = f"sort must be 'index', 'importance' or 'cluster', got {sort!r}."
        raise ValueError(msg)
    importance = np.abs(matrix).sum(axis=1)
    players = np.arange(len(matrix))
    if max_display is not None and max_display < len(players):
        players = np.sort(np.argsort(-importance, kind="stable")[:max_display])
    if sort == "importance":
        return players[np.argsort(-importance[players], kind="stable")]
    if sort == "cluster" and len(players) > _PAIR:
        from scipy.cluster.hierarchy import leaves_list, linkage

        # players with similar interaction profiles end up next to each other
        profiles = matrix[players]
        return players[leaves_list(linkage(profiles, method="average"))]
    return players


def _as_panels(
    interaction_values: InteractionValues
    | Sequence[InteractionValues]
    | Mapping[str, InteractionValues],
) -> list[tuple[str | None, InteractionValues]]:
    """Return the explanations to draw, each with its panel title (``None`` for a single one)."""
    panels: list[tuple[str | None, InteractionValues]]
    if isinstance(interaction_values, Mapping):
        named = cast("Mapping[str, InteractionValues]", interaction_values)
        panels = [(str(name), iv) for name, iv in named.items()]
    elif isinstance(interaction_values, list | tuple):
        panels = [(None, iv) for iv in cast("Sequence[InteractionValues]", interaction_values)]
    else:
        return [(None, cast("InteractionValues", interaction_values))]
    if not panels:
        msg = "There are no interaction values to plot."
        raise ValueError(msg)
    if len({iv.n_players for _, iv in panels}) > 1:
        msg = "All interaction values to compare need the same number of players."
        raise ValueError(msg)
    return panels


def _add_feature_images(ax: Axes, images: Sequence[np.ndarray], cell: float) -> None:
    """Show a small image of every feature next to its name, below and left of the matrix."""
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    fig = cast("Figure", ax.get_figure())
    fig.canvas.draw()  # the size of the names is known after drawing
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    points = 72 / fig.dpi

    def extent(labels: Sequence[Any], side: int) -> float:
        sizes = [label.get_window_extent(renderer).size[side] for label in labels]
        return max(sizes, default=0.0) * points + 6

    below = extent(ax.get_xticklabels(), 1)
    left = extent(ax.get_yticklabels(), 0)
    n_shown = len(images)
    for position, image in enumerate(images):
        zoom = 0.8 * cell / max(image.shape[:2])
        for xy, offset, alignment in (
            ((position, n_shown - 0.5), (0, -below), (0.5, 1.0)),  # below the name of the column
            ((-0.5, position), (-left, 0), (1.0, 0.5)),  # left of the name of the row
        ):
            ax.add_artist(
                AnnotationBbox(
                    OffsetImage(image, zoom=zoom),
                    xy,
                    xybox=offset,
                    xycoords="data",
                    boxcoords="offset points",
                    box_alignment=alignment,
                    frameon=False,
                    annotation_clip=False,
                )
            )


def _cell_points(ax: Axes, n_cells: int) -> float:
    """The side length of a cell of the matrix in points."""
    fig = cast("Figure", ax.get_figure())
    box = ax.get_window_extent()
    return min(box.width, box.height) / max(n_cells, 1) * 72 / fig.dpi


def _marker_size(strength: np.ndarray | float, cell: float) -> np.ndarray | float:
    """The marker area (in points squared) of a value: the area grows with the value."""
    return (0.92 * cell) ** 2 * np.asarray(strength)


def _draw_panel(
    ax: Axes,
    shown: np.ndarray,
    labels: Sequence[str],
    *,
    limit: float,
    annotate: bool | None,
    triangle: bool,
) -> float:
    """Draw one matrix of dots; return the side length of a cell in points (for the legend)."""
    n_shown = len(labels)
    ax.set_xlim(-0.5, n_shown - 0.5)
    ax.set_ylim(n_shown - 0.5, -0.5)
    ax.set_aspect("equal")
    cell = _cell_points(ax, n_shown)

    rows, cols = np.indices((n_shown, n_shown))
    cells = cols <= rows if triangle else np.ones_like(rows, dtype=bool)
    for row in range(0, n_shown, 2):  # background shading, as in the upset plot
        ax.axhspan(row - 0.5, row + 0.5, color=_BACKGROUND, alpha=0.25, zorder=0, lw=0)
    ax.scatter(cols[cells], rows[cells], s=(0.16 * cell) ** 2, c=_BACKGROUND, zorder=1, lw=0)

    drawn = cells & ~np.isnan(shown)
    values = shown[drawn]
    strength = np.abs(values) / limit
    colors = [strength_color(v, s) for v, s in zip(values, strength, strict=True)]
    diagonal = rows[drawn] == cols[drawn]  # the first-order values are outlined
    ax.scatter(
        cols[drawn],
        rows[drawn],
        s=_marker_size(strength, cell),
        c=colors,
        edgecolors=["black" if d else "none" for d in diagonal],
        linewidths=1.2,
        zorder=2,
    )

    if annotate is None:  # the stronger cells, while the values stay readable
        shown_text = (strength >= _ANNOTATED_STRENGTH) & (n_shown <= _MAX_ANNOTATED_PLAYERS)
    else:
        shown_text = np.full(len(values), annotate)
    for row, col, value, s in zip(
        rows[drawn][shown_text],
        cols[drawn][shown_text],
        values[shown_text],
        strength[shown_text],
        strict=True,
    ):
        ax.text(
            col,
            row,
            format_scaled(value, limit),
            ha="center",
            va="center",
            fontsize=7.5,
            color="white" if s > 0.5 else "#333333",
            zorder=3,
        )

    rotate = max((len(label) for label in labels), default=0) > _MAX_UPRIGHT_LABEL
    ax.set_xticks(
        range(n_shown), labels, rotation=45 if rotate else 0, ha="right" if rotate else "center"
    )
    ax.set_yticks(range(n_shown), labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return cell


def _add_legend(ax: Axes, limit: float, cell: float, label: str, *, outside: bool) -> None:
    """Add a legend in the style of the SI graph plot, with the values of the scale."""

    def dot(strength: float, face: str | tuple[float, ...], edge: str, text: str) -> Line2D:
        size = float(np.sqrt(_marker_size(strength, cell)))
        return Line2D([], [], marker="o", linestyle="None", markersize=size, label=text,
                      markerfacecolor=face, markeredgecolor=edge)  # fmt: skip

    handles = [
        dot(abs(v) / limit, strength_color(v, abs(v) / limit), "none", format_scaled(v, limit))
        for v in (limit, 0.4 * limit, -0.4 * limit, -limit)
    ]
    handles.append(dot(0.4, "white", "black", "first order"))
    ax.legend(
        handles=handles,
        title=label,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0) if outside else (0.62, 1.0),
        frameon=False,
        fontsize=8,
        title_fontsize=9,
        labelspacing=max(1.0, 0.045 * cell),
        handletextpad=max(0.8, 0.035 * cell),
        borderaxespad=0.0,
    )


def heatmap_plot(
    interaction_values: InteractionValues
    | Sequence[InteractionValues]
    | Mapping[str, InteractionValues],
    *,
    feature_names: Sequence[str] | Mapping[int, str] | None = None,
    max_display: int | None = 20,
    sort: Literal["index", "importance", "cluster"] = "index",
    show_main_effects: bool = True,
    triangle: bool = True,
    share_scale: bool = True,
    annotate: bool | None = None,
    abbreviate: bool = False,
    title: str | None = None,
    value_label: str | Mapping[str, str] | None = None,
    feature_images: Sequence[Any] | None = None,
    prediction: Prediction | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    show: bool = False,
) -> tuple[Figure, Axes | list[Axes]] | None:
    """Plots all pairwise interactions as a matrix, or compares several explanations.

    A dot shows the interaction of two features: red for positive and blue for negative values,
    larger and more intense for stronger ones, as in the network plot; the outlined dots on the
    diagonal are the first-order values. Unlike the network plot it stays readable for many
    features, and ``sort="cluster"`` groups features that interact. Several explanations of the
    same features (e.g. total, aleatoric and epistemic uncertainty) are drawn side by side with one
    order and one scale. Higher orders are not shown; see :func:`~shapiq.plot.upset_plot`.

    Args:
        interaction_values: An ``InteractionValues`` object (e.g. ``max_order=2``), or several to
            compare: a list, or a dict mapping the panel titles to them.
        feature_names: The names of the features (list or dict), else the player indices.
        max_display: The most features to show, the most important ones; ``None`` shows all.
        sort: The order of the features: ``"index"``, ``"importance"``, or ``"cluster"``.
        show_main_effects: Whether to show the first-order values on the diagonal.
        triangle: Whether to show every pair once, in the lower triangle, or the full matrix.
        share_scale: Whether several explanations share one scale, or each has its own.
        annotate: Whether to write the values into the cells. ``None``: the stronger cells, for
            up to 12 features.
        abbreviate: Whether to abbreviate the feature names.
        title: A headline.
        value_label: What the values explain, e.g. ``"uncertainty"``, for the legend; a dict maps
            the panel names to their labels.
        feature_images: An image per player (array or ``PIL`` image), shown next to its name.
        prediction: The predicted class, shown at the top right: a name or ``(name, probability)``.
        ax: An existing axis to draw a single explanation on.
        figsize: The size of a new figure (default: from the number of features and panels).
        show: Whether to show the plot.

    Returns:
        If ``show`` is ``False``, the figure and the axis of the plot (a list of axes for several
        explanations), otherwise ``None``.

    Raises:
        ValueError: If the explanations are empty or do not match, ``ax`` is given for several,
            ``sort`` is unknown, ``max_display`` is below 1, or names or images are missing.

    Example:
        >>> iv = explainer.explain(x)  # e.g. index="k-SII", max_order=2
        >>> fig, ax = heatmap_plot(iv, sort="cluster")
        >>> iv.plot_heatmap(feature_names=names)  # the same from the interaction values
        >>> heatmap_plot({"total": iv_total, "aleatoric": iv_ale, "epistemic": iv_epi})
    """
    panels = _as_panels(interaction_values)
    n_players = panels[0][1].n_players
    if n_players < 1:
        msg = "The interaction values have no players to plot."
        raise ValueError(msg)
    if max_display is not None and max_display < 1:
        msg = f"max_display must be at least 1 or None, got {max_display}."
        raise ValueError(msg)
    if ax is not None and len(panels) > 1:
        msg = "ax draws a single explanation; several explanations get a figure of their own."
        raise ValueError(msg)

    matrices = [_interaction_matrix(iv) for _, iv in panels]
    players = _player_order(np.hstack(matrices), sort, max_display)
    shown = [m[np.ix_(players, players)] for m in matrices]
    if not show_main_effects:
        for m in shown:
            np.fill_diagonal(m, np.nan)

    names = player_names(feature_names, n_players)
    images: list[np.ndarray] | None = None
    if feature_images is not None:
        images = [np.asarray(image) for image in feature_images]
        if len(images) < n_players:
            msg = f"There are {n_players} players, but only {len(images)} feature images."
            raise ValueError(msg)
    labels = [names[p] for p in players]
    if abbreviate:
        labels = abbreviate_feature_names(labels)
    n_shown = len(players)

    def scale(*matrices: np.ndarray) -> float:
        values = np.concatenate([m[~np.isnan(m)] for m in matrices])
        return max(float(np.abs(values).max()) if values.size else 0.0, 1e-12)

    shared = scale(*shown)
    limits = [shared if share_scale else scale(m) for m in shown]
    single = len(panels) == 1

    if ax is None:
        size = min(max(3.5, 0.5 * n_shown + 1.5), 11.0)
        names_width = 0.075 * max(map(len, labels), default=0)  # the names beside the rows
        width = (size + (0.3 if triangle else 1.8) + names_width) * len(panels)
        fig, axes = plt.subplots(
            1,
            len(panels),
            figsize=figsize or (width, size),
            squeeze=False,
            gridspec_kw={"wspace": max(0.2, (names_width + 0.4) / size)},
        )
        axes = list(axes[0])
    else:
        fig, axes = cast("Figure", ax.get_figure()), [ax]

    def label_of(name: str | None) -> str:
        what = value_label.get(str(name)) if isinstance(value_label, Mapping) else value_label
        return "interaction value" if what is None else f"effect on {what}"

    hidden = f"top {n_shown} of {n_players} features" if n_shown < n_players else ""
    for k, (panel_ax, (name, iv), matrix, limit) in enumerate(
        zip(axes, panels, shown, limits, strict=True)
    ):
        cell = _draw_panel(
            panel_ax, matrix, labels, limit=limit, annotate=annotate, triangle=triangle
        )
        heading = title if single else name
        strongest = float(np.nanmax(np.abs(matrix))) if np.isfinite(matrix).any() else 0.0
        details = (
            f"{iv.index}, baseline value: {iv.baseline_value:.4g}, "
            f"strongest: \u00b1{format_scaled(strongest, limit).lstrip('+')}"
        )
        if single and hidden:
            details += f", {hidden}"
        if images is not None:
            _add_feature_images(panel_ax, [images[p] for p in players], cell)
        if heading:
            panel_ax.set_title(heading, loc="left", fontsize=11, fontweight="bold", pad=18)
        panel_ax.text(
            0, 1.01, details, transform=panel_ax.transAxes, fontsize=8, color="gray", va="bottom"
        )
        if not (share_scale and k < len(panels) - 1):  # one legend per scale
            # in the triangle, the empty upper right holds the legend
            _add_legend(panel_ax, limit, cell, label_of(name), outside=not triangle)

    if not single:  # one headline over the compared explanations
        headline = "   |   ".join(part for part in (title, hidden) if part)
        if headline:
            fig.suptitle(headline, x=0.02, ha="left", fontsize=12)
    add_prediction(fig, prediction)

    if not show:
        return fig, axes[0] if single else axes
    plt.show()
    return None
