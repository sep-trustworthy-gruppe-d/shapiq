"""This module contains the interaction heatmap plot."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .utils import abbreviate_feature_names, format_value, player_names, strength_color

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from shapiq.interaction_values import InteractionValues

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


def _format(value: float, limit: float) -> str:
    """Round a value to the scale of the plot, so that all labels have the same precision."""
    decimals = max(0, 1 - int(np.floor(np.log10(limit))))
    return format_value(value, f"%+.{decimals}f") if round(value, decimals) else "0"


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

    if annotate is None:
        annotate_cells = (
            strength >= _ANNOTATED_STRENGTH if n_shown <= _MAX_ANNOTATED_PLAYERS else None
        )
    else:
        annotate_cells = np.full(len(values), annotate)
    if annotate_cells is not None:
        for row, col, value, s, show in zip(
            rows[drawn], cols[drawn], values, strength, annotate_cells, strict=True
        ):
            if show:
                ax.text(
                    col,
                    row,
                    _format(value, limit),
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
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markersize=float(np.sqrt(_marker_size(abs(v) / limit, cell))),
            markerfacecolor=strength_color(v, abs(v) / limit),
            markeredgecolor="none",
            label=_format(v, limit),
        )
        for v in (limit, 0.4 * limit, -0.4 * limit, -limit)
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markersize=float(np.sqrt(_marker_size(0.4, cell))),
            markerfacecolor="white",
            markeredgecolor="black",
            label="first order",
        )
    )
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
    value_label: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    show: bool = False,
) -> tuple[Figure, Axes | list[Axes]] | None:
    """Plots all pairwise interactions as a matrix, or compares several explanations.

    Every row and column is a feature. A dot shows the pairwise interaction of two features: red
    for positive and blue for negative values, larger and more opaque for stronger ones, as the
    nodes and edges of the network plot. The outlined dots on the diagonal are the first-order
    values. Like the upset plot, the matrix has a gray background, so that missing and weak
    interactions stay visible as such. Unlike the network plot, it stays readable for many
    features, and with ``sort="cluster"`` features that interact form visible blocks.

    Several explanations of the same features, e.g. the total, aleatoric and epistemic uncertainty
    of one input, or the explanations of several classes or models, are drawn side by side with one
    order of the features and one scale: equal dots are equal values in every panel. This shows at a
    glance which of them carries the interactions, which no other plot does.
    Interactions of more than two features are not shown; see the :func:`~shapiq.plot.upset_plot`
    for them.

    Args:
        interaction_values: An ``InteractionValues`` object, e.g. with ``max_order=2``, or several
            of them to compare: a list, or a dict mapping a name (the panel title) to each. With
            only first-order values, just the diagonal is filled.
        feature_names: The names of the features (list or dict mapping the player to its name).
            If no names are provided, the player indices are used. Defaults to ``None``.
        max_display: The maximum number of features to show: those with the largest sum of
            absolute first-order values and interactions. ``None`` shows all features. Defaults
            to ``20``.
        sort: The order of the features: by their ``"index"``, by their ``"importance"``, or by
            hierarchical clustering of their interactions (``"cluster"``). Defaults to ``"index"``.
        show_main_effects: Whether to show the first-order values on the diagonal. Defaults to
            ``True``.
        triangle: Whether to show every pair once, in the lower triangle. ``False`` shows the
            symmetric matrix, so that a row holds all partners of a feature. Defaults to ``True``.
        share_scale: Whether several explanations share one scale, so that their values compare
            directly (e.g. that the epistemic uncertainty is much smaller than the total one).
            ``False`` gives every explanation its own scale and legend, to see the pattern within
            each of them. Defaults to ``True``.
        annotate: Whether to write the values into the cells. ``None`` writes the values of the
            stronger cells for up to 12 features. Defaults to ``None``.
        abbreviate: Whether to abbreviate the feature names. Defaults to ``False``.
        title: A headline. Defaults to ``None``.
        value_label: What the values explain, e.g. ``"uncertainty"`` or ``"the prediction"``. It
            titles the legend. Defaults to ``None`` (``"interaction value"``).
        ax: An existing axis to draw a single explanation on. Defaults to ``None`` (a new figure).
        figsize: The size of a new figure. Defaults to ``None`` (depending on the number of
            features and explanations).
        show: Whether to show the plot. Defaults to ``False``.

    Returns:
        If ``show`` is ``False``, the figure and the axis of the plot (a list of axes for several
        explanations), otherwise ``None``.

    Raises:
        ValueError: If there are no players or no explanations, the explanations to compare have
            different numbers of players, ``ax`` is given for several explanations, ``sort`` is
            unknown, ``max_display`` is below 1, or there are fewer feature names than players.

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
        width = (size + (0.3 if triangle else 1.8)) * len(panels)
        fig, axes = plt.subplots(1, len(panels), figsize=figsize or (width, size), squeeze=False)
        axes = list(axes[0])
    else:
        fig, axes = cast("Figure", ax.get_figure()), [ax]

    label = "interaction value" if value_label is None else f"effect on {value_label}"
    hidden = f"top {n_shown} of {n_players} features" if n_shown < n_players else ""
    for k, (panel_ax, (name, iv), matrix, limit) in enumerate(
        zip(axes, panels, shown, limits, strict=True)
    ):
        cell = _draw_panel(
            panel_ax, matrix, labels, limit=limit, annotate=annotate, triangle=triangle
        )
        heading = title if single else name
        details = f"{iv.index}, baseline value: {iv.baseline_value:.4g}"
        if single and hidden:
            details += f", {hidden}"
        if heading:
            panel_ax.set_title(heading, loc="left", fontsize=11, fontweight="bold", pad=18)
        panel_ax.text(
            0, 1.01, details, transform=panel_ax.transAxes, fontsize=8, color="gray", va="bottom"
        )
        if not (share_scale and k < len(panels) - 1):  # one legend per scale
            # in the triangle, the empty upper right holds the legend
            _add_legend(panel_ax, limit, cell, label, outside=not triangle)

    if not single:  # one headline over the compared explanations
        headline = "   |   ".join(part for part in (title, hidden) if part)
        if headline:
            fig.suptitle(headline, x=0.02, ha="left", fontsize=12)

    if not show:
        return fig, axes[0] if single else axes
    plt.show()
    return None
