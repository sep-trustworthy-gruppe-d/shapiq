"""This module contains the interaction heatmap plot."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from ._config import BLUE, NEUTRAL, RED
from .utils import abbreviate_feature_names, format_value, player_names

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from shapiq.interaction_values import InteractionValues

__all__ = ["heatmap_plot"]

_MAX_ANNOTATED_PLAYERS = 12  # values are written into the cells while they stay readable
_PAIR = 2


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
    """Return the players to show, the most important ones if not all fit, in the chosen order."""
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
        profiles = matrix[np.ix_(players, players)]
        return players[leaves_list(linkage(profiles, method="average"))]
    return players


def heatmap_plot(
    interaction_values: InteractionValues,
    *,
    feature_names: Sequence[str] | Mapping[int, str] | None = None,
    max_display: int | None = 20,
    sort: Literal["index", "importance", "cluster"] = "index",
    show_main_effects: bool = True,
    annotate: bool | None = None,
    abbreviate: bool = False,
    title: str | None = None,
    value_label: str | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    show: bool = False,
) -> tuple[Figure, Axes] | None:
    """Plots the pairwise interactions of all features as a heatmap.

    Every row and column is a feature. The cell of two features shows their pairwise interaction,
    red for positive and blue for negative values, and the outlined diagonal shows the
    first-order value of every feature. Unlike the network plot, the matrix stays readable for
    many features, and with ``sort="cluster"`` features that interact form visible blocks.
    Interactions of more than two features are not shown; see the
    :func:`~shapiq.plot.upset_plot` for them.

    Args:
        interaction_values: The interaction values as an ``InteractionValues`` object, e.g. with
            ``max_order=2``. With only first-order values, just the diagonal is filled.
        feature_names: The names of the features (list or dict mapping the player to its name).
            If no names are provided, the player indices are used. Defaults to ``None``.
        max_display: The maximum number of features to show: those with the largest sum of
            absolute first-order values and interactions. ``None`` shows all features. Defaults
            to ``20``.
        sort: The order of the features: by their ``"index"``, by their ``"importance"``, or by
            hierarchical clustering of their interactions (``"cluster"``). Defaults to ``"index"``.
        show_main_effects: Whether to show the first-order values on the diagonal. Defaults to
            ``True``.
        annotate: Whether to write the values into the cells. ``None`` writes them for up to 12
            features. Defaults to ``None``.
        abbreviate: Whether to abbreviate the feature names. Defaults to ``False``.
        title: A headline. The index and the baseline value are appended. Defaults to ``None``.
        value_label: What the values explain, e.g. ``"uncertainty"`` or ``"the prediction"``. It
            labels the colorbar. Defaults to ``None`` (``"interaction value"``).
        ax: An existing axis to draw on, e.g. to put several heatmaps side by side. Defaults to
            ``None`` (a new figure).
        figsize: The size of a new figure. Defaults to ``None`` (depending on the number of
            features).
        show: Whether to show the plot. Defaults to ``False``.

    Returns:
        If ``show`` is ``False``, the figure and the axis of the plot, otherwise ``None``.

    Raises:
        ValueError: If the interaction values have no players, ``sort`` is unknown,
            ``max_display`` is below 1, or there are fewer feature names than players.

    Example:
        >>> iv = explainer.explain(x)  # e.g. index="k-SII", max_order=2
        >>> fig, ax = heatmap_plot(iv, sort="cluster")
        >>> iv.plot_heatmap(feature_names=names)  # the same from the interaction values
    """
    n_players = interaction_values.n_players
    if n_players < 1:
        msg = "The interaction values have no players to plot."
        raise ValueError(msg)
    if max_display is not None and max_display < 1:
        msg = f"max_display must be at least 1 or None, got {max_display}."
        raise ValueError(msg)
    matrix = _interaction_matrix(interaction_values)
    players = _player_order(matrix, sort, max_display)
    shown = matrix[np.ix_(players, players)]
    if not show_main_effects:
        np.fill_diagonal(shown, np.nan)

    names = player_names(feature_names, n_players)
    labels = [names[p] for p in players]
    if abbreviate:
        labels = abbreviate_feature_names(labels)

    n_shown = len(players)
    if ax is None:
        size = min(max(4.0, 0.45 * n_shown + 2.5), 14.0)
        fig, ax = plt.subplots(figsize=figsize or (size + 1.2, size))
    else:
        fig = cast("Figure", ax.get_figure())
    limit = max(float(np.nanmax(np.abs(shown))) if not np.all(np.isnan(shown)) else 0.0, 1e-12)
    cmap = LinearSegmentedColormap.from_list(
        "heatmap_plot", [BLUE.hex, NEUTRAL.hex, RED.hex]
    ).with_extremes(bad="#f2f2f2")  # the hidden diagonal
    heat = ax.imshow(shown, cmap=cmap, vmin=-limit, vmax=limit)

    if show_main_effects:  # outline the first-order values
        for k in range(n_shown):
            ax.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec="#333333", lw=1.2))
    if annotate is None:
        annotate = n_shown <= _MAX_ANNOTATED_PLAYERS
    if annotate:
        for row in range(n_shown):
            for col in range(n_shown):
                value = shown[row, col]
                if np.isnan(value):
                    continue
                strong = abs(value) > 0.6 * limit
                ax.text(
                    col,
                    row,
                    format_value(value, "%.2g"),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if strong else "black",
                )

    ax.set_xticks(range(n_shown), labels, rotation=90)
    ax.set_yticks(range(n_shown), labels)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(n_shown + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_shown + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(heat, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label("interaction value" if value_label is None else f"effect on {value_label}")

    headline = f"{title}   |   " if title else ""
    hidden = f", top {n_shown} of {n_players}" if n_shown < n_players else ""
    ax.set_title(
        f"{headline}{interaction_values.index}, baseline value: "
        f"{interaction_values.baseline_value:.4g}{hidden}",
        loc="left",
        fontsize=10,
    )

    if not show:
        return fig, ax
    plt.show()
    return None
