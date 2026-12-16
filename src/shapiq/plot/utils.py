"""This utility module contains helper functions for plotting."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from shapiq.interaction_values import InteractionValues, InteractionValuesBatch

from ._config import LINES

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from PIL.Image import Image

_MAX_CLASS_NAME = 40  # longer class names are cut, so that the badge fits

__all__ = [
    "abbreviate_feature_names",
    "add_image_in_center",
    "add_prediction",
    "format_labels",
    "format_scaled",
    "format_value",
    "free_figure",
]


def format_value(
    s: float | str,
    format_str: str = "%.2f",
) -> str:
    """Strips trailing zeros and uses a unicode minus sign.

    Args:
        s: The value to be formatted.
        format_str: The format string to be used. Defaults to "%.2f".

    Returns:
        str: The formatted value.

    Examples:
        >>> format_value(1.0)
        "1"
        >>> format_value(1.234)
        "1.23"

    """
    if not issubclass(type(s), str):
        s = format_str % s
    s = str(s)
    if "." in s and "e" not in s.lower():  # only zeros after the decimal point, e.g. not in "10"
        s = re.sub(r"\.?0+$", "", s)
    if s.startswith("-"):
        s = "\u2212" + s[1:]
    return s


def format_labels(
    feature_mapping: dict[int, str],
    feature_tuple: tuple[int, ...],
) -> str:
    """Formats the feature labels for the plots.

    Args:
        feature_mapping: A dictionary mapping feature indices to feature names.
        feature_tuple: The feature tuple to be formatted.

    Returns:
        str: The formatted feature tuple.

    Example:
        >>> feature_mapping = {0: "A", 1: "B", 2: "C"}
        >>> format_labels(feature_mapping, (0, 1))
        "A x B"
        >>> format_labels(feature_mapping, (0,))
        "A"
        >>> format_labels(feature_mapping, ())
        "Base Value"

    """
    if len(feature_tuple) == 0:
        return "Base Value"
    if len(feature_tuple) == 1:
        return str(feature_mapping[feature_tuple[0]])
    return " x ".join([str(feature_mapping[f]) for f in feature_tuple])


def strength_color(
    value: float, strength: float, *, min_weight: float = 0.2
) -> tuple[float, float, float, float]:
    """Red for positive and blue for negative values, paler for weaker ones, as in the network plot.

    The color is mixed with white instead of made transparent, so that it stays opaque on any
    background.

    Args:
        value: The value; its sign chooses the color.
        strength: The size of the value relative to the largest one, from 0 to 1.
        min_weight: How much color the weakest values keep. Defaults to ``0.2``.

    Returns:
        The RGBA color.
    """
    from matplotlib.colors import to_rgba

    from ._config import BLUE, RED

    weight = min_weight + (1 - min_weight) * min(max(strength, 0.0), 1.0)
    base = np.array(to_rgba(RED.hex if value >= 0 else BLUE.hex))[:3]
    r, g, b = weight * base + (1 - weight)
    return float(r), float(g), float(b), 1.0


def format_scaled(value: float, limit: float) -> str:
    """Round a value to the scale of a plot, so that all its labels have the same precision.

    Args:
        value: The value to format.
        limit: The largest absolute value of the plot; two significant digits of it are kept.

    Returns:
        The value with a sign and a unicode minus, e.g. ``"+0.64"``, or ``"0"``.
    """
    limit = max(abs(limit), 1e-12)
    decimals = max(0, 1 - int(np.floor(np.log10(limit))))
    return format_value(value, f"%+.{decimals}f") if round(value, decimals) else "0"


Prediction = str | tuple[str, float]


def add_prediction(fig: Figure, prediction: Prediction | None) -> None:
    """Show the predicted class (and its probability) at the top right of a figure.

    Args:
        fig: The figure.
        prediction: The name of the class, or the name and its probability. ``None`` shows
            nothing.
    """
    if prediction is None:
        return
    name, probability = (prediction, None) if isinstance(prediction, str) else prediction
    name = str(name)
    if len(name) > _MAX_CLASS_NAME:
        name = name[: _MAX_CLASS_NAME - 1] + "\u2026"
    text = f"predicted class: {name}"
    if probability is not None:
        text += f"  ({float(probability):.1%})"
    fig.text(
        0.985,
        0.985,
        text,
        ha="right",
        va="top",
        fontsize=11,
        fontweight="bold",
        color="#333333",
        bbox={"boxstyle": "round,pad=0.4", "fc": "#f5f5f5", "ec": LINES.hex},
        gid="prediction",
    )


def free_figure() -> None:
    """Start a new figure if the current one already holds a plot, so it is not drawn over."""
    if plt.get_fignums() and plt.gcf().axes:
        plt.figure()


def player_names(
    feature_names: Sequence[object] | Mapping[int, object] | None, n_players: int
) -> list[str]:
    """Return a name for every player: the given ones, else the player index.

    Args:
        feature_names: A name per player (list or array), names of some players (dict mapping the
            player to its name), or ``None``.
        n_players: The number of players.

    Returns:
        The ``n_players`` names as strings.

    Raises:
        ValueError: If a list has fewer names than players.
    """
    names = [str(i) for i in range(n_players)]
    if feature_names is None:
        return names
    if hasattr(feature_names, "items"):  # a mapping of some players to their names
        for player, name in cast("Mapping[int, object]", feature_names).items():
            names[int(player)] = str(name)
        return names
    given = [str(name) for name in cast("Sequence[object]", feature_names)]
    if len(given) < n_players:
        msg = f"There are {n_players} players, but only {len(given)} feature names."
        raise ValueError(msg)
    return given


def abbreviate_feature_names(feature_names: Iterable[str]) -> list[str]:
    """A rudimentary function to abbreviate feature names for plotting.

    Args:
        feature_names: The feature names to be abbreviated.

    Returns:
        list[str]: The abbreviated feature names.

    """
    abbreviated_names = []
    for _name in feature_names:
        name = str(_name)
        name = name.strip()
        capital_letters = sum(1 for c in name if c.isupper())
        seperator_chars = (" ", "_", "-", ".")
        is_seperator_in_name = any(c in seperator_chars for c in name[:-1])
        if is_seperator_in_name:
            for seperator in seperator_chars:
                name = name.replace(seperator, ".")
            name_parts = name.split(".")
            new_name = ""
            for part in name_parts:
                if part:
                    new_name += part[0].upper()
            abbreviated_names.append(new_name)
        elif capital_letters > 1:
            new_name = "".join([c for c in name if c.isupper()])
            abbreviated_names.append(new_name[0:3])
        else:
            abbreviated_names.append(name.strip()[0:3] + ".")
    return abbreviated_names


def add_image_in_center(
    axis: Axes,
    image: Image | np.ndarray,
    size: float = 0.4,
    n_features: int | None = None,
) -> None:
    """Adds an image in the center of the plot.

    Args:
        axis: The matplotlib axis to add the image to.

        image: The image to be added.

        size: The size of the image in the plot. Defaults to ``0.4``.

        n_features: The number of features in the plot. If provided, the image is divided into a
            grid containing n_features patches. Defaults to ``None``.
    """
    from PIL import Image

    # add the image in the center of the plot
    image_to_plot = Image.fromarray(np.asarray(deepcopy(image)))
    axis.imshow(image_to_plot, extent=(-size, size, -size, size), zorder=1e10)

    if n_features is None:
        return

    # add grid lines
    x = np.linspace(-size, size, int(math.sqrt(n_features) + 1))
    y = np.linspace(-size, size, int(math.sqrt(n_features) + 1))
    axis.vlines(
        x=x, ymin=-size, ymax=size, colors="white", linewidths=2, linestyles="solid", zorder=2e10
    )
    axis.hlines(
        y=y, xmin=-size, xmax=size, colors="white", linewidths=2, linestyles="solid", zorder=2e10
    )


def _as_batch(
    interaction_values: InteractionValuesBatch | Sequence[InteractionValues],
) -> InteractionValuesBatch:
    """Returns the explanations of multiple samples as an ``InteractionValuesBatch``.

    Args:
        interaction_values: An :class:`~shapiq.InteractionValuesBatch` (returned as is) or a
            sequence of :class:`~shapiq.InteractionValues`, one per sample.

    Returns:
        The explanations as a batch.

    Raises:
        TypeError: If ``interaction_values`` is neither a batch nor a sequence of
            ``InteractionValues``.
        ValueError: If ``interaction_values`` is empty.
    """
    if isinstance(interaction_values, Sequence) and len(interaction_values) == 0:
        error_message = "interaction_values_list must not be empty."
        raise ValueError(error_message)
    if isinstance(interaction_values, InteractionValuesBatch):
        return interaction_values
    if not isinstance(interaction_values, Sequence) or not all(
        isinstance(iv, InteractionValues) for iv in interaction_values
    ):
        error_message = (
            "interaction_values_list must be an InteractionValuesBatch or a list of "
            f"InteractionValues. Got: {type(interaction_values).__name__}."
        )
        raise TypeError(error_message)
    return InteractionValuesBatch.from_interaction_values(interaction_values)
