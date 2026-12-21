# ruff: noqa: ANN401
"""Maskers define the players of an input and what an absent player means."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from shapiq.plot.image import _grid_regions  # the grid of image_plot, so both agree

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["FeatureMasker", "ImageMasker", "Masker", "TokenMasker"]


class Masker(ABC):
    """Turns an input and a coalition (boolean vector of present players) into a model input.

    Subclass it for any other data, e.g. the words of a text.
    """

    @abstractmethod
    def n_players(self, x: Any) -> int:
        """Return the number of players of the input."""

    @abstractmethod
    def mask(self, x: Any, coalition: np.ndarray) -> Any:
        """Return ``x`` with the players that are ``False`` in ``coalition`` removed."""

    def collate(self, items: list[Any]) -> Any:
        """Combine masked inputs (arrays or dicts of arrays) into a batch."""
        if isinstance(items[0], dict):
            return {key: np.stack([item[key] for item in items]) for key in items[0]}
        return np.stack(items)


class FeatureMasker(Masker):
    """Tabular rows: absent features take a baseline value (e.g. the feature means).

    Every feature is a player, or ``groups`` gives the player of every feature, e.g. one player
    for the one-hot columns of a category: ``groups=[0, 1, 1, 1, 2]``.
    """

    def __init__(
        self, baseline: np.ndarray | float = 0.0, groups: Sequence[int] | None = None
    ) -> None:
        """Initialize with a scalar or a vector of shape ``(n_features,)``, and the groups."""
        self.baseline = np.asarray(baseline, dtype=float)
        self.groups = None if groups is None else _check_players(groups, "groups")

    def n_players(self, x: Any) -> int:
        """Every feature, or every group, is a player."""
        return np.size(x) if self.groups is None else int(self.groups.max()) + 1

    def mask(self, x: Any, coalition: np.ndarray) -> np.ndarray:
        """Replace the absent features by the baseline."""
        present = coalition if self.groups is None else coalition[self.groups]
        return np.where(present, np.ravel(x), self.baseline)


class ImageMasker(Masker):
    """Images ``(C, H, W)`` or ``(H, W)``: the players are regions, absent ones take a baseline.

    Examples:
        >>> ImageMasker(grid=3)  # 3 x 3 = 9 players; grid=(2, 4) for 2 rows and 4 columns
        >>> ImageMasker(regions=skimage.segmentation.slic(photo, start_label=0))  # superpixels
        >>> ImageMasker(grid=3, baseline=blurred)  # absent regions show a blurred copy
    """

    def __init__(
        self,
        grid: int | tuple[int, int] | None = None,
        *,
        regions: np.ndarray | None = None,
        baseline: np.ndarray | float = 0.0,
    ) -> None:
        """Initialize the masker.

        Args:
            grid: The rows and columns of a grid (an int for a square one), numbered row by row.
            regions: Alternatively, the player ``0, ..., n - 1`` of every pixel ``(H, W)``.
            baseline: What absent pixels become: a scalar, a value per channel, or an image. ``0``
                is the mean color of normalized inputs.

        Raises:
            ValueError: If not exactly one of ``grid`` and ``regions`` is given.
        """
        if (grid is None) == (regions is None):
            msg = "Pass exactly one of grid and regions."
            raise ValueError(msg)
        self.grid = (grid, grid) if isinstance(grid, int) else grid
        self.regions = None if regions is None else _check_players(regions, "regions")
        self.baseline = np.asarray(baseline, dtype=float)
        if self.baseline.ndim == 1:  # a value per channel
            self.baseline = self.baseline[:, None, None]

    def player_regions(self, x: Any) -> np.ndarray:
        """Return the player of every pixel of the image ``x``, of shape ``(H, W)``."""
        height, width = np.shape(x)[-2:]
        if self.regions is not None:
            if self.regions.shape != (height, width):
                msg = f"regions have the shape {self.regions.shape}, the image {(height, width)}."
                raise ValueError(msg)
            return self.regions
        rows, cols = cast("tuple[int, int]", self.grid)
        if not (1 <= rows <= height and 1 <= cols <= width):
            msg = f"A {rows} x {cols} grid does not fit an image of {height} x {width} pixels."
            raise ValueError(msg)
        return _grid_regions(height, width, rows, cols)

    def n_players(self, x: Any) -> int:
        """The number of regions."""
        return int(self.player_regions(x).max()) + 1

    def mask(self, x: Any, coalition: np.ndarray) -> Any:
        """Replace the pixels of absent regions by the baseline."""
        return np.where(coalition[self.player_regions(x)], x, self.baseline)


class TokenMasker(ImageMasker):
    """Vision transformers: absent regions become the model's mask token instead of gray pixels.

    The players are the regions of an :class:`ImageMasker`, rounded to the tokens (a token belongs
    to the player of its center pixel). The image stays unchanged, and the model hides the tokens
    of absent players: its input is ``{"pixel_values": image, "bool_masked_pos": hidden tokens}``,
    as for the vision transformers of Hugging Face.

    Examples:
        >>> TokenMasker(16, grid=3)  # 3 x 3 groups of tokens, for a ViT with 16 x 16 patches
    """

    def __init__(
        self,
        token_size: int,
        grid: int | tuple[int, int] | None = None,
        *,
        regions: np.ndarray | None = None,
    ) -> None:
        """Initialize with the side length of a token in pixels, and a grid or the regions."""
        super().__init__(grid, regions=regions)
        self.token_size = token_size

    def token_players(self, x: Any) -> np.ndarray:
        """Return the player of every token, ``(token rows, token columns)``."""
        size = self.token_size
        height, width = np.shape(x)[-2:]
        if height % size or width % size:
            msg = f"The image of {height} x {width} pixels does not split into tokens of {size}."
            raise ValueError(msg)
        return super().player_regions(x)[size // 2 :: size, size // 2 :: size]

    def player_regions(self, x: Any) -> np.ndarray:
        """Return the player of every pixel: the player of its token."""
        return self.token_players(x).repeat(self.token_size, 0).repeat(self.token_size, 1)

    def n_players(self, x: Any) -> int:
        """The number of regions; each needs a token."""
        n_regions = int(super().player_regions(x).max()) + 1
        if len(np.unique(self.token_players(x))) != n_regions:
            msg = "Every region needs the center of at least one token; use larger regions."
            raise ValueError(msg)
        return n_regions

    def mask(self, x: Any, coalition: np.ndarray) -> dict[str, np.ndarray]:
        """Return the unchanged image and the mask of the tokens of absent players."""
        hidden = ~coalition[self.token_players(x)]
        return {"pixel_values": np.asarray(x), "bool_masked_pos": hidden.ravel()}


def _check_players(players: Any, name: str) -> np.ndarray:
    """Return the players as an array after checking that they are ``0, ..., n - 1``."""
    players = np.asarray(players)
    labels = np.unique(players)
    if players.dtype.kind not in "iu" or not np.array_equal(labels, np.arange(len(labels))):
        msg = f"{name} must be integers that use every player 0, ..., n - 1."
        raise ValueError(msg)
    return players
