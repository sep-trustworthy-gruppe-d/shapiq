# ruff: noqa: ANN401
"""Maskers define the players of an input and what an absent player means."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from shapiq.plot.image import _grid_regions  # the grid of image_plot, so both agree

if TYPE_CHECKING:
    from collections.abc import Callable

_CHANNELS_NDIM = 3  # images are (C, H, W) or (H, W, C); grayscale (H, W) has one dimension less
_CHANNELS = (1, 3, 4)  # grayscale, RGB, RGBA

__all__ = ["CallableMasker", "FeatureMasker", "ImageMasker", "Masker"]


class Masker(ABC):
    """Turns an input and a coalition (boolean vector of present players) into a model input."""

    empty_ok: bool = True
    """Whether the model accepts an input without any present player. If not, the value of the
    empty coalition is ``0``."""

    @abstractmethod
    def n_players(self, x: Any) -> int:
        """Return the number of players of the input."""

    @abstractmethod
    def mask(self, x: Any, coalition: np.ndarray) -> Any:
        """Return ``x`` with the players that are ``False`` in ``coalition`` removed."""

    def collate(self, items: list[Any]) -> Any:
        """Combine masked inputs into a batch: stack arrays and dicts of arrays, else keep a list."""
        if all(isinstance(i, np.ndarray) for i in items):
            return np.stack(items)
        if all(isinstance(i, dict) for i in items):
            return {key: np.stack([np.asarray(i[key]) for i in items]) for key in items[0]}
        return items


class FeatureMasker(Masker):
    """Tabular rows: absent features take a baseline value (e.g. the feature means)."""

    def __init__(self, baseline: np.ndarray | float = 0.0) -> None:
        """Initialize with a scalar or a vector of shape ``(n_features,)``."""
        self.baseline = np.asarray(baseline, dtype=float)

    def n_players(self, x: np.ndarray) -> int:
        """Every feature is a player."""
        return int(np.asarray(x).size)

    def mask(self, x: np.ndarray, coalition: np.ndarray) -> np.ndarray:
        """Replace the absent features by the baseline."""
        return np.where(coalition, np.asarray(x).reshape(-1), self.baseline)


class ImageMasker(Masker):
    """Images: the players are regions of the image, and absent regions take a baseline.

    The regions are given in one of three ways, as in :func:`~shapiq.plot.image.image_plot` and
    the image games of :mod:`shapiq_games`:

    - ``grid``: a ``rows x columns`` grid over the image, the same for every image size (e.g.
      ``grid=3`` for 9 players). The usual choice.
    - ``patch_size``: square (or ``(height, width)``) patches of a fixed size in pixels, e.g. to
      align the players with the tokens of a vision transformer. The number of players then depends
      on the image size, and the last row and column may be smaller.
    - ``regions``: any partition of the pixels, the player of every pixel, e.g. superpixels.

    The players are numbered row by row from 0. Images are ``(C, H, W)`` as in torch, ``(H, W, C)``
    or grayscale ``(H, W)``; the order of the channels is detected unless ``channels_first`` is set.

    Examples:
        >>> ImageMasker(grid=3)  # 3 x 3 = 9 players
        >>> ImageMasker(grid=(2, 4))  # 2 rows, 4 columns
        >>> ImageMasker(patch_size=64)  # 64 x 64 pixel patches
        >>> ImageMasker(regions=slic(image, n_segments=12, start_label=0))  # superpixels
    """

    def __init__(
        self,
        grid: int | tuple[int, int] | None = None,
        *,
        patch_size: int | tuple[int, int] | None = None,
        regions: np.ndarray | None = None,
        baseline: np.ndarray | float = 0.0,
        channels_first: bool | None = None,
    ) -> None:
        """Initialize the masker.

        Args:
            grid: The number of rows and columns of the grid, an int for a square grid.
            patch_size: Alternatively, the side length of the patches in pixels, or their
                ``(height, width)``.
            regions: Alternatively, an integer array of shape ``(height, width)`` with the player
                ``0, ..., n - 1`` of every pixel.
            baseline: What absent pixels become: a scalar, a value per channel, or an array of the
                shape of the image (e.g. the mean image of some background data). For normalized
                inputs, ``0`` is the mean color of the normalization.
            channels_first: Whether images with channels are ``(C, H, W)``. ``None`` detects it
                from the shape (``(C, H, W)`` if both are possible).

        Raises:
            ValueError: If not exactly one of ``grid``, ``patch_size`` and ``regions`` is given, or
                a size is below 1.
        """
        if sum(option is not None for option in (grid, patch_size, regions)) != 1:
            msg = "Pass exactly one of grid, patch_size and regions."
            raise ValueError(msg)
        self.grid = None if grid is None else _pair(grid, "grid")
        self.patch_size = None if patch_size is None else _pair(patch_size, "patch_size")
        self.regions = None if regions is None else _check_regions(regions)
        self.baseline = np.asarray(baseline, dtype=float)
        self.channels_first = channels_first

    def _is_channels_first(self, x: np.ndarray) -> bool:
        """Whether the channels of the image ``x`` come first."""
        if x.ndim == _CHANNELS_NDIM - 1:
            return False
        if x.ndim != _CHANNELS_NDIM:
            msg = f"An image needs 2 or 3 dimensions, got {x.ndim}."
            raise ValueError(msg)
        if self.channels_first is not None:
            return self.channels_first
        return x.shape[0] in _CHANNELS or x.shape[-1] not in _CHANNELS

    def _height_width(self, x: np.ndarray) -> tuple[int, int]:
        h, w = x.shape[-2:] if self._is_channels_first(x) else x.shape[:2]
        return int(h), int(w)

    def player_regions(self, x: Any) -> np.ndarray:
        """Return the player of every pixel of the image ``x``, of shape ``(height, width)``."""
        h, w = self._height_width(np.asarray(x))
        if self.regions is not None:
            if self.regions.shape != (h, w):
                msg = f"regions have the shape {self.regions.shape}, but the image is {(h, w)}."
                raise ValueError(msg)
            return self.regions
        if self.grid is not None:
            rows, cols = self.grid
            if rows > h or cols > w:
                msg = f"A {rows} x {cols} grid needs an image of at least that many pixels."
                raise ValueError(msg)
            return _grid_regions(h, w, rows, cols)
        ph, pw = cast("tuple[int, int]", self.patch_size)
        cols = -(-w // pw)
        return (np.arange(h) // ph)[:, None] * cols + (np.arange(w) // pw)[None, :]

    def n_players(self, x: Any) -> int:
        """The number of regions."""
        return int(self.player_regions(x).max()) + 1

    def mask(self, x: Any, coalition: np.ndarray) -> np.ndarray:
        """Replace the pixels of absent regions by the baseline."""
        x = np.asarray(x)
        present = np.asarray(coalition, dtype=bool)[self.player_regions(x)]
        if x.ndim == _CHANNELS_NDIM:
            first = self._is_channels_first(x)
            present = present[None] if first else present[..., None]
            baseline = self.baseline
            if baseline.ndim == 1 and first:  # a value per channel
                baseline = baseline[:, None, None]
            return np.where(present, x, baseline)
        return np.where(present, x, self.baseline)


def _pair(value: int | tuple[int, int], name: str) -> tuple[int, int]:
    """Return ``(value, value)`` for an int, else the pair; both at least 1."""
    pair = (value, value) if isinstance(value, int) else tuple(value)
    if len(pair) != 2 or min(pair) < 1:
        msg = f"{name} must be a positive int or a pair of positive ints, got {value!r}."
        raise ValueError(msg)
    return int(pair[0]), int(pair[1])


def _check_regions(regions: np.ndarray) -> np.ndarray:
    """Return the regions as ints after checking that they use every player ``0, ..., n - 1``."""
    regions = np.asarray(regions)
    labels = np.unique(regions)
    if (
        regions.ndim != _CHANNELS_NDIM - 1
        or not np.issubdtype(regions.dtype, np.integer)
        or not np.array_equal(labels, np.arange(len(labels)))
    ):
        msg = "regions must be an int array (height, width) using every player 0, ..., n - 1."
        raise ValueError(msg)
    return regions.astype(int)


class CallableMasker(Masker):
    """Any data (text, graphs, ...): define players and masking with your own functions."""

    def __init__(
        self,
        n_players: int | Callable[[Any], int],
        mask_fn: Callable[[Any, np.ndarray], Any],
        collate_fn: Callable[[list[Any]], Any] | None = None,
        *,
        empty_ok: bool = True,
    ) -> None:
        """Initialize the masker.

        Args:
            n_players: The number of players, or a function of the input returning it.
            mask_fn: ``mask_fn(x, coalition)`` returns the masked input.
            collate_fn: Combines masked inputs into a batch (default: stack arrays, else a list).
            empty_ok: Whether the model accepts an input without any present player.
        """
        self._n_players, self._mask_fn, self._collate_fn = n_players, mask_fn, collate_fn
        self.empty_ok = empty_ok

    def n_players(self, x: Any) -> int:
        """Return the number of players."""
        return int(self._n_players(x) if callable(self._n_players) else self._n_players)

    def mask(self, x: Any, coalition: np.ndarray) -> Any:
        """Apply the mask function."""
        return self._mask_fn(x, coalition)

    def collate(self, items: list[Any]) -> Any:
        """Apply the collate function."""
        return self._collate_fn(items) if self._collate_fn else super().collate(items)
