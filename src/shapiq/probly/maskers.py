# ruff: noqa: ANN401
"""Maskers define the players of an input and what an absent player means."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from shapiq.plot.image import _grid_regions  # the grid of image_plot, so both agree

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_CHANNELS_NDIM = 3  # images are (C, H, W) or (H, W, C); grayscale (H, W) has one dimension less
_CHANNELS = (1, 3, 4)  # grayscale, RGB, RGBA
_BLUR = 1 / 20  # the blur of baseline="blur": a Gaussian of this share of the image size
_SLIC_RETRIES = 20  # SLIC may find fewer superpixels than asked for: then ask for more

__all__ = ["CallableMasker", "FeatureMasker", "ImageMasker", "Masker", "TokenMasker"]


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
    """Tabular rows: absent features take a baseline value (e.g. the feature means).

    Every feature is a player, or ``groups`` gives the player of every feature, e.g. one player
    for the one-hot columns of a category: ``groups=[0, 1, 1, 1, 2]``.
    """

    def __init__(
        self, baseline: np.ndarray | float = 0.0, groups: Sequence[int] | None = None
    ) -> None:
        """Initialize with a scalar or a vector of shape ``(n_features,)``, and the groups."""
        self.baseline = np.asarray(baseline, dtype=float)
        self.groups = (
            None if groups is None else _check_regions(np.asarray(groups), "groups", ndim=1)
        )

    def n_players(self, x: np.ndarray) -> int:
        """Every feature, or every group, is a player."""
        if self.groups is None:
            return int(np.asarray(x).size)
        return int(self.groups.max()) + 1

    def mask(self, x: np.ndarray, coalition: np.ndarray) -> np.ndarray:
        """Replace the absent features by the baseline."""
        present = coalition if self.groups is None else coalition[self.groups]
        return np.where(present, np.asarray(x).reshape(-1), self.baseline)


class ImageMasker(Masker):
    """Images: the players are regions of the image, and absent regions take a baseline.

    The regions are a ``grid`` (the same for every image size, numbered row by row), patches of a
    ``patch_size`` in pixels, any ``regions`` (the player of every pixel), or ``superpixels`` of
    every explained image (SLIC, needs scikit-image). Images are ``(C, H, W)``, ``(H, W, C)`` or
    ``(H, W)``; the order of the channels is detected unless ``channels_first`` is set. Absent
    regions take a constant ``baseline``, or with ``baseline="blur"`` a blurred copy of the image.

    Examples:
        >>> ImageMasker(grid=3)  # 3 x 3 = 9 players; grid=(2, 4) for 2 rows and 4 columns
        >>> ImageMasker(superpixels=12, baseline="blur")  # superpixels, absent ones blurred
    """

    def __init__(
        self,
        grid: int | tuple[int, int] | None = None,
        *,
        patch_size: int | tuple[int, int] | None = None,
        regions: np.ndarray | None = None,
        superpixels: int | None = None,
        baseline: np.ndarray | float | Literal["blur"] = 0.0,
        channels_first: bool | None = None,
    ) -> None:
        """Initialize the masker.

        Args:
            grid: The rows and columns of the grid, an int for a square grid.
            patch_size: Alternatively, the side length of the patches in pixels (or a pair).
            regions: Alternatively, the player ``0, ..., n - 1`` of every pixel ``(height, width)``.
            superpixels: Alternatively, the number of SLIC superpixels of the explained image.
            baseline: What absent pixels become: a scalar, a value per channel, an image, or
                ``"blur"``: the pixels of a blurred copy of the explained image (a Gaussian with a
                standard deviation of 1/20 of the image size), which keeps the coarse colors but
                hides the details. ``0`` is the mean color of normalized inputs.
            channels_first: Whether images are ``(C, H, W)``. ``None`` detects it.

        Raises:
            ValueError: If not exactly one way of regions is given, a size is below 1, or the
                baseline is a string other than ``"blur"``.
        """
        if isinstance(baseline, str) and baseline != "blur":
            msg = f"baseline must be a number, an array or 'blur', got {baseline!r}."
            raise ValueError(msg)
        if sum(option is not None for option in (grid, patch_size, regions, superpixels)) != 1:
            msg = "Pass exactly one of grid, patch_size, regions and superpixels."
            raise ValueError(msg)
        if superpixels is not None and superpixels < 1:
            msg = f"superpixels must be at least 1, got {superpixels}."
            raise ValueError(msg)
        self.superpixels = superpixels
        self._per_image: dict[str, tuple[Any, np.ndarray]] = {}  # e.g. the superpixels
        self.grid = None if grid is None else _pair(grid, "grid")
        self.patch_size = None if patch_size is None else _pair(patch_size, "patch_size")
        self.regions = None if regions is None else _check_regions(regions)
        self.baseline = baseline if isinstance(baseline, str) else np.asarray(baseline, float)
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
        if self.superpixels is not None:
            return self._superpixel_regions(np.asarray(x))
        if self.grid is not None:
            rows, cols = self.grid
            if rows > h or cols > w:
                msg = f"A {rows} x {cols} grid needs an image of at least that many pixels."
                raise ValueError(msg)
            return _grid_regions(h, w, rows, cols)
        ph, pw = cast("tuple[int, int]", self.patch_size)
        cols = -(-w // pw)
        return (np.arange(h) // ph)[:, None] * cols + (np.arange(w) // pw)[None, :]

    def _of_image(self, name: str, x: np.ndarray, compute: Callable[[], np.ndarray]) -> np.ndarray:
        """``compute()`` for the image ``x``, kept for the last image (masks reuse it)."""
        key = (x.shape, x.dtype.str, hash(x.tobytes()))
        if name not in self._per_image or self._per_image[name][0] != key:
            self._per_image[name] = (key, compute())
        return self._per_image[name][1]

    def _superpixel_regions(self, x: np.ndarray) -> np.ndarray:
        """The SLIC superpixels of the image, numbered from 0."""
        first = x.ndim == _CHANNELS_NDIM and self._is_channels_first(x)
        image = np.moveaxis(x, 0, -1) if first else x
        return self._of_image(
            "superpixels", x, lambda: _superpixels(image, cast("int", self.superpixels))
        )

    def _blurred(self, x: np.ndarray) -> np.ndarray:
        """A blurred copy of the image, for ``baseline="blur"``."""
        from scipy.ndimage import gaussian_filter

        sigma = _BLUR * max(self._height_width(x))
        sigmas = [sigma] * x.ndim  # no blur across the channels
        if x.ndim == _CHANNELS_NDIM:
            sigmas[0 if self._is_channels_first(x) else -1] = 0.0
        return self._of_image("blur", x, lambda: gaussian_filter(x.astype(float), sigmas))

    def n_players(self, x: Any) -> int:
        """The number of regions."""
        return int(self.player_regions(x).max()) + 1

    def mask(self, x: Any, coalition: np.ndarray) -> np.ndarray:
        """Replace the pixels of absent regions by the baseline."""
        x = np.asarray(x)
        present = np.asarray(coalition, dtype=bool)[self.player_regions(x)]
        first = x.ndim == _CHANNELS_NDIM and self._is_channels_first(x)
        if x.ndim == _CHANNELS_NDIM:
            present = present[None] if first else present[..., None]
        if isinstance(self.baseline, str):  # "blur": a blurred copy of the image
            return np.where(present, x, self._blurred(x))
        baseline = self.baseline
        if baseline.ndim == 1 and first:  # a value per channel
            baseline = baseline[:, None, None]
        return np.where(present, x, baseline)


class TokenMasker(ImageMasker):
    """Vision transformers: absent regions become the model's mask token instead of gray pixels.

    The players are groups of the tokens of a vision transformer: a ``grid`` over the tokens, or
    ``regions`` or ``superpixels`` (a token belongs to the player of its center pixel). The image
    stays unchanged; the model replaces the tokens of absent players by its mask token
    (``bool_masked_pos`` of Hugging Face's ViT, a zero token while predicting for classifiers that
    have none). The masked input is ``{"pixel_values": image, "bool_masked_pos": hidden tokens}``.

    Examples:
        >>> masker = TokenMasker(grid=3)  # 3 x 3 groups of tokens; token size from the model
        >>> explainer = ProblyExplainer(rep, masker=masker, index="k-SII", max_order=2)
    """

    def __init__(
        self,
        grid: int | tuple[int, int] | None = None,
        *,
        token_size: int | None = None,
        regions: np.ndarray | None = None,
        superpixels: int | None = None,
        channels_first: bool | None = None,
        input_name: str = "pixel_values",
        mask_name: str = "bool_masked_pos",
    ) -> None:
        """Initialize the masker.

        Args:
            grid: The rows and columns of groups of tokens, an int for a square grid.
            token_size: The side length of a token in pixels. ``None``: from the model's config.
            regions: Alternatively, the player of every pixel ``(height, width)``.
            superpixels: Alternatively, the number of SLIC superpixels of the explained image.
            channels_first: Whether images are ``(C, H, W)``. ``None`` detects it.
            input_name: The keyword of the image in the model.
            mask_name: The keyword of the token mask (``True`` for absent tokens).

        Raises:
            ValueError: If not exactly one of ``grid``, ``regions`` and ``superpixels`` is given.
        """
        super().__init__(
            grid, regions=regions, superpixels=superpixels, channels_first=channels_first
        )
        if token_size is not None and token_size < 1:
            msg = f"token_size must be at least 1, got {token_size}."
            raise ValueError(msg)
        self.token_size = token_size
        self.input_name, self.mask_name = input_name, mask_name

    def _token_grid(self, x: np.ndarray) -> tuple[int, int, int]:
        """The token size and the number of token rows and columns of the image."""
        if self.token_size is None:
            msg = "TokenMasker needs token_size, e.g. 16 for google/vit-base-patch16-224."
            raise ValueError(msg)
        h, w = self._height_width(x)
        rows, cols = h // self.token_size, w // self.token_size
        if rows < 1 or cols < 1:
            msg = f"The image {(h, w)} is smaller than one token of {self.token_size} pixels."
            raise ValueError(msg)
        return self.token_size, rows, cols

    def token_players(self, x: Any) -> np.ndarray:
        """Return the player of every token, ``(token rows, token columns)``."""
        x = np.asarray(x)
        size, rows, cols = self._token_grid(x)
        if self.grid is not None:
            grid_rows, grid_cols = self.grid
            if grid_rows > rows or grid_cols > cols:
                msg = f"A {grid_rows} x {grid_cols} grid needs at least that many tokens."
                raise ValueError(msg)
            return _grid_regions(rows, cols, grid_rows, grid_cols)
        centers_y = np.arange(rows) * size + size // 2
        centers_x = np.arange(cols) * size + size // 2
        pixels = super().player_regions(x)
        players = pixels[centers_y[:, None], centers_x[None, :]]
        if len(np.unique(players)) != int(pixels.max()) + 1:
            msg = "Every region needs the center of at least one token; use larger regions."
            raise ValueError(msg)
        return players

    def player_regions(self, x: Any) -> np.ndarray:
        """Return the player of every pixel: the player of its token (for the plots)."""
        x = np.asarray(x)
        size, rows, cols = self._token_grid(x)
        h, w = self._height_width(x)
        row = np.minimum(np.arange(h) // size, rows - 1)
        col = np.minimum(np.arange(w) // size, cols - 1)
        return self.token_players(x)[row[:, None], col[None, :]]

    def n_players(self, x: Any) -> int:
        """The number of groups of tokens."""
        return int(self.token_players(x).max()) + 1

    def mask(self, x: Any, coalition: np.ndarray) -> dict[str, np.ndarray]:  # type: ignore[override]
        """Return the unchanged image and the mask of the tokens of absent players."""
        x = np.asarray(x)
        hidden = ~np.asarray(coalition, dtype=bool)[self.token_players(x)].reshape(-1)
        return {self.input_name: x, self.mask_name: hidden}


def _superpixels(image: np.ndarray, n: int) -> np.ndarray:
    """Exactly ``n`` SLIC superpixels of an image ``(height, width[, channels])``, from 0.

    SLIC may find fewer segments than asked for: then more are asked for. Extra segments are merged,
    the smallest first, into their neighbor of the most similar color.
    """
    try:
        from scipy.ndimage import binary_dilation
        from skimage.segmentation import slic
    except ImportError as error:  # pragma: no cover - depends on the environment
        msg = "superpixels need scikit-image: pip install scikit-image."
        raise ImportError(msg) from error
    image = image.astype(float)
    image = (image - image.min()) / (np.ptp(image) or 1.0)  # e.g. normalized inputs to [0, 1]
    if image.ndim == _CHANNELS_NDIM and image.shape[-1] != 3:
        image = image.mean(axis=-1)
    channel_axis = -1 if image.ndim == _CHANNELS_NDIM else None
    for requested in range(n, n + _SLIC_RETRIES):
        labels = slic(
            image, n_segments=requested, start_label=0, slic_zero=True, channel_axis=channel_axis
        )
        if len(np.unique(labels)) >= n:
            break
    if len(np.unique(labels)) < n:
        warnings.warn(
            f"Found only {len(np.unique(labels))} superpixels instead of {n}.", stacklevel=4
        )
    colors = image.reshape(labels.size, -1)  # the color of every pixel
    while len(segments := np.unique(labels)) > n:
        small = labels == segments[np.argmin([(labels == s).sum() for s in segments])]
        neighbors = np.unique(labels[binary_dilation(small) & ~small])
        color = colors[small.ravel()].mean(axis=0)
        distance = [
            np.linalg.norm(colors[(labels == m).ravel()].mean(0) - color) for m in neighbors
        ]
        labels[small] = neighbors[int(np.argmin(distance))]
    return np.unique(labels, return_inverse=True)[1].reshape(labels.shape)


def _pair(value: int | tuple[int, int], name: str) -> tuple[int, int]:
    """Return ``(value, value)`` for an int, else the pair; both at least 1."""
    pair = (value, value) if isinstance(value, int) else tuple(value)
    if len(pair) != 2 or min(pair) < 1:
        msg = f"{name} must be a positive int or a pair of positive ints, got {value!r}."
        raise ValueError(msg)
    return int(pair[0]), int(pair[1])


def _check_regions(regions: np.ndarray, name: str = "regions", ndim: int = 2) -> np.ndarray:
    """Return the regions as ints after checking that they use every player ``0, ..., n - 1``."""
    regions = np.asarray(regions)
    labels = np.unique(regions)
    if (
        regions.ndim != ndim
        or not np.issubdtype(regions.dtype, np.integer)
        or not np.array_equal(labels, np.arange(len(labels)))
    ):
        shape = "(height, width)" if ndim == _CHANNELS_NDIM - 1 else "(n_features,)"
        msg = f"{name} must be an int array {shape} using every player 0, ..., n - 1."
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
