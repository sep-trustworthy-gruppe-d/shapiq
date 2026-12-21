"""The regions of an image for the plots of the explainer."""

from __future__ import annotations

import numpy as np

__all__ = ["player_crops", "resize_regions"]

_FADE = 0.7  # how much the pixels of other players fade to white in the crop of a player


def resize_regions(regions: np.ndarray, height: int, width: int) -> np.ndarray:
    """Scale the player of every pixel to an image of another size (nearest pixel)."""
    rows = np.arange(height) * regions.shape[0] // height
    cols = np.arange(width) * regions.shape[1] // width
    return regions[np.ix_(rows, cols)]


def player_crops(image: np.ndarray, regions: np.ndarray) -> list[np.ndarray]:
    """Return the bounding box of every player in the image ``(H, W[, 3])``, other players faded."""
    if image.ndim == regions.ndim:  # grayscale
        image = np.stack([image] * 3, axis=-1)
    crops = []
    for player in range(int(regions.max()) + 1):
        ys, xs = np.nonzero(regions == player)
        box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        faded = image[box] * (1 - _FADE) + 255 * _FADE
        crops.append(
            np.where((regions[box] == player)[..., None], image[box], faded).astype(np.uint8)
        )
    return crops
