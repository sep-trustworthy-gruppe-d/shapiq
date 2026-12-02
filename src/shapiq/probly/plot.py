# ruff: noqa: ANN401
"""Images of the players for the network plot of shapiq."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["player_images", "resize_regions"]

_FADE = 0.7  # how much the pixels of other players fade to white in the crop of a player


def resize_regions(regions: np.ndarray, height: int, width: int) -> np.ndarray:
    """Scale the player of every pixel to an image of another size (nearest pixel)."""
    rows = np.arange(height) * regions.shape[0] // height
    cols = np.arange(width) * regions.shape[1] // width
    return regions[rows[:, None], cols[None, :]]


def player_images(image: np.ndarray, regions: np.ndarray) -> tuple[Any, list[Any]]:
    """Return the image with the numbered outlines of the players and the crop of every player.

    Args:
        image: The image, ``(height, width[, 3])``.
        regions: The player of every pixel, ``(height, width)``, numbered from 0 as in the plots
            of shapiq.

    Returns:
        The overview image and one crop per player (its bounding box, other players faded).
    """
    from PIL import Image, ImageDraw, ImageFont

    def label(picture: Any, text: str, xy: tuple[float, float]) -> None:
        font = ImageFont.load_default(size=max(14, min(picture.size) // 8))
        ImageDraw.Draw(picture).text(
            xy, text, fill="white", font=font, stroke_width=2, stroke_fill="black", anchor="mm"
        )

    pixels = np.asarray(Image.fromarray(np.asarray(image)).convert("RGB"))
    n_players = int(regions.max()) + 1
    crops = []
    for player in range(n_players):
        ys, xs = np.nonzero(regions == player)
        box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        inside = (regions[box] == player)[..., None]
        faded = pixels[box] * (1 - _FADE) + 255 * _FADE
        crop = Image.fromarray(np.where(inside, pixels[box], faded).astype(np.uint8))
        label(crop, str(player), (crop.width / 2, crop.height / 2))
        crops.append(crop)

    outline = np.zeros(regions.shape, dtype=bool)  # pixels next to another player
    outline[:, 1:] |= regions[:, 1:] != regions[:, :-1]
    outline[1:, :] |= regions[1:, :] != regions[:-1, :]
    overview = Image.fromarray(np.where(outline[..., None], 255, pixels).astype(np.uint8))
    ys, xs = np.indices(regions.shape)
    counts = np.bincount(regions.ravel(), minlength=n_players)
    centers_x = np.bincount(regions.ravel(), xs.ravel(), n_players) / counts
    centers_y = np.bincount(regions.ravel(), ys.ravel(), n_players) / counts
    for player in range(n_players):
        label(overview, str(player), (centers_x[player], centers_y[player]))
    return overview, crops
