"""Variant B: a Hugging Face vision transformer with Monte Carlo dropout as a member predictor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from shapiq_games.vision._regions import token_players
from shapiq_games.vision._vit import VIT_MODEL_ID

from ._representer import RepresenterPredictor

if TYPE_CHECKING:
    import torch
    from transformers import ViTForImageClassification

    from shapiq.typing import CoalitionMatrix


class ProblyViT:
    """A vision transformer with Monte Carlo dropout whose players are groups of patches.

    The class bundles everything that is specific to a Hugging Face ``ViTForImageClassification``
    and hands the rest to a :class:`RepresenterPredictor`: it wraps the model such that it returns
    its logits as a tensor, inserts probly's shared-mask dropout before every linear layer of a
    copy, gives the copy a zero mask token (masked patches lose their content but keep their
    position embedding), and splits the patch grid into ``grid x grid`` players. The model passed
    in stays unchanged.

    During sampling, probly switches every dropout layer of the copy into training mode, also the
    model's own ones. Those draw a new mask for every input of a batch, which would make the
    members depend on the batch, so the copy sets their probability to zero: the only randomness
    left is probly's dropout.

    Attributes:
        representer: The probly representer that draws the members.
        patch_players: The player of every patch, of shape ``(side, side)``, numbered row by row.
        n_players: The number of players, ``grid * grid``.
        categories: The class names, by class index.
    """

    def __init__(
        self,
        model: ViTForImageClassification,
        pixel_values: torch.Tensor,
        *,
        grid: int,
        p: float,
        num_samples: int,
        seed: int = 0,
        batch_size: int = 16,
    ) -> None:
        """Build the Monte Carlo dropout model around a copy of ``model``.

        Args:
            model: The vision transformer. It is copied, not changed.
            pixel_values: The preprocessed image as a batch of one, on the model's device.
            grid: The number of players per side of the patch grid, between one and the number
                of patches per side. An uneven split gives the first rows and columns one patch
                more.
            p: The dropout probability of the inserted dropout layers.
            num_samples: The number of members (forward passes with different dropout masks).
            seed: The seed every call starts from. Defaults to ``0``.
            batch_size: The number of coalitions per call of the representer. Defaults to ``16``.

        Raises:
            ValueError: If ``grid`` is outside the patch grid or ``num_samples`` is smaller than
                one.
        """
        from probly.representer import representer

        side = model.config.image_size // model.config.patch_size
        if not 1 <= grid <= side:
            msg = f"grid must be between 1 and {side} (the patches per side), got {grid}."
            raise ValueError(msg)
        if num_samples < 1:
            msg = f"num_samples must be at least one, got {num_samples}."
            raise ValueError(msg)
        self.representer = representer(_mc_dropout_copy(model, p), num_samples=num_samples)
        self.patch_players = token_players(side, grid, grid)
        self.n_players = grid * grid
        id2label = model.config.id2label or {}
        self.categories = [str(id2label[i]) for i in range(len(id2label))]
        self._predictor = RepresenterPredictor(
            self.representer, pixel_values, self.patch_players, seed=seed, batch_size=batch_size
        )

    @classmethod
    def from_pretrained(
        cls,
        image: np.ndarray,
        *,
        grid: int,
        p: float,
        num_samples: int,
        model_id: str = VIT_MODEL_ID,
        revision: str = "main",
        device: str = "cpu",
        seed: int = 0,
        batch_size: int = 16,
    ) -> ProblyViT:
        """Download a vision transformer and its image processor, and preprocess ``image``.

        Args:
            image: The RGB image of shape ``(height, width, 3)``. The processor resizes it to the
                model's input size.
            grid: The number of players per side of the patch grid.
            p: The dropout probability of the inserted dropout layers.
            num_samples: The number of members.
            model_id: The Hugging Face model. Defaults to ``google/vit-base-patch32-384`` (a
                12 x 12 patch grid).
            revision: The Hugging Face revision (branch, tag, or commit) of the model. Defaults
                to ``"main"``.
            device: The torch device. Defaults to ``"cpu"``.
            seed: The seed every call starts from. Defaults to ``0``.
            batch_size: The number of coalitions per call of the representer. Defaults to ``16``.

        Returns:
            The member predictor for the image.
        """
        from transformers import ViTForImageClassification, ViTImageProcessor

        processor = ViTImageProcessor.from_pretrained(model_id, revision=revision)
        model = ViTForImageClassification.from_pretrained(model_id, revision=revision)
        # ty loses `self` through the decorator transformers puts on `to`, so it flags every call
        model = model.to(device).eval()  # ty: ignore[invalid-argument-type]
        pixel_values = processor(images=[np.asarray(image)], return_tensors="pt")["pixel_values"]
        return cls(
            model,
            pixel_values.to(device),
            grid=grid,
            p=p,
            num_samples=num_samples,
            seed=seed,
            batch_size=batch_size,
        )

    def __call__(self, coalitions: CoalitionMatrix) -> np.ndarray:
        """Return the members' class probabilities for every coalition.

        Args:
            coalitions: The coalitions as a matrix of shape ``(n_coalitions, n_players)``.

        Returns:
            The probabilities of shape ``(n_coalitions, n_members, n_classes)``.
        """
        return self._predictor(coalitions)


def _mc_dropout_copy(model: ViTForImageClassification, p: float) -> torch.nn.Module:
    """Return a copy of ``model`` with probly's dropout that maps pixels and a mask to logits."""
    import torch
    from probly import method

    class LogitsViT(torch.nn.Module):
        """Return the logits of a Hugging Face vision transformer as a tensor, for probly."""

        def __init__(self, vit: ViTForImageClassification) -> None:
            super().__init__()
            self.model = vit

        def forward(
            self, pixel_values: torch.Tensor, bool_masked_pos: torch.Tensor | None = None
        ) -> torch.Tensor:
            return self.model(pixel_values=pixel_values, bool_masked_pos=bool_masked_pos).logits

    copy = method.dropout(
        LogitsViT(model), p=p, predictor_type="logit_classifier", shared_mask=True
    )
    for module in copy.modules():
        if isinstance(module, torch.nn.Dropout):  # the model's own dropout, not probly's
            module.p = 0.0
    weight = next(copy.parameters())
    copy.model.vit.embeddings.mask_token = torch.nn.Parameter(
        torch.zeros(1, 1, model.config.hidden_size, device=weight.device, dtype=weight.dtype)
    )
    return copy.eval()
