"""Games that explain the predictive uncertainty of probly models.

The value of a coalition is an uncertainty measure (total, aleatoric, or epistemic) of a model
with several members, such as a deep ensemble or Monte Carlo dropout, when the members only see
the players in the coalition. The game only needs the members' class probabilities; how they are
produced is up to a :class:`MemberPredictor`, for example a :class:`RepresenterPredictor` around
a probly representer, or a :class:`ProblyViT` that builds one around a vision transformer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from shapiq.game import Game
from shapiq_games._base import as_bool_coalitions
from shapiq_games.vision._regions import token_players
from shapiq_games.vision._vit import VIT_MODEL_ID

if TYPE_CHECKING:
    import torch
    from transformers import ViTForImageClassification

    from shapiq.typing import CoalitionMatrix, GameValues

__all__ = ["MemberPredictor", "ProblyUncertaintyGame", "ProblyViT", "RepresenterPredictor"]

# The building blocks, top to bottom as in the diagram PIPELINE_NOTES.svg in the repository root.
# A call goes down this chain, the result comes back up:
#
#   ExactComputer (shapiq)              asks the game for the value of every coalition
#   -> ProblyUncertaintyGame            this file, section "The game"
#   -> ProblyViT, the housing of B      this file, section "Variant B"; variant A has no housing
#      -> RepresenterPredictor          this file, section "Variant A"
#      -> probly representer            probly, draws the members
#      -> ViT with probly's dropout     transformers, built by _mc_dropout_copy below

# --- The game: a coalition's value is the uncertainty of the members' predictions -------------
# Diagram: box "ProblyUncertaintyGame". Above it: shapiq's ExactComputer. Below it: any
# MemberPredictor, i.e. ProblyViT (variant B) or RepresenterPredictor (variant A).


Uncertainty = Literal["total", "aleatoric", "epistemic"]
"""The uncertainty measures of the entropy decomposition: total = aleatoric + epistemic."""

_UNCERTAINTIES: tuple[str, ...] = ("total", "aleatoric", "epistemic")


class MemberPredictor(Protocol):
    """Anything that returns the members' class probabilities for a batch of coalitions."""

    def __call__(self, coalitions: CoalitionMatrix) -> np.ndarray:
        """Return the class probabilities of every member, given only the coalition's players.

        Args:
            coalitions: The coalitions as a boolean matrix of shape ``(n_coalitions, n_players)``.

        Returns:
            The probabilities of shape ``(n_coalitions, n_members, n_classes)``. Every row over
            the last axis sums to one.
        """
        ...


class ProblyUncertaintyGame(Game):
    """The uncertainty of a model with several members when only some players are present.

    The value of a coalition is the total, aleatoric, or epistemic uncertainty (in nats) of the
    members' class probabilities, computed with probly's entropy decomposition. Because
    total = aleatoric + epistemic holds for every coalition, the Shapley values of the three
    games add up the same way.

    The game does not know the model: a :class:`MemberPredictor` turns coalitions into the
    members' probabilities, for example by masking image patches and running a vision transformer
    with Monte Carlo dropout. For the game to be a proper set function, the predictor must be
    deterministic, e.g. with fixed dropout masks.

    Attributes:
        predictor: The member predictor that turns coalitions into class probabilities.
        uncertainty: The explained measure: ``"total"``, ``"aleatoric"``, or ``"epistemic"``.
        empty_value: The uncertainty of the empty coalition before centering.
    """

    def __init__(
        self,
        predictor: MemberPredictor,
        n_players: int,
        *,
        uncertainty: Uncertainty = "total",
        normalize: bool = True,
        verbose: bool = False,
    ) -> None:
        """Evaluate the empty coalition and set up the game.

        Args:
            predictor: Returns the members' class probabilities for a batch of coalitions.
            n_players: The number of players.
            uncertainty: The explained measure. Defaults to ``"total"``.
            normalize: Whether to center the game such that the empty coalition has value zero.
                Defaults to ``True``.
            verbose: Whether to show a progress bar when evaluating the game. Defaults to
                ``False``.

        Raises:
            ValueError: If ``uncertainty`` is not one of the three measures.
        """
        if uncertainty not in _UNCERTAINTIES:
            msg = f"uncertainty must be one of {_UNCERTAINTIES}, got {uncertainty!r}."
            raise ValueError(msg)
        self.predictor = predictor
        self.uncertainty: Uncertainty = uncertainty
        empty = np.zeros((1, n_players), dtype=bool)
        self.empty_value = float(self._uncertainty_of(empty)[0])
        super().__init__(
            n_players,
            normalize=normalize,
            normalization_value=self.empty_value,
            verbose=verbose,
        )

    def value_function(self, coalitions: CoalitionMatrix) -> GameValues:
        """Return the uncertainty of the members' predictions for each coalition."""
        # entry from above: shapiq's Game.__call__, asked by the ExactComputer
        return self._uncertainty_of(as_bool_coalitions(coalitions))

    def _uncertainty_of(self, coalitions: CoalitionMatrix) -> GameValues:
        """Ask the predictor for the probabilities and reduce them to one uncertainty each."""
        # down: coalitions to the member predictor (ProblyViT or RepresenterPredictor);
        # back up: the members' probabilities
        probabilities = np.asarray(self.predictor(coalitions), dtype=float)
        if probabilities.ndim != 3 or probabilities.shape[0] != coalitions.shape[0]:
            msg = (
                "The predictor must return probabilities of shape "
                f"(n_coalitions, n_members, n_classes) = ({coalitions.shape[0]}, ..., ...), "
                f"got {probabilities.shape}."
            )
            raise ValueError(msg)
        # up to the ExactComputer: one uncertainty per coalition, computed with probly's quantify
        return uncertainty_from_probabilities(probabilities, self.uncertainty)


def uncertainty_from_probabilities(
    probabilities: np.ndarray, uncertainty: Uncertainty
) -> GameValues:
    """Return probly's entropy-based uncertainty for each row of member probabilities.

    Args:
        probabilities: The class probabilities of shape ``(n_inputs, n_members, n_classes)``.
        uncertainty: The measure to return: ``"total"``, ``"aleatoric"``, or ``"epistemic"``.

    Returns:
        The uncertainty in nats, of shape ``(n_inputs,)``.
    """
    from probly.quantification import quantify
    from probly.representation.distribution.array_categorical import (
        ArrayProbabilityCategoricalDistribution,
    )
    from probly.representation.sample.array import ArraySample

    distributions = ArrayProbabilityCategoricalDistribution(probabilities)
    sample = ArraySample(array=distributions, sample_axis=1)
    decomposition = quantify(sample)
    return np.asarray(getattr(decomposition, uncertainty), dtype=float)


# --- Variant A: a member predictor around any probly representer ------------------------------
# Diagram: box "RepresenterPredictor". Above it: the game (directly in variant A, through the
# ProblyViT housing in variant B). Below it: box "probly Representer". It translates between the
# two: players -> patch mask on the way down, torch probabilities -> NumPy on the way up.


class _Probabilities(Protocol):
    """The part of a categorical distribution that the predictor reads."""

    @property
    def probabilities(self) -> torch.Tensor:
        """The class probabilities of shape ``(n_inputs, n_members, n_classes)``."""
        ...


class _Sample(Protocol):
    """The part of a probly sample that the predictor reads."""

    @property
    def tensor(self) -> _Probabilities:
        """The members' categorical distributions."""
        ...


class _Representer(Protocol):
    """The part of a probly representer that the predictor uses."""

    def represent(self, *args: Any, **kwargs: Any) -> _Sample:
        """Return a sample of the members' predictions for a batch of inputs."""
        ...


class RepresenterPredictor:
    """Hide the patches of absent players and ask a probly representer for the members.

    The predictor works with any probly representer whose model accepts a boolean patch mask as a
    keyword argument and returns the logits as a tensor. It does not know which members the
    representer draws (Monte Carlo dropout, an ensemble, ...): for every batch of coalitions it
    marks the patches of absent players as masked and calls ``representer.represent``.

    A Hugging Face ``ViTForImageClassification`` does not meet this as it is: it returns an
    output object instead of a tensor, and it has no mask token, so ``bool_masked_pos`` fails.
    Wrap it in a module that returns ``.logits`` and give its embeddings a mask token before
    building the representer, or use :class:`ProblyViT`, which does this.

    The representer must return categorical distributions, e.g. a dropout predictor built with
    ``predictor_type="logit_classifier"``. Each call starts the random number generator of torch
    from the same seed (without changing it for the rest of the program), so with shared dropout
    masks a coalition gets the same members in every call and every batch.

    Attributes:
        representer: The probly representer that draws the members.
        inputs: The explained input as a batch of one, e.g. ``pixel_values`` of shape
            ``(1, 3, 384, 384)``.
        patch_players: The player of every patch, flattened in the model's patch order.
        n_players: The number of players.
        mask_argument: The keyword argument through which the model receives the patch mask.
        seed: The seed every call starts from.
        batch_size: The number of coalitions passed to the representer at once.
    """

    def __init__(
        self,
        representer: _Representer,
        inputs: torch.Tensor,
        patch_players: np.ndarray,
        *,
        mask_argument: str = "bool_masked_pos",
        seed: int = 0,
        batch_size: int = 32,
    ) -> None:
        """Store the representer, the explained input, and which patches belong to which player.

        Args:
            representer: A probly representer that returns categorical distributions.
            inputs: The explained input as a batch of one.
            patch_players: The player of every patch, numbered from zero, in the model's patch
                order (for a vision transformer: row by row over the patch grid). A grid of
                shape ``(side, side)`` is flattened row by row.
            mask_argument: The keyword argument for the patch mask, in which ``True`` means
                hidden. Defaults to ``"bool_masked_pos"``.
            seed: The seed every call starts from. Defaults to ``0``.
            batch_size: The number of coalitions per call of the representer. Defaults to ``32``.

        Raises:
            ValueError: If ``inputs`` is not a batch of one, ``patch_players`` has negative
                entries, or ``batch_size`` is smaller than one.
        """
        if inputs.shape[0] != 1:
            msg = f"inputs must be a batch of one input, got a batch of {inputs.shape[0]}."
            raise ValueError(msg)
        players = np.asarray(patch_players, dtype=int).ravel()
        if players.size == 0 or players.min() < 0:
            msg = "patch_players must assign every patch a player numbered from zero."
            raise ValueError(msg)
        if batch_size < 1:
            msg = f"batch_size must be at least one, got {batch_size}."
            raise ValueError(msg)
        self.representer = representer
        self.inputs = inputs
        self.patch_players = players
        self.n_players = int(players.max()) + 1
        self.mask_argument = mask_argument
        self.seed = seed
        self.batch_size = batch_size

    def __call__(self, coalitions: CoalitionMatrix) -> np.ndarray:
        """Return the members' class probabilities for every coalition.

        Args:
            coalitions: The coalitions as a matrix of shape ``(n_coalitions, n_players)``.

        Returns:
            The probabilities of shape ``(n_coalitions, n_members, n_classes)``.

        Raises:
            ValueError: If the coalitions do not have one column per player.
        """
        coalitions = as_bool_coalitions(coalitions)
        if coalitions.shape[1] != self.n_players:
            msg = f"Expected coalitions over {self.n_players} players, got {coalitions.shape[1]}."
            raise ValueError(msg)
        # down: players -> patch mask, True = hidden
        hidden = ~coalitions[:, self.patch_players]  # (n_coalitions, n_patches)
        batches = [
            self._probabilities(hidden[start : start + self.batch_size])
            for start in range(0, len(hidden), self.batch_size)
        ]
        return np.concatenate(batches)

    def _probabilities(self, hidden: np.ndarray) -> np.ndarray:
        """Run the representer on copies of the input with the given patches hidden."""
        import torch

        inputs = self.inputs.expand(len(hidden), *self.inputs.shape[1:])
        mask = torch.as_tensor(hidden, device=self.inputs.device)
        with torch.random.fork_rng(), torch.no_grad():
            torch.manual_seed(self.seed)
            # down to box "probly Representer": it runs the model once per member
            sample = self.representer.represent(inputs, **{self.mask_argument: mask})
        distributions = getattr(sample, "tensor", None)
        if not hasattr(distributions, "probabilities"):
            msg = (
                "The representer must return categorical distributions, e.g. build the dropout "
                'predictor with predictor_type="logit_classifier".'
            )
            raise TypeError(msg)
        # up: torch probabilities -> NumPy, (n_coalitions, n_members, n_classes)
        return sample.tensor.probabilities.detach().cpu().numpy()


# --- Variant B: a Hugging Face vision transformer with Monte Carlo dropout --------------------
# Diagram: the dashed housing "ProblyViT (Gehäuse B)". It builds the three boxes inside it once
# (ViT copy with dropout -> probly representer -> RepresenterPredictor) and then only passes
# calls through. Variant A builds the same three boxes by hand, without the housing.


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
        # build the boxes inside the housing, from the bottom up:
        # box "ViT (Kopie mit Dropout)" -> box "probly Representer"
        self.representer = representer(_mc_dropout_copy(model, p), num_samples=num_samples)
        self.patch_players = token_players(side, grid, grid)
        self.n_players = grid * grid
        id2label = model.config.id2label or {}
        self.categories = [str(id2label[i]) for i in range(len(id2label))]
        # -> box "RepresenterPredictor", the top box inside the housing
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
        # entry from the game; the housing only passes the call on to the RepresenterPredictor
        return self._predictor(coalitions)


def _mc_dropout_copy(model: ViTForImageClassification, p: float) -> torch.nn.Module:
    """Return a copy of ``model`` with probly's dropout that maps pixels and a mask to logits."""
    # Diagram: box "ViT (Kopie mit Dropout)", the bottom box. The probly representer calls
    # LogitsViT.forward once per member; the logits go back up to the representer.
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
