"""Games that explain the predictive uncertainty of probly models.

The value of a coalition is an uncertainty measure (total, aleatoric, or epistemic) of a model
with several members, such as a deep ensemble or Monte Carlo dropout, when the members only see
the players in the coalition. The game only needs the members' class probabilities; how they are
produced is up to a :class:`MemberPredictor`, for example a :class:`RepresenterPredictor` around
a probly representer that the caller builds. :func:`vit_for_probly` prepares a Hugging Face
vision transformer for such a representer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from shapiq.game import Game
from shapiq_games._base import as_bool_coalitions

if TYPE_CHECKING:
    import torch
    from transformers import ViTForImageClassification

    from shapiq.typing import CoalitionMatrix, GameValues

__all__ = ["MemberPredictor", "ProblyUncertaintyGame", "RepresenterPredictor", "vit_for_probly"]

# The building blocks, top to bottom as in the diagram PIPELINE_NOTES.svg in the repository root.
# A call goes down this chain, the result comes back up:
#
#   ExactComputer (shapiq)              asks the game for the value of every coalition
#   -> ProblyUncertaintyGame            this file, section "The game"
#   -> RepresenterPredictor             this file, section "The representer predictor"
#   -> probly representer               built by the caller, draws the members
#   -> ViT with probly's dropout        built by the caller, e.g. from vit_for_probly below

# --- The game: a coalition's value is the uncertainty of the members' predictions -------------
# Diagram: box "ProblyUncertaintyGame". Above it: shapiq's ExactComputer. Below it: any
# MemberPredictor, e.g. the RepresenterPredictor.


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
        # down: coalitions to the member predictor (e.g. the RepresenterPredictor);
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


# --- The representer predictor: a member predictor around the caller's probly representer -----
# Diagram: box "RepresenterPredictor". Above it: the game. Below it: box "probly Representer",
# which the caller builds. It translates between the two: players -> patch mask on the way down,
# torch probabilities -> NumPy on the way up.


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
    :func:`vit_for_probly` returns a copy that meets it::

        pred = method.dropout(
            vit_for_probly(model), p=0.1, predictor_type="logit_classifier", shared_mask=True
        )
        predictor = RepresenterPredictor(representer(pred, num_samples=8), pixel_values, players)

    The representer must return categorical distributions, e.g. a dropout predictor built with
    ``predictor_type="logit_classifier"``. Each call starts the random number generator of torch
    from the same seed (without changing it for the rest of the program), so with shared dropout
    masks a coalition gets the same members in every call and every batch.

    This needs every dropout layer that probly switches on to draw one mask per member for the
    whole batch. Plain torch dropout layers draw a new mask for every input of a batch, so a
    coalition's members would depend on the batch it is in. Therefore a sampling representer
    whose model has a plain dropout layer with a probability above zero is rejected: build the
    dropout predictor with ``shared_mask=True`` and set the model's own dropout to zero.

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
                entries, ``batch_size`` is smaller than one, or the representer samples from a
                model with a plain dropout layer whose probability is above zero.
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
        _reject_per_input_dropout(representer)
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


def _reject_per_input_dropout(representer: _Representer) -> None:
    """Raise if a sampling representer's model has a dropout layer with a mask per input."""
    from probly.representer import Sampler

    if not isinstance(representer, Sampler):  # e.g. an ensemble: no layer is switched on
        return
    import torch

    model = getattr(representer, "predictor", None)
    if not isinstance(model, torch.nn.Module):
        return
    # the plain dropout layers that probly switches into training mode while sampling;
    # its SharedMaskDropout is none of them and draws one mask per member for the whole batch
    per_input = (
        torch.nn.Dropout,
        torch.nn.Dropout1d,
        torch.nn.Dropout2d,
        torch.nn.Dropout3d,
        torch.nn.AlphaDropout,
        torch.nn.FeatureAlphaDropout,
    )
    for name, layer in model.named_modules():
        if isinstance(layer, per_input) and layer.p > 0:
            msg = (
                f"The representer's model has the dropout layer {name!r} with p={layer.p}, which "
                "draws a new mask for every input of a batch, so the game's values would depend "
                "on the batch. Build the dropout predictor with shared_mask=True and set the "
                "model's own dropout to zero (vit_for_probly does this for a vision transformer)."
            )
            raise ValueError(msg)


# --- Preparing a Hugging Face vision transformer for the caller's representer ------------------
# Diagram: box "ViT (Kopie)", below the probly representer. The caller passes the result to
# probly's method.dropout and builds the representer; this function does not call probly.


def vit_for_probly(model: ViTForImageClassification) -> torch.nn.Module:
    """Return a copy of a Hugging Face vision transformer that probly can turn into members.

    The copy returns the logits as a tensor instead of an output object, has a zero mask token
    (masked patches lose their content but keep their position embedding), and has its own
    dropout set to zero, so that the only randomness left is the dropout that probly inserts.
    It takes ``pixel_values`` and ``bool_masked_pos`` and is in evaluation mode. The model passed
    in stays unchanged.

    The caller builds the members from it with probly::

        pred = method.dropout(
            vit_for_probly(model), p=0.1, predictor_type="logit_classifier", shared_mask=True
        )
        members = representer(pred, num_samples=8)

    Args:
        model: The vision transformer. It is copied, not changed.

    Returns:
        The prepared copy, ready for ``probly.method.dropout``.
    """
    # The probly representer calls LogitsViT.forward once per member; the logits go back up.
    import copy

    import torch

    class LogitsViT(torch.nn.Module):
        """Return the logits of a Hugging Face vision transformer as a tensor, for probly."""

        def __init__(self, vit: ViTForImageClassification) -> None:
            super().__init__()
            self.model = vit

        def forward(
            self, pixel_values: torch.Tensor, bool_masked_pos: torch.Tensor | None = None
        ) -> torch.Tensor:
            return self.model(pixel_values=pixel_values, bool_masked_pos=bool_masked_pos).logits

    vit = copy.deepcopy(model)
    for module in vit.modules():
        if isinstance(module, torch.nn.Dropout):  # the model's own dropout
            module.p = 0.0
    weight = next(vit.parameters())
    vit.vit.embeddings.mask_token = torch.nn.Parameter(
        torch.zeros(1, 1, vit.config.hidden_size, device=weight.device, dtype=weight.dtype)
    )
    return LogitsViT(vit).eval()
