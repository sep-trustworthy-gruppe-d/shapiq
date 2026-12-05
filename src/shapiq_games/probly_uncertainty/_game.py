"""The uncertainty game: a coalition's value is the uncertainty of the members' predictions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from shapiq.game import Game
from shapiq_games._base import as_bool_coalitions

if TYPE_CHECKING:
    from shapiq.typing import CoalitionMatrix, GameValues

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
        return self._uncertainty_of(as_bool_coalitions(coalitions))

    def _uncertainty_of(self, coalitions: CoalitionMatrix) -> GameValues:
        """Ask the predictor for the probabilities and reduce them to one uncertainty each."""
        probabilities = np.asarray(self.predictor(coalitions), dtype=float)
        if probabilities.ndim != 3 or probabilities.shape[0] != coalitions.shape[0]:
            msg = (
                "The predictor must return probabilities of shape "
                f"(n_coalitions, n_members, n_classes) = ({coalitions.shape[0]}, ..., ...), "
                f"got {probabilities.shape}."
            )
            raise ValueError(msg)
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
