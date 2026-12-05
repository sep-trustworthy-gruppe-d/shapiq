"""Variant A: a member predictor around any probly representer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from shapiq_games._base import as_bool_coalitions

if TYPE_CHECKING:
    import torch

    from shapiq.typing import CoalitionMatrix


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
            sample = self.representer.represent(inputs, **{self.mask_argument: mask})
        distributions = getattr(sample, "tensor", None)
        if not hasattr(distributions, "probabilities"):
            msg = (
                "The representer must return categorical distributions, e.g. build the dropout "
                'predictor with predictor_type="logit_classifier".'
            )
            raise TypeError(msg)
        return sample.tensor.probabilities.detach().cpu().numpy()
