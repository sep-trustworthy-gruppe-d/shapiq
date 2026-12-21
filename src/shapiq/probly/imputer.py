# ruff: noqa: ANN401
"""The ProblyImputer: a game whose value is the uncertainty of a model on a partly absent input."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from probly.representer import Representer

from shapiq.imputer.base import Imputer

from .measures import class_probabilities, uncertainties
from .representer import predict

if TYPE_CHECKING:
    from .maskers import Masker
    from .measures import Task

ValueKind = Literal["total", "aleatoric", "epistemic", "probability"]
"""What a game explains: an uncertainty, or the probability of the predicted class."""

__all__ = ["ProblyImputer", "ValueKind"]


class ProblyImputer(Imputer):
    """A game whose value is the uncertainty of a model on a partly absent input.

    For a coalition, the masker removes the absent players, the probly representer predicts the
    input, and the uncertainty of the predictions is the value. Every coalition is predicted once
    and all its values are kept, so :meth:`use_uncertainty` needs no further model calls.
    """

    target: int | None
    """The class predicted for the whole input, if the representer gives class probabilities."""

    def __init__(
        self,
        model: Any,
        masker: Masker,
        x: Any = None,
        *,
        uncertainty: ValueKind = "epistemic",
        task: Task = "classification",
        batch_size: int = 64,
        seed: int = 0,
    ) -> None:
        """Initialize the imputer.

        Args:
            model: A probly representer, e.g.
                ``representer(dropout(model, p=0.1, shared_mask=True), num_samples=8)``.
            masker: Defines the players and what an absent player means.
            x: The explained input (can be set later with :meth:`fit`).
            uncertainty: ``"total"``, ``"aleatoric"``, ``"epistemic"`` or ``"probability"`` (the
                mean probability of the class predicted for the whole input).
            task: ``"classification"`` or ``"regression"``.
            batch_size: Number of coalitions passed to the model at once.
            seed: The torch seed of every call, so that every coalition sees the same random
                models.

        Raises:
            TypeError: If the model is no probly representer.
        """
        if not isinstance(model, Representer):
            msg = (
                f"The model must be a probly representer, got a {type(model).__name__}. Choose a "
                "probly method and build its representer, e.g. "
                "representer(dropout(model, p=0.1, shared_mask=True), num_samples=8)."
            )
            raise TypeError(msg)
        self.masker, self.uncertainty, self.task = masker, uncertainty, task
        self.batch_size, self.seed = batch_size, seed
        self.target = None
        self._known: dict[bytes, dict[str, float]] = {}  # coalition -> value per kind
        self._per_input: bool | None = None  # whether a prediction depends on its batch
        super().__init__(model, np.zeros((1, 1)), sample_size=1)  # no background data
        if x is not None:
            self.fit(x)

    @property
    def x(self) -> Any:
        """The explained input."""
        if self._x is None:
            msg = "The imputer has not been fitted yet."
            raise AttributeError(msg)
        return self._x

    def fit(self, x: Any) -> ProblyImputer:
        """Set the explained input, its number of players and the value of the empty coalition."""
        self._x, self.n_players = x, self.masker.n_players(x)
        self.empty_coalition = np.zeros(self.n_players, dtype=bool)
        self.grand_coalition = np.ones(self.n_players, dtype=bool)
        self.target = None
        return self.use_seed(self.seed)

    def use_seed(self, seed: int) -> ProblyImputer:
        """Draw the random models from another seed; the target class of the input stays."""
        self.seed, self._known = seed, {}
        self._predict([self.grand_coalition])  # first and alone: it sets the target class
        if self._per_input is None:
            self._per_input = self._depends_on_batch()
        self._predict([self.empty_coalition])
        return self.use_uncertainty(self.uncertainty)

    def use_uncertainty(self, uncertainty: ValueKind) -> ProblyImputer:
        """Switch the value of the game; the coalitions predicted so far are reused."""
        self.uncertainty = uncertainty
        self._empty_coalition_value_property = self._grand_coalition_value_property = None
        # an uncertainty that probly does not give raises an error in value_function
        self.empty_prediction = self._known[self.empty_coalition.tobytes()].get(uncertainty, np.nan)
        self.normalization_value = self.empty_prediction
        return self

    @property
    def full_values(self) -> dict[str, float]:
        """All values of the whole input by kind, those that probly gives."""
        return self._known[self.grand_coalition.tobytes()]

    def _evaluate(self, coalitions: list[np.ndarray]) -> dict[str, np.ndarray]:
        """Predict the coalitions in one batch and return their values by kind."""
        batch = self.masker.collate([self.masker.mask(self.x, c) for c in coalitions])
        predictions = predict(self.model, batch, self.seed)
        values = uncertainties(predictions, self.task)
        probs = class_probabilities(predictions) if self.task == "classification" else None
        if probs is not None:
            if self.target is None:
                self.target = int(probs[0].argmax())
            values["probability"] = probs[:, self.target]
        for kind, value in values.items():
            if len(value) != len(coalitions):
                msg = f"The representer gives {len(value)} {kind} values for {len(coalitions)} inputs."
                raise ValueError(msg)
        return values

    def _predict(self, coalitions: list[np.ndarray]) -> None:
        """Predict the coalitions in one batch and keep their values."""
        values = self._evaluate(coalitions)
        for i, coalition in enumerate(coalitions):
            self._known[coalition.tobytes()] = {k: float(v[i]) for k, v in values.items()}

    def _depends_on_batch(self) -> bool:
        """Whether a prediction depends on the other inputs of its batch.

        Such representers draw random numbers per input (e.g. SNGP, or dropout without
        ``shared_mask=True``), so they must predict one coalition at a time.
        """
        together = self._evaluate([self.grand_coalition] * 2)
        alone = self.full_values
        if all(np.allclose(v, alone[k], rtol=1e-3, atol=1e-5) for k, v in together.items()):
            return False
        warnings.warn(
            "The predictions of this representer depend on the other inputs of their batch (random "
            "draws per input, e.g. SNGP or dropout without shared_mask=True). Every coalition is "
            "predicted alone, which keeps the explanation exact but is slower.",
            stacklevel=2,
        )
        return True

    def value_function(self, coalitions: np.ndarray) -> np.ndarray:
        """Return the value of every coalition ``(n_coalitions, n_players)``, predicting new ones."""
        coalitions = np.asarray(coalitions, dtype=bool)
        keys = [coalition.tobytes() for coalition in coalitions]
        new = [
            c for k, c in dict(zip(keys, coalitions, strict=True)).items() if k not in self._known
        ]
        step = 1 if self._per_input else self.batch_size
        for start in range(0, len(new), step):
            self._predict(new[start : start + step])
        if self.uncertainty not in self.full_values:
            msg = f"This representer gives only {list(self.full_values)}, not {self.uncertainty!r}."
            raise ValueError(msg)
        return np.array([self._known[key][self.uncertainty] for key in keys])
