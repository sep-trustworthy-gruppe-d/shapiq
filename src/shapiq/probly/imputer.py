# ruff: noqa: ANN401
"""The ProblyImputer: a game whose value is the uncertainty of a model on a partly absent input."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from shapiq.imputer.base import Imputer

from .measures import (
    UnavailableUncertaintyError,
    uncertainty as compute_uncertainty,
)
from .representer import representer_predict_samples

if TYPE_CHECKING:
    from collections.abc import Callable

    from .maskers import Masker
    from .measures import Task, UncertaintyKind

__all__ = ["ProblyImputer"]


class ProblyImputer(Imputer):
    """A game whose value is the uncertainty of a model on a partly absent input.

    For a coalition, the masker removes the absent players from the input, the probly representer
    predicts it, and the uncertainty of this representation is the value. The number of players is
    read from the explained input, so inputs of different size (e.g. graphs) work.

    The model predicts every coalition of an input only once: the total, aleatoric and epistemic
    uncertainty of the predictions are all kept, so that switching the measure with
    :meth:`use_uncertainty` needs no further model calls.
    """

    def __init__(
        self,
        model: Any,
        masker: Masker,
        x: Any = None,
        *,
        uncertainty: UncertaintyKind | Callable[[np.ndarray], np.ndarray] = "epistemic",
        task: Task = "classification",
        from_logits: bool | None = None,
        empty_value: float | None = None,
        batch_size: int = 64,
        seed: int | None = 0,
        random_state: int | None = None,
        verbose: bool = False,
    ) -> None:
        """Initialize the imputer.

        Args:
            model: A probly representer, e.g.
                ``representer(dropout(model, p=0.1, shared_mask=True), num_samples=8)``.
            masker: Defines the players and what an absent player means.
            x: The explained input (can be set later with :meth:`fit`).
            uncertainty: ``"total"``, ``"aleatoric"``, ``"epistemic"`` or a custom function.
            task: ``"classification"`` or ``"regression"``.
            from_logits: Whether classification outputs are logits. ``None`` detects it.
            empty_value: Value of the coalition without players. ``None`` evaluates the model on the
                fully masked input, or uses ``0`` if the masker cannot produce one.
            batch_size: Number of coalitions passed to the model at once.
            seed: The seed of the random draws of the representer (torch) in every call, so that
                every coalition sees the same random models. ``None`` draws new ones every call.
            random_state: Kept for the interface of shapiq's imputers. This imputer draws no random
                numbers itself.
            verbose: Whether to show a progress bar.
        """
        self.representer, self.masker = model, masker
        # batch -> (n_samples, n_inputs, n_outputs), or a probly representation per batch
        self._predict_samples = representer_predict_samples(model, seed)
        self.uncertainty, self.task, self.from_logits = uncertainty, task, from_logits
        self.batch_size = batch_size
        self.seed = seed
        self._per_input: bool | None = None  # whether a prediction depends on its batch
        self._empty_value = 0.0 if empty_value is None and not masker.empty_ok else empty_value
        self._x: Any = None
        self._known: dict[bytes, dict[object, float]] = {}  # coalition -> uncertainty per kind
        super().__init__(
            self._predict_samples,
            np.zeros((1, 1)),  # background data of the base class, unused
            None,
            sample_size=1,
            random_state=random_state,
            verbose=verbose,
        )
        if x is not None:
            self.fit(x)

    def _n_players(self) -> int:
        return 1  # placeholder: fit() reads the number of players from the input

    @property
    def x(self) -> Any:
        """The explained input."""
        if self._x is None:
            msg = "The imputer has not been fitted yet."
            raise AttributeError(msg)
        return self._x

    def fit(self, x: Any) -> ProblyImputer:
        """Set the explained input, its number of players and the value of the empty coalition."""
        n_players = self.masker.n_players(x)
        if n_players < 1:
            msg = "The input has no players."
            raise ValueError(msg)
        self._x, self.n_players = x, int(n_players)
        self._known = {}  # the uncertainties of the last input are not those of this one
        # Game sized these at init; resize them
        self.empty_coalition = np.zeros(self.n_players, dtype=bool)
        self.grand_coalition = np.ones(self.n_players, dtype=bool)
        self._reset_values()
        return self

    def predict_input(self) -> Any:
        """Return the representation of the explained input with all players present."""
        full = self.masker.mask(self.x, np.ones(self.n_players, dtype=bool))
        return self._predict_samples(self.masker.collate([full]))

    def use_uncertainty(
        self, uncertainty: UncertaintyKind | Callable[[np.ndarray], np.ndarray]
    ) -> ProblyImputer:
        """Switch the uncertainty measure of the game for the explained input.

        The uncertainties of the coalitions predicted so far are reused, so a switch between
        ``"total"``, ``"aleatoric"`` and ``"epistemic"`` calls the model for no coalition again.

        Args:
            uncertainty: ``"total"``, ``"aleatoric"``, ``"epistemic"`` or a custom function.

        Returns:
            The imputer.
        """
        self.uncertainty = uncertainty
        if self._x is not None:
            self._reset_values()
        return self

    def _reset_values(self) -> None:
        """Compute the value of the empty coalition and drop the values derived from the old one."""
        self._empty_coalition_value_property = self._grand_coalition_value_property = None
        self.game_values = {}
        try:
            empty = self.value_function(np.zeros((1, self.n_players), bool))[0]
        except UnavailableUncertaintyError:  # raised again where this uncertainty is needed
            empty = np.nan
        self.empty_prediction = float(empty)
        self.normalization_value = self.empty_prediction

    def _kinds(self) -> tuple[object, ...]:
        """The measures computed from every prediction: all three, or the custom function."""
        if callable(self.uncertainty):
            return (self.uncertainty,)
        return ("total", "aleatoric", "epistemic")

    def _uncertainties(self, batch: Any, n_inputs: int) -> dict[object, np.ndarray]:
        """Predict a batch once and return every measure of :meth:`_kinds` that probly gives."""
        predictions = self._predict_samples(batch)
        uncertainties = {}
        for kind in self._kinds():
            try:
                out = compute_uncertainty(
                    predictions,
                    cast("UncertaintyKind | Callable[[np.ndarray], np.ndarray]", kind),
                    self.task,
                    from_logits=self.from_logits,
                )
            except UnavailableUncertaintyError:
                if kind == self.uncertainty:
                    raise
                continue  # probly gives this kind not for the method: keep the others
            if len(out) != n_inputs:
                msg = f"The representer returned {len(out)} inputs for a batch of {n_inputs}."
                raise ValueError(msg)
            uncertainties[kind] = out
        return uncertainties

    def _depends_on_batch(self) -> bool:
        """Whether a prediction depends on the other inputs of its batch; checked once.

        Some methods draw random numbers per input, e.g. SNGP or a Laplace approximation with
        ``pred_type="glm"``: then the same input gets other random draws at another place in the
        batch. With a seed, every call draws the same numbers, so such representers are called
        with one coalition at a time, which keeps the game exact but is slower. Checked with the
        explained input twice in one batch and alone.
        """
        if self._per_input is None:
            self._per_input = False
            if self.seed is not None and self.batch_size > 1:
                full = self.masker.mask(self.x, np.ones(self.n_players, dtype=bool))
                together = self._uncertainties(self.masker.collate([full, full]), 2)
                alone = self._uncertainties(self.masker.collate([full]), 1)
                self._per_input = not all(
                    np.allclose(values, alone[kind][0], rtol=1e-3, atol=1e-5)
                    for kind, values in together.items()
                )
            if self._per_input:
                warnings.warn(
                    "The predictions of this representer depend on the other inputs of their "
                    "batch (e.g. random draws per input, as in SNGP). Every coalition is "
                    "predicted alone, which keeps the explanation exact but is slower.",
                    stacklevel=4,
                )
        return self._per_input

    def value_function(self, coalitions: np.ndarray) -> np.ndarray:
        """Return the uncertainty of the model for each coalition (``(n_coalitions, n_players)``).

        Coalitions predicted before for this input are not predicted again.
        """
        coalitions = np.asarray(coalitions, dtype=bool)
        values = np.zeros(len(coalitions))
        keys = [np.packbits(coalition).tobytes() for coalition in coalitions]
        todo = []
        for i, key in enumerate(keys):
            if self._empty_value is not None and not coalitions[i].any():
                values[i] = self._empty_value
            elif self.uncertainty in self._known.get(key, {}):
                values[i] = self._known[key][self.uncertainty]
            else:
                todo.append(i)
        first: dict[bytes, int] = {}  # a coalition asked twice is predicted once
        for i in todo:
            first.setdefault(keys[i], i)
        new = list(first.values())
        step = 1 if new and self._depends_on_batch() else self.batch_size
        for start in range(0, len(new), step):
            rows = new[start : start + step]
            batch = self.masker.collate([self.masker.mask(self.x, coalitions[i]) for i in rows])
            for kind, out in self._uncertainties(batch, len(rows)).items():
                for i, value in zip(rows, out, strict=True):
                    self._known.setdefault(keys[i], {})[kind] = float(value)
        for i in todo:
            values[i] = self._known[keys[i]][self.uncertainty]
        return values
