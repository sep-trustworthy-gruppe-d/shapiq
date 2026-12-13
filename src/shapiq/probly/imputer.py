# ruff: noqa: ANN401
"""The ProblyImputer: a game whose value is the uncertainty of a model on a partly absent input."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from shapiq.imputer.base import Imputer

from .measures import (
    UnavailableUncertaintyError,
    class_probabilities,
    uncertainty as compute_uncertainty,
)
from .representer import representer_predict_samples

if TYPE_CHECKING:
    from collections.abc import Callable

    from .maskers import Masker
    from .measures import Task, UncertaintyKind, ValueKind

__all__ = ["ProblyImputer"]


class ProblyImputer(Imputer):
    """A game whose value is the uncertainty of a model on a partly absent input.

    For a coalition, the masker removes the absent players, the probly representer predicts the
    input, and the uncertainty of the predictions is the value. The number of players is read from
    the explained input. Every coalition is predicted only once: all uncertainties of the
    predictions are kept, so :meth:`use_uncertainty` needs no further model calls. With
    ``uncertainty="probability"`` the value is the mean probability of one class instead.
    """

    def __init__(
        self,
        model: Any,
        masker: Masker,
        x: Any = None,
        *,
        uncertainty: ValueKind | Callable[[np.ndarray], np.ndarray] = "epistemic",
        task: Task = "classification",
        from_logits: bool | None = None,
        empty_value: float | None = None,
        batch_size: int = 64,
        seed: int | None = 0,
        target_class: int | None = None,
        random_state: int | None = None,
        verbose: bool = False,
    ) -> None:
        """Initialize the imputer.

        Args:
            model: A probly representer, e.g.
                ``representer(dropout(model, p=0.1, shared_mask=True), num_samples=8)``.
            masker: Defines the players and what an absent player means.
            x: The explained input (can be set later with :meth:`fit`).
            uncertainty: ``"total"``, ``"aleatoric"``, ``"epistemic"``, ``"probability"`` (the mean
                probability of ``target_class``) or a custom function.
            task: ``"classification"`` or ``"regression"``.
            from_logits: Whether classification outputs are logits. ``None`` detects it.
            empty_value: Value of the empty coalition. ``None`` predicts the fully masked input,
                or uses ``0`` if the masker cannot produce one.
            batch_size: Number of coalitions passed to the model at once.
            seed: The torch seed of every call, so that every coalition sees the same random
                models. ``None`` draws new ones every call.
            target_class: The class of ``uncertainty="probability"``. ``None`` takes the class
                predicted for the whole input.
            random_state: Kept for the interface of shapiq's imputers (unused).
            verbose: Whether to show a progress bar.
        """
        self.representer, self.masker = model, masker
        self._predict_samples = representer_predict_samples(model, seed)
        self.uncertainty, self.task, self.from_logits = uncertainty, task, from_logits
        self.batch_size, self.seed, self.target_class = batch_size, seed, target_class
        self.with_probability = False  # also keep the probability while predicting
        self._full: Any = None  # the prediction of the whole input
        self._target: int | None = None
        self._per_input: bool | None = None  # whether a prediction depends on its batch
        self._empty_value = 0.0 if empty_value is None and not masker.empty_ok else empty_value
        self._x: Any = None
        self._fitted_target: int | None = None
        self._known: dict[bytes, dict[object, float]] = {}  # coalition -> value per kind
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
        """Set the explained input, its number of players and the value of the empty coalition.

        The predictions of the same input are kept (with a seed and the same ``target_class``),
        so that e.g. :meth:`~ProblyExplainer.explain` and a decomposition predict it only once.
        """
        n_players = self.masker.n_players(x)
        if n_players < 1:
            msg = "The input has no players."
            raise ValueError(msg)
        same = (
            self.seed is not None
            and self._x is not None
            and int(n_players) == self.n_players
            and self._fitted_target == self.target_class
            and _same_input(x, self._x)
        )
        self._x, self.n_players, self._fitted_target = x, int(n_players), self.target_class
        if not same:
            self._clear()
        self.empty_coalition = np.zeros(self.n_players, dtype=bool)
        self.grand_coalition = np.ones(self.n_players, dtype=bool)
        self._reset_values()
        return self

    def _clear(self) -> None:
        """Forget the predictions of the explained input."""
        self._known, self._full, self._target = {}, None, None

    def predict_input(self) -> Any:
        """Return the representation of the explained input with all players present."""
        if self._full is None:
            full = self.masker.mask(self.x, self.grand_coalition)
            self._full = self._predict_samples(self.masker.collate([full]))
        return self._full

    def _class_probabilities(self, predictions: Any) -> np.ndarray:
        """The mean class probabilities per input; raises if the representer gives none."""
        probs = None
        if self.task == "classification":
            probs = class_probabilities(predictions, from_logits=self.from_logits)
        if probs is None:
            msg = (
                "uncertainty='probability' needs class probabilities, which this representer "
                "does not give (e.g. regression or DUQ)."
            )
            raise UnavailableUncertaintyError(msg)
        return probs

    @property
    def target(self) -> int:
        """The class of ``uncertainty="probability"``: ``target_class`` or the predicted class."""
        if self.target_class is not None:
            return int(self.target_class)
        if self._target is None:
            self._target = int(np.argmax(self._class_probabilities(self.predict_input())[0]))
        return self._target

    def use_seed(self, seed: int | None) -> ProblyImputer:
        """Draw the random models from another seed and compute the values of the input anew."""
        self.seed = seed
        self._predict_samples = self.model = representer_predict_samples(self.representer, seed)
        self._clear()
        if self._x is not None:
            self.fit(self._x)
        return self

    def use_uncertainty(
        self, uncertainty: ValueKind | Callable[[np.ndarray], np.ndarray]
    ) -> ProblyImputer:
        """Switch the measure of the game; the coalitions predicted so far are reused."""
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
        self.empty_prediction = self.normalization_value = float(empty)

    def _kinds(self) -> tuple[object, ...]:
        """The measures computed from every prediction: all of them, or the custom function."""
        if callable(self.uncertainty):
            return (self.uncertainty,)
        probability = self.uncertainty == "probability" or self.with_probability
        return ("total", "aleatoric", "epistemic") + (("probability",) if probability else ())

    def _uncertainties(self, batch: Any, n_inputs: int) -> dict[object, np.ndarray]:
        """Predict a batch once and return every measure of :meth:`_kinds` that probly gives."""
        predictions = self._predict_samples(batch)
        uncertainties = {}
        for kind in self._kinds():
            try:
                if kind == "probability":
                    out = self._class_probabilities(predictions)[:, self.target]
                else:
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
        """Whether a prediction depends on the other inputs of its batch (e.g. SNGP); checked once.

        Such representers draw random numbers per input, so they are called with one coalition at a
        time. Checked with a seed only, with the explained input twice in one batch and alone.
        """
        if self.seed is None or self.batch_size <= 1:  # cannot be checked: new draws every call
            return False
        if self._per_input is None:
            full = self.masker.mask(self.x, self.grand_coalition)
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
        """Return the value of every coalition ``(n_coalitions, n_players)``, predicting new ones."""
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


def _same_input(a: Any, b: Any) -> bool:
    """Whether two inputs are the same: equal arrays, else the same object."""
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    return a is b
