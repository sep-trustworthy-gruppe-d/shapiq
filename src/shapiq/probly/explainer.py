# ruff: noqa: ANN401
"""The ProblyExplainer: explains the uncertainty of a model with Shapley interactions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from shapiq.explainer.base import Explainer
from shapiq.explainer.configuration import ValidApproximatorTypes, setup_approximator
from shapiq.game_theory.indices import is_empty_value_the_baseline
from shapiq.interaction_values import InteractionValues
from shapiq.plot import effects_plot, heatmap_plot, image_plot

from .imputer import ProblyImputer
from .maskers import FeatureMasker, ImageMasker, Masker
from .measures import KINDS
from .plot import player_crops, resize_regions

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from shapiq.approximator.base import Approximator
    from shapiq.explainer.custom_types import ValidApproximationExplainerIndices

    from .imputer import ValueKind
    from .measures import Task

__all__ = ["ProblyExplainer"]


class ProblyExplainer(Explainer):
    """Explain where the uncertainty of a model comes from.

    The players are the features, regions, ... of one input, as defined by the masker. The value
    of a coalition is the uncertainty of the model when only these players are present, so the
    Shapley values or interactions show which players raise or lower the uncertainty. The model is
    a probly representer of any kind: samplers (dropout, Bayesian, ...), ensembles, Laplace
    approximations, and models that predict a distribution or credal set.

    Examples:
        >>> rep = representer(dropout(model, p=0.1, shared_mask=True), num_samples=32)
        >>> explainer = ProblyExplainer(rep, data=X_train)  # a table: every column is a player
        >>> explainer.plot(explainer.explain(x))
        >>> masker = ImageMasker(grid=3)  # an image: 3 x 3 regions are the players
        >>> explainer = ProblyExplainer(rep, masker=masker, index="k-SII", max_order=2)
        >>> explainer.plot(explainer.explain(pixel_values), photo)
    """

    def __init__(
        self,
        model: Any,
        data: Any = None,
        *,
        masker: Masker | None = None,
        uncertainty: ValueKind = "epistemic",
        task: Task = "classification",
        approximator: Literal["auto", "exact"] | ValidApproximatorTypes | Approximator = "auto",
        index: ValidApproximationExplainerIndices = "SV",
        max_order: int = 1,
        batch_size: int = 64,
        seed: int = 0,
        random_state: int | None = None,
        verbose: bool = False,
        class_names: Sequence[str] | Mapping[int, str] | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> None:
        """Initialize the explainer.

        Args:
            model: A ``probly.representer.Representer``, e.g.
                ``representer(dropout(model, p=0.1, shared_mask=True), num_samples=32)``. With few
                samples, the values depend much on the seed (see :meth:`explain_over_seeds`).
            data: Tables: background data ``(n_samples, n_features)``, an array or a
                ``pandas.DataFrame``. Absent features take its mean.
            masker: Instead of ``data``, defines the players and what an absent player means.
            uncertainty: ``"total"``, ``"aleatoric"``, ``"epistemic"`` or ``"probability"`` (the
                mean probability of the predicted class, i.e. the prediction itself).
            task: ``"classification"`` or ``"regression"``.
            approximator: ``"auto"``, ``"exact"``, an approximator name or object.
            index: The interaction index, e.g. ``"SV"``, ``"k-SII"``, ``"FSII"``.
            max_order: The highest interaction order.
            batch_size: Number of coalitions passed to the model at once.
            seed: The torch seed of every call, so that every coalition sees the same random models.
            random_state: The seed of the approximator, i.e. which coalitions it samples. ``None``
                means ``0``, or the state of a given approximator object.
            verbose: Whether to show a progress bar, which evaluates the coalitions one by one.
            class_names: The class names for the plots, else the class index.
            feature_names: The names of the players for the plots. Defaults to the columns of
                ``data`` if it is a ``pandas.DataFrame``, else the player index.

        Raises:
            TypeError: If the model is no probly representer.
            ValueError: If not exactly one of ``data`` and ``masker`` is given.
        """
        if (data is None) == (masker is None):
            msg = "Pass either data (tables) or a masker, e.g. ImageMasker(grid=3) for images."
            raise ValueError(msg)
        if masker is None:
            masker = FeatureMasker(baseline=np.mean(np.asarray(data), axis=0))
            if feature_names is None and hasattr(data, "columns"):
                feature_names = [str(name) for name in data.columns]
        super().__init__(model, index=index, max_order=max_order)
        self._imputer = ProblyImputer(
            model, masker, uncertainty=uncertainty, task=task, batch_size=batch_size, seed=seed
        )
        self._imputer.verbose = verbose
        self._approximator_spec = approximator
        self._random_state = random_state
        self.class_names, self.feature_names = class_names, feature_names

    @property
    def _game(self) -> ProblyImputer:
        return cast("ProblyImputer", self.imputer)

    def set_random_state(self, random_state: int | None = None) -> None:
        """Set the seed of the approximator (``None`` keeps it), created for every explanation."""
        if random_state is not None:
            self._random_state = random_state

    def explain_function(  # type: ignore[override]
        self, x: Any, budget: int | None = None, *, random_state: int | None = None
    ) -> InteractionValues:
        """Explain the uncertainty of one input.

        Args:
            x: The input, in the form the masker expects.
            budget: Number of coalitions to evaluate. Defaults to ``min(2**n_players, 2048)``.
            random_state: The seed of the approximator from now on. ``None`` keeps the current one.

        Returns:
            The interaction values over the players.
        """
        self.set_random_state(random_state)
        self._game.fit(x)
        return self._approximate(budget)

    def explain_decomposition(
        self,
        x: Any,
        budget: int | None = None,
        *,
        random_state: int | None = None,
        probability: bool = False,
    ) -> dict[str, InteractionValues]:
        """Explain the total, aleatoric and epistemic uncertainty of one input at once.

        Every coalition is predicted only once and all three come from these predictions: about
        the cost of one explanation. With a linear approximator (e.g. ``"exact"``), total =
        aleatoric + epistemic for every value. :meth:`plot_heatmap` compares them.

        Args:
            x: The input, in the form the masker expects.
            budget: Number of coalitions to evaluate. Defaults to ``min(2**n_players, 2048)``.
            random_state: The seed of the approximator from now on. ``None`` keeps the current one.
            probability: Whether to explain the probability of the predicted class as well.

        Returns:
            The interaction values by kind, those that probly gives for the method (e.g. only
            ``"total"`` for DUQ).
        """
        self.set_random_state(random_state)
        game = self._game.fit(x)
        chosen = game.uncertainty
        kinds = [k for k in game.full_values if probability or k != "probability"]
        explanations = {}
        try:
            for kind in kinds:
                game.use_uncertainty(cast("ValueKind", kind))
                explanations[kind] = self._approximate(budget)
        finally:
            game.use_uncertainty(chosen)
        return explanations

    def explain_over_seeds(
        self,
        x: Any,
        budget: int | None = None,
        *,
        n_seeds: int = 5,
        random_state: int | None = None,
    ) -> tuple[InteractionValues, InteractionValues]:
        """Explain one input with the random models of several seeds: mean and spread.

        With few samples, the random models of one seed decide much of an explanation: a value
        whose spread is as large as itself says little.

        Args:
            x: The input, in the form the masker expects.
            budget: Number of coalitions to evaluate per seed.
            n_seeds: The number of seeds ``0, 1, ...`` of the representer, at least 2.
            random_state: The seed of the approximator from now on. ``None`` keeps the current one.

        Returns:
            The mean and the standard deviation of the interaction values over the seeds.

        Raises:
            ValueError: If ``n_seeds`` is below 2.
        """
        if n_seeds < 2:
            msg = "explain_over_seeds needs at least two seeds."
            raise ValueError(msg)
        self.set_random_state(random_state)
        game = self._game.fit(x)
        seed = game.seed
        runs = []
        try:
            for run_seed in range(n_seeds):
                game.use_seed(run_seed)
                runs.append(self._approximate(budget))
        finally:
            game.use_seed(seed)
        keys = list(dict.fromkeys(key for run in runs for key in run.interaction_lookup))
        values = np.array([[*(run[key] for key in keys), run.baseline_value] for run in runs])

        def summary(numbers: np.ndarray) -> InteractionValues:
            first = runs[0]
            return InteractionValues(
                values=dict(zip(keys, map(float, numbers[:-1]), strict=True)),
                index=first.index,
                max_order=first.max_order,
                min_order=first.min_order,
                n_players=first.n_players,
                baseline_value=float(numbers[-1]),
                estimated=first.estimated,
                estimation_budget=first.estimation_budget,
            )

        return summary(values.mean(axis=0)), summary(values.std(axis=0, ddof=1))

    def _approximate(self, budget: int | None) -> InteractionValues:
        """Explain the fitted input with the approximator of the explainer."""
        n_players = self.imputer.n_players
        self._approximator = setup_approximator(
            self._approximator_spec,
            cast("ValidApproximationExplainerIndices", self.index),  # no Moebius or Fourier
            self.max_order,
            n_players,
            self._random_state or 0,
        )
        if self._random_state is not None:  # also for a given approximator object
            self.approximator.set_random_state(random_state=self._random_state)
        budget = min(2**n_players, 2048) if budget is None else budget
        interaction_values = self.approximator(budget=budget, game=self.imputer)
        interaction_values.baseline_value = self.baseline_value
        if is_empty_value_the_baseline(interaction_values.index):
            interaction_values[()] = interaction_values.baseline_value
        return interaction_values

    @property
    def baseline_value(self) -> float:
        """The uncertainty without any player (for the last explained input)."""
        return self.imputer.empty_prediction

    @property
    def prediction(self) -> tuple[str, float] | None:
        """The predicted class of the last explained input and its mean probability.

        ``None`` for regression or representations without class probabilities.
        """
        target = self._game.target
        if target is None:
            return None
        name = f"class {target}" if self.class_names is None else str(self.class_names[target])
        return name, self._game.full_values["probability"]

    def _value_label(self, kind: str) -> str:
        """What the values explain, for the axes of the plots."""
        return (
            f"p({self.prediction[0]})"
            if kind == "probability" and self.prediction
            else "uncertainty"
        )

    def _image_and_regions(self, masker: ImageMasker, image: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return the image to draw (default: the explained input) and the player of its pixels."""
        x = np.asarray(self.imputer.x)
        if image is None:  # rescaled for display, channels last
            image = ((x - x.min()) / (np.ptp(x) or 1.0) * 255).astype(np.uint8)
            if image.ndim > 2:
                image = image[0] if len(image) == 1 else np.moveaxis(image, 0, -1)
        image = np.asarray(image)
        return image, resize_regions(masker.player_regions(x), *image.shape[:2])

    def plot(self, interaction_values: InteractionValues, image: Any = None, **kwargs: Any) -> Any:
        """Plot the strongest effects: over the image, or as bars for other data.

        Args:
            interaction_values: The result of :meth:`explain`.
            image: Images: the image to draw, of any size (e.g. the original photo). Defaults to
                the explained input.
            **kwargs: Passed to :func:`~shapiq.plot.image_plot` or
                :func:`~shapiq.plot.effects_plot`, e.g. ``top_k``, ``title``, the ``spread`` of
                :meth:`explain_over_seeds`, or ``prediction=None`` to hide the predicted class.

        Returns:
            The figure and the axes of the plot.
        """
        kwargs = {
            "value_label": self._value_label(self._game.uncertainty),
            "prediction": self.prediction,
            "feature_names": self.feature_names,
            **kwargs,
        }
        masker = self._game.masker
        if not isinstance(masker, ImageMasker):
            return effects_plot(interaction_values, **kwargs)
        image, regions = self._image_and_regions(masker, image)
        return image_plot(interaction_values, image, regions=regions, **kwargs)

    def plot_heatmap(
        self,
        interaction_values: InteractionValues | Mapping[str, InteractionValues],
        image: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Draw all pairwise interactions, e.g. of a decomposition side by side.

        Args:
            interaction_values: The result of :meth:`explain` or :meth:`explain_decomposition`.
            image: Images: the image whose regions label the rows and columns, of any size.
                Defaults to the explained input.
            **kwargs: Passed to :func:`~shapiq.plot.heatmap_plot`, e.g. ``sort`` or ``title``.

        Returns:
            The figure and the axes of the plot (or ``None`` if ``show=True``).
        """
        chosen = self._game.uncertainty
        label: Any = self._value_label(chosen)
        if isinstance(interaction_values, dict):  # other names (e.g. "mean"): the chosen value
            known = (*KINDS, "probability")
            label = {
                str(k): self._value_label(str(k) if k in known else chosen)
                for k in interaction_values
            }
            # a probability has another scale than an entropy
            kwargs.setdefault("share_scale", "probability" not in interaction_values)
        kwargs = {
            "value_label": label,
            "prediction": self.prediction,
            "feature_names": self.feature_names,
            **kwargs,
        }
        masker = self._game.masker
        if isinstance(masker, ImageMasker):
            crops = player_crops(*self._image_and_regions(masker, image))
            kwargs.setdefault("feature_images", crops)
        return heatmap_plot(interaction_values, **kwargs)
