# ruff: noqa: ANN401
"""The ProblyExplainer: explains the uncertainty of a model with Shapley interactions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from shapiq.explainer.base import Explainer
from shapiq.explainer.configuration import ValidApproximatorTypes, setup_approximator
from shapiq.game_theory.indices import is_empty_value_the_baseline

from .imputer import ProblyImputer
from .maskers import FeatureMasker, ImageMasker, Masker
from .measures import UnavailableUncertaintyError, class_probabilities
from .plot import player_images, resize_regions
from .representer import check_representer

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from shapiq.approximator.base import Approximator
    from shapiq.explainer.custom_types import ValidApproximationExplainerIndices
    from shapiq.interaction_values import InteractionValues

    from .measures import Task, UncertaintyKind

_TABULAR_NDIM = 2  # (n_samples, n_features)
_IMAGE_NDIM = 3  # (C, H, W) or (H, W, C)

__all__ = ["ProblyExplainer"]


class ProblyExplainer(Explainer):
    """Explain where the uncertainty of a model comes from.

    The players are the features, patches, nodes, ... of one input, as defined by the masker. The
    value of a coalition is the uncertainty of the model when only these players are present. The
    Shapley values or interactions of this game show which players raise or lower the uncertainty.

    The model is a probly representer, built with probly's pipeline: choose a method, then
    ``probly.representer.representer``. Every kind of representer works: samplers of random models
    (dropout, dropconnect, Bayesian, ...), ensembles, Laplace approximations, and representers of
    models that predict a distribution or credal set (evidential, conformal, ...).

    Examples:
        >>> from probly.method import dropout, ensemble
        >>> from probly.representer import representer
        >>> rep = representer(dropout(vit, p=0.1, shared_mask=True), num_samples=8)  # MC dropout
        >>> rep = representer(ensemble(vit, num_members=5))  # or an ensemble, ...
        >>> explainer = ProblyExplainer(rep, grid=3, index="k-SII", max_order=2)  # 3 x 3 regions
        >>> interaction_values = explainer.explain(pixel_values)  # (C, H, W)
        >>> explainer.plot(interaction_values, photo)

        The regions of an image are a ``grid``, patches of a ``patch_size`` or any ``regions``
        (e.g. superpixels). Tabular models need background ``data``, other data a ``masker``:

        >>> explainer = ProblyExplainer(rep, data=X_background, index="k-SII", max_order=2)
    """

    def __init__(
        self,
        model: Any,
        data: np.ndarray | None = None,
        *,
        masker: Masker | None = None,
        grid: int | tuple[int, int] | None = None,
        patch_size: int | tuple[int, int] | None = None,
        regions: np.ndarray | None = None,
        uncertainty: UncertaintyKind | Callable[[np.ndarray], np.ndarray] = "epistemic",
        task: Task = "classification",
        from_logits: bool | None = None,
        approximator: Literal["auto", "exact"] | ValidApproximatorTypes | Approximator = "auto",
        index: ValidApproximationExplainerIndices = "SV",
        max_order: int = 1,
        batch_size: int = 64,
        seed: int | None = 0,
        class_names: Sequence[str] | Mapping[int, str] | None = None,
        random_state: int | None = None,
        verbose: bool = False,
    ) -> None:
        """Initialize the explainer.

        Args:
            model: A ``probly.representer.Representer``, e.g.
                ``representer(dropout(model, p=0.1, shared_mask=True), num_samples=8)``.
            data: Background data for the baseline of absent players: a table
                ``(n_samples, n_features)``, or images. Not needed with a masker or for images,
                whose absent regions are ``0`` (the mean color of normalized inputs) without data.
            masker: Defines the players and what an absent player means. Chosen from ``data`` and
                the image options if not given.
            grid: Image mode: the players are the cells of a grid over the image, the same for
                every image size, e.g. ``3`` (3 x 3 = 9 players) or ``(rows, columns)``. Images are
                ``(C, H, W)`` as in torch, ``(H, W, C)`` or ``(H, W)``; see :class:`ImageMasker`.
            patch_size: Image mode, instead of ``grid``: patches with this side length in pixels
                (or ``(height, width)``), e.g. aligned with the tokens of a vision transformer.
            regions: Image mode, instead of ``grid``: the player of every pixel, an int array
                ``(height, width)``, e.g. superpixels.
            uncertainty: ``"total"``, ``"aleatoric"``, ``"epistemic"`` or a custom function.
            task: ``"classification"`` or ``"regression"``.
            from_logits: Whether classification outputs are logits. ``None`` detects it.
            approximator: ``"auto"``, ``"exact"``, an approximator name or object, as in
                :class:`~shapiq.TabularExplainer`.
            index: The interaction index, e.g. ``"SV"``, ``"k-SII"``, ``"FSII"``.
            max_order: The highest interaction order.
            batch_size: Number of coalitions passed to the model at once.
            seed: The seed of the random draws of the representer (torch) in every call, so that
                every coalition sees the same random models. Use dropout with
                ``shared_mask=True`` so that a prediction does not depend on its batch either.
                ``None`` draws new random models in every call.
            class_names: The names of the classes, shown with the prediction in the plots, e.g.
                ``weights.meta["categories"]`` of torchvision. Read from ``config.id2label`` of
                transformers models if not given; else the class index is shown.
            random_state: The seed of the approximator, i.e. which coalitions it samples. Set it
                to repeat a run. Not needed for ``approximator="exact"``.
            verbose: Whether to show a progress bar.

        Raises:
            TypeError: If the model is no probly representer.
            ValueError: If no masker is given and none can be chosen from the data, or more than
                one of ``grid``, ``patch_size`` and ``regions`` is given.
        """
        check_representer(model)
        image = {"grid": grid, "patch_size": patch_size, "regions": regions}
        image = {key: value for key, value in image.items() if value is not None}
        masker = masker or self._default_masker(data, image)
        imputer = ProblyImputer(
            model,
            masker,
            uncertainty=uncertainty,
            task=task,
            from_logits=from_logits,
            batch_size=batch_size,
            seed=seed,
            random_state=random_state,
            verbose=verbose,
        )
        super().__init__(imputer.model, None, None, index=index, max_order=max_order)
        self._imputer = imputer
        self._approximator_spec = approximator
        self._random_state = random_state
        self._task, self._from_logits = task, from_logits
        self._class_names = class_names if class_names is not None else _id2label(model)
        self._prediction: tuple[int, float] | None = None
        self._predicted = False

    @staticmethod
    def _default_masker(data: np.ndarray | None, image: dict[str, Any]) -> Masker:
        """Choose a masker: regions of images with an image option, else features of a table."""
        baseline = None if data is None else np.asarray(data).mean(axis=0)
        if image:
            return ImageMasker(**image, baseline=0.0 if baseline is None else baseline)
        if baseline is None:
            msg = "Pass a masker, grid (or patch_size, regions) for images, or data for tables."
            raise ValueError(msg)
        if baseline.ndim != 1:
            msg = "Data that is not a table (n_samples, n_features) needs a grid or a masker."
            raise ValueError(msg)
        return FeatureMasker(baseline=baseline)

    def explain_function(  # type: ignore[override]
        self, x: Any, budget: int | None = None, *, random_state: int | None = None
    ) -> InteractionValues:
        """Explain the uncertainty of one input.

        Args:
            x: The input, in the form the masker expects.
            budget: Number of coalitions to evaluate. Defaults to ``min(2**n_players, 2048)``.
                Ignored for ``approximator="exact"``.
            random_state: The seed of the approximator for this call. Defaults to the one of
                the explainer.

        Returns:
            The interaction values over the players.
        """
        self._fit(x)
        return self._approximate(budget, random_state)

    def explain_decomposition(
        self, x: Any, budget: int | None = None, *, random_state: int | None = None
    ) -> dict[str, InteractionValues]:
        """Explain the total, aleatoric and epistemic uncertainty of one input at once.

        The model predicts every coalition only once, and all three uncertainties come from these
        predictions: this costs about as much as one explanation instead of three, and gives the
        same values as three explanations with the same ``random_state``. All three use the same
        coalitions. With ``approximator="exact"`` (or any approximator that is linear in the game,
        e.g. the regression of Shapley values), every value of the total uncertainty is then
        exactly the sum of its aleatoric and epistemic value. The result fits
        :func:`~shapiq.plot.heatmap_plot`.

        Args:
            x: The input, in the form the masker expects.
            budget: Number of coalitions to evaluate. Defaults to ``min(2**n_players, 2048)``.
                Ignored for ``approximator="exact"``.
            random_state: The seed of the approximator for this call. Defaults to the one of the
                explainer, else one seed is drawn for all three.

        Returns:
            The interaction values of ``"total"``, ``"aleatoric"`` and ``"epistemic"``, of those
            that probly gives for the method (e.g. only ``"total"`` for DUQ).

        Example:
            >>> ivs = explainer.explain_decomposition(x)
            >>> heatmap_plot(ivs, value_label="uncertainty")
        """
        if random_state is None:
            random_state = self._random_state
        if random_state is None:  # one seed: the three explanations sample the same coalitions
            random_state = int(np.random.default_rng().integers(2**31))
        imputer = cast("ProblyImputer", self.imputer)
        chosen = imputer.uncertainty
        self._fit(x)
        try:
            explanations = {}
            for kind in ("total", "aleatoric", "epistemic"):
                try:
                    imputer.use_uncertainty(kind)
                    explanations[kind] = self._approximate(budget, random_state)
                except UnavailableUncertaintyError:
                    continue  # e.g. DUQ gives only a total uncertainty
        finally:
            imputer.use_uncertainty(chosen)
        return explanations

    def _fit(self, x: Any) -> None:
        """Set the input of the game."""
        self.imputer.fit(x)
        self._prediction, self._predicted = None, False

    def _approximate(self, budget: int | None, random_state: int | None) -> InteractionValues:
        """Explain the uncertainty of the fitted input with the approximator of the explainer."""
        n_players = self.imputer.n_players
        self._approximator = setup_approximator(
            self._approximator_spec,
            cast("ValidApproximationExplainerIndices", self.index),  # no Moebius or Fourier
            self.max_order,
            n_players,
            self._random_state if random_state is None else random_state,
        )
        if budget is None:
            budget = min(2**n_players, 2048)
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
    def prediction(self) -> tuple[int, float] | None:
        """The predicted class of the last explained input and its probability.

        The probability is the mean over the predictions of the representer (e.g. the samples of
        MC dropout or the members of an ensemble), for the whole input. ``None`` for regression
        or representations without class probabilities.
        """
        if not self._predicted:
            self._predicted = True
            probs = None
            if self._task == "classification":
                imputer = cast("ProblyImputer", self.imputer)
                probs = class_probabilities(imputer.predict_input(), from_logits=self._from_logits)
            if probs is not None:
                index = int(np.argmax(probs[0]))
                self._prediction = index, float(probs[0, index])
        return self._prediction

    def class_name(self, index: int) -> str:
        """The name of a class: from ``class_names``, else its index."""
        names = self._class_names
        try:
            return str(names[index]) if names is not None else f"class {index}"
        except (IndexError, KeyError):
            return f"class {index}"

    def prediction_text(self) -> str | None:
        """The prediction as text, e.g. ``"prediction: tabby cat (p = 87.3%)"``."""
        if self.prediction is None:
            return None
        index, probability = self.prediction
        return f"prediction: {self.class_name(index)} (p = {probability:.1%})"

    def _title(self, title: str | None) -> str | None:
        """The title of a plot together with the prediction."""
        parts = [part for part in (title, self.prediction_text()) if part]
        return "   |   ".join(parts) or None

    def _image_and_regions(self, image: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return the image to draw and the player of each of its pixels."""
        masker = cast("ProblyImputer", self.imputer).masker
        if not isinstance(masker, ImageMasker):
            msg = "plot and plot_network need images, i.e. an ImageMasker (grid, patch_size, ...)."
            raise TypeError(msg)
        x = np.asarray(self.imputer.x, dtype=float)
        regions = masker.player_regions(x)
        if image is None:  # the explained input, rescaled for display
            if x.ndim == _IMAGE_NDIM and masker._is_channels_first(x):  # noqa: SLF001
                x = np.moveaxis(x, 0, -1)
            if x.ndim == _IMAGE_NDIM and x.shape[-1] == 1:
                x = x[..., 0]
            image = ((x - x.min()) / (np.ptp(x) or 1.0) * 255).astype(np.uint8)
        image = np.asarray(image)
        return image, resize_regions(regions, *image.shape[:2])

    def plot(self, interaction_values: InteractionValues, image: Any = None, **kwargs: Any) -> Any:
        """Plot the effects of the regions on the uncertainty over the image.

        Args:
            interaction_values: The result of :meth:`explain`.
            image: The image to draw, ``(height, width[, 3])`` of any size, e.g. the original
                photo; the regions are scaled to it. Defaults to the last explained input,
                rescaled for display.
            **kwargs: Passed to :func:`shapiq.plot.image.image_plot`, e.g. ``top_k`` or ``title``.
                The predicted class and its probability are added to the title.

        Returns:
            The figure and the two axes of the plot.

        Raises:
            TypeError: If the players are no regions of an image.
        """
        from shapiq.plot.image import image_plot

        image, regions = self._image_and_regions(image)
        kwargs.setdefault("value_label", "uncertainty")
        kwargs["title"] = self._title(kwargs.get("title"))
        return image_plot(interaction_values, image, regions=regions, **kwargs)

    def plot_network(
        self,
        interaction_values: InteractionValues,
        image: Any = None,
        *,
        title: str | None = None,
        show: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Draw the network plot of shapiq with the numbered regions of the image.

        The image shows where the players are and each node shows its region. It needs
        interactions (``max_order=2``).

        Args:
            interaction_values: The result of :meth:`explain`.
            image: The image to draw, of any size. Defaults to the last explained input.
            title: A headline, shown with the prediction.
            show: Whether to show the plot.
            **kwargs: Passed to :meth:`shapiq.InteractionValues.plot_network`.

        Returns:
            The figure and the axis of the plot (or ``None`` if ``show=True``).
        """
        import matplotlib.pyplot as plt

        overview, crops = player_images(*self._image_and_regions(image))
        fig, ax = interaction_values.plot_network(
            center_image=overview, feature_image_patches=crops, show=False, **kwargs
        )
        headline = self._title(title)
        if headline:
            fig.suptitle(headline, x=0.02, ha="left", fontsize=12)
        if show:
            plt.show()
            return None
        return fig, ax

    def plot_heatmap(
        self,
        interaction_values: InteractionValues | Mapping[str, InteractionValues],
        *,
        title: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Draw the heatmap of shapiq, e.g. of :meth:`explain_decomposition`, with the prediction.

        Args:
            interaction_values: The result of :meth:`explain` or :meth:`explain_decomposition`.
            title: A headline, shown with the prediction.
            **kwargs: Passed to :func:`shapiq.plot.heatmap_plot`, e.g. ``sort`` or ``annotate``.

        Returns:
            The figure and the axes of the plot (or ``None`` if ``show=True``).
        """
        from shapiq.plot.heatmap import heatmap_plot

        kwargs.setdefault("value_label", "uncertainty")
        return heatmap_plot(interaction_values, title=self._title(title), **kwargs)


def _id2label(model: Any) -> Mapping[int, str] | None:
    """The class names of a transformers model inside a probly representer, if it has them.

    The model may be the predictor, a member of an ensemble, the model of a wrapper (e.g. a
    Laplace approximation) or a submodule of any of them.
    """
    predictor = getattr(model, "predictor", None)
    candidates = list(predictor) if isinstance(predictor, list | tuple) else [predictor]
    candidates += [getattr(candidate, "model", None) for candidate in candidates]
    for candidate in candidates:
        modules = candidate.modules() if hasattr(candidate, "modules") else [candidate]
        for part in modules:
            labels = getattr(getattr(part, "config", None), "id2label", None)
            if labels:
                return {int(key): str(value) for key, value in labels.items()}
    return None
