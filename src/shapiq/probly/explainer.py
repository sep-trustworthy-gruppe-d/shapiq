# ruff: noqa: ANN401
"""The ProblyExplainer: explains the uncertainty of a model with Shapley interactions."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from shapiq.explainer.base import Explainer
from shapiq.explainer.configuration import ValidApproximatorTypes, setup_approximator
from shapiq.game_theory.indices import is_empty_value_the_baseline

from .imputer import ProblyImputer
from .maskers import FeatureMasker, ImageMasker, Masker, TokenMasker
from .measures import UnavailableUncertaintyError
from .plot import player_images, resize_regions
from .representer import check_representer

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from shapiq.approximator.base import Approximator
    from shapiq.explainer.custom_types import ValidApproximationExplainerIndices
    from shapiq.interaction_values import InteractionValues

    from .measures import Task, ValueKind

_IMAGE_NDIM = 3  # (C, H, W) or (H, W, C)
_FEW_SAMPLES = 8  # below, the values depend much on the random models of one seed

__all__ = ["ProblyExplainer"]


class ProblyExplainer(Explainer):
    """Explain where the uncertainty of a model comes from.

    The players are the features, regions, ... of one input, as defined by the masker. The value
    of a coalition is the uncertainty of the model when only these players are present, so the
    Shapley values or interactions show which players raise or lower the uncertainty. The model is
    a probly representer of any kind: samplers (dropout, Bayesian, ...), ensembles, Laplace
    approximations, and models that predict a distribution or credal set.

    Examples:
        >>> rep = representer(dropout(vit, p=0.1, shared_mask=True), num_samples=8)
        >>> explainer = ProblyExplainer(rep, grid=3, index="k-SII", max_order=2)  # 3 x 3 regions
        >>> explainer.plot(explainer.explain(pixel_values), photo)
        >>> explainer = ProblyExplainer(rep, data=X_background)  # tables need background data
        >>> explainer.plot(explainer.explain(x))  # the strongest features, named by the columns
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
        superpixels: int | None = None,
        mask: Literal["pixels", "tokens"] = "pixels",
        uncertainty: ValueKind | Callable[[np.ndarray], np.ndarray] = "epistemic",
        task: Task = "classification",
        from_logits: bool | None = None,
        approximator: Literal["auto", "exact"] | ValidApproximatorTypes | Approximator = "auto",
        index: ValidApproximationExplainerIndices = "SV",
        max_order: int = 1,
        batch_size: int = 64,
        seed: int | None = 0,
        target_class: int | None = None,
        class_names: Sequence[str] | Mapping[int, str] | None = None,
        feature_names: Sequence[str] | None = None,
        groups: Mapping[str, Sequence[str | int]] | None = None,
        random_state: int | None = None,
        verbose: bool = False,
    ) -> None:
        """Initialize the explainer.

        Args:
            model: A ``probly.representer.Representer``, e.g.
                ``representer(dropout(model, p=0.1, shared_mask=True), num_samples=8)``.
            data: Background data for the baseline of absent players (tables). Images use ``0``,
                the mean color of normalized inputs, without data.
            masker: Defines the players and what an absent player means. Chosen from ``data`` and
                the image options if not given.
            grid: Images: the cells of a grid, e.g. ``3`` (9 players) or ``(rows, columns)``.
                Images are ``(C, H, W)``, ``(H, W, C)`` or ``(H, W)``; see :class:`ImageMasker`.
            patch_size: Images, instead of ``grid``: patches of this side length in pixels.
            regions: Images, instead of ``grid``: the player of every pixel ``(height, width)``.
            superpixels: Images, instead of ``grid``: this many SLIC superpixels of every image,
                which follow the edges of the objects (needs scikit-image).
            mask: What an absent region of an image is: ``"pixels"`` takes the baseline (any
                model), ``"tokens"`` the mask token of a vision transformer (:class:`TokenMasker`),
                so the model sees no gray patches. Defaults to ``"pixels"``.
            uncertainty: ``"total"``, ``"aleatoric"``, ``"epistemic"``, ``"probability"`` (the
                mean probability of ``target_class``, i.e. the prediction) or a custom function.
            task: ``"classification"`` or ``"regression"``.
            from_logits: Whether classification outputs are logits. ``None`` detects it.
            approximator: ``"auto"``, ``"exact"``, an approximator name or object.
            index: The interaction index, e.g. ``"SV"``, ``"k-SII"``, ``"FSII"``.
            max_order: The highest interaction order.
            batch_size: Number of coalitions passed to the model at once.
            seed: The torch seed of every call, so that every coalition sees the same random
                models (with dropout ``shared_mask=True``). ``None`` draws new ones every call.
            target_class: The class of ``uncertainty="probability"``. ``None`` takes the
                predicted class.
            class_names: The class names for the plots, else ``config.id2label`` of transformers
                models, else the class index.
            feature_names: Tables: the names of the columns for the plots. Defaults to the columns
                of ``data`` if it is a ``pandas.DataFrame``, else the column index.
            groups: Tables: columns that are one player, by name or index, e.g. the one-hot
                columns of a category: ``{"color": ["color_red", "color_blue"]}``. The other
                columns stay players of their own.
            random_state: The seed of the approximator, i.e. which coalitions it samples.
            verbose: Whether to show a progress bar.

        Raises:
            TypeError: If the model is no probly representer.
            ValueError: If no masker can be chosen, or the image options contradict each other.
        """
        check_representer(model)
        n_samples = getattr(model, "num_samples", None)
        if isinstance(n_samples, int) and n_samples < _FEW_SAMPLES:
            warnings.warn(
                f"The representer draws only {n_samples} samples: the values depend much on the "
                f"seed. Use num_samples >= {_FEW_SAMPLES}, or explain_over_seeds to see the spread.",
                stacklevel=2,
            )
        image = {"grid": grid, "patch_size": patch_size, "regions": regions}
        image["superpixels"] = superpixels
        image = {key: value for key, value in image.items() if value is not None}
        if mask not in ("pixels", "tokens"):
            msg = f"mask must be 'pixels' or 'tokens', got {mask!r}."
            raise ValueError(msg)
        if mask == "tokens":
            if masker is not None and not isinstance(masker, TokenMasker):
                msg = "mask='tokens' needs no masker, or a TokenMasker."
                raise ValueError(msg)
            if masker is None and ("patch_size" in image or not image):
                msg = (
                    "mask='tokens' needs grid, regions or superpixels; the tokens are the patches."
                )
                raise ValueError(msg)
            masker = masker or TokenMasker(**image)
        if feature_names is None and hasattr(data, "columns"):  # a pandas DataFrame
            feature_names = data.columns
        if feature_names is not None:
            feature_names = [str(name) for name in feature_names]
        players = None
        if groups is not None:
            if data is None:
                msg = "groups are columns of a table: pass the table as data."
                raise ValueError(msg)
            players, feature_names = _group_players(groups, feature_names, np.shape(data)[-1])
        masker = masker or self._default_masker(data, image, players)
        if isinstance(masker, TokenMasker) and masker.token_size is None:
            masker.token_size = _token_size(model)
        imputer = ProblyImputer(
            model,
            masker,
            uncertainty=uncertainty,
            task=task,
            from_logits=from_logits,
            batch_size=batch_size,
            seed=seed,
            target_class=target_class,
            random_state=random_state,
            verbose=verbose,
        )
        super().__init__(imputer.model, None, None, index=index, max_order=max_order)
        self._imputer = imputer
        self._approximator_spec = approximator
        self._random_state = random_state
        self._task = task
        self._class_names = class_names if class_names is not None else _id2label(model)
        self.feature_names = feature_names
        self._prediction: tuple[int, float] | None = None
        self._predicted = False
        self._tokens_checked = False

    @staticmethod
    def _default_masker(
        data: np.ndarray | None, image: dict[str, Any], groups: np.ndarray | None = None
    ) -> Masker:
        """Choose a masker: regions of images with an image option, else features of a table."""
        baseline = None if data is None else np.asarray(data).mean(axis=0)
        if image:
            return ImageMasker(**image, baseline=0.0 if baseline is None else baseline)
        if baseline is None:
            msg = "Pass a masker, grid (or patch_size, regions, superpixels) for images, or data for tables."
            raise ValueError(msg)
        if baseline.ndim != 1:
            msg = "Data that is not a table (n_samples, n_features) needs a grid or a masker."
            raise ValueError(msg)
        return FeatureMasker(baseline=baseline, groups=groups)

    @property
    def _game(self) -> ProblyImputer:
        return cast("ProblyImputer", self.imputer)

    def _seed(self, random_state: int | None) -> int:
        """The seed of the approximator: given, of the explainer, or drawn once for all runs."""
        if random_state is None:
            random_state = self._random_state
        return (
            int(np.random.default_rng().integers(2**31)) if random_state is None else random_state
        )

    def explain_function(  # type: ignore[override]
        self, x: Any, budget: int | None = None, *, random_state: int | None = None
    ) -> InteractionValues:
        """Explain the uncertainty of one input.

        Args:
            x: The input, in the form the masker expects.
            budget: Number of coalitions to evaluate. Defaults to ``min(2**n_players, 2048)``.
            random_state: The seed of the approximator. Defaults to the one of the explainer.

        Returns:
            The interaction values over the players.
        """
        self._fit(x)
        return self._approximate(budget, random_state)

    def explain_X(self, X: Any, **kwargs: Any) -> Sequence[InteractionValues]:
        """Explain every row of a table (also a ``pandas.DataFrame``), e.g. for the beeswarm plot.

        Args:
            X: The rows ``(n_samples, n_features)``.
            **kwargs: Passed to :meth:`shapiq.Explainer.explain_X`, e.g. ``budget`` or ``verbose``.

        Returns:
            The explanation of every row.
        """
        return super().explain_X(np.asarray(X), **kwargs)

    def explain_decomposition(
        self,
        x: Any,
        budget: int | None = None,
        *,
        random_state: int | None = None,
        probability: bool = False,
    ) -> dict[str, InteractionValues]:
        """Explain the total, aleatoric and epistemic uncertainty of one input at once.

        Every coalition is predicted only once and all three come from these predictions, with the
        same coalitions: about the cost of one explanation, and the same values as three with the
        same ``random_state``. With a linear approximator (e.g. ``"exact"`` or the regression),
        total = aleatoric + epistemic for every value. The result fits
        :func:`~shapiq.plot.heatmap_plot`.

        Args:
            x: The input, in the form the masker expects.
            budget: Number of coalitions to evaluate. Defaults to ``min(2**n_players, 2048)``.
            random_state: The seed of the approximator, one for all three.
            probability: Whether to explain the probability of the predicted class (or
                ``target_class``) as well, from the same predictions. Defaults to ``False``.

        Returns:
            The interaction values of ``"total"``, ``"aleatoric"`` and ``"epistemic"`` (those that
            probly gives for the method, e.g. only ``"total"`` for DUQ), and of ``"probability"``.
        """
        random_state = self._seed(random_state)
        game, chosen = self._game, self._game.uncertainty
        game.with_probability = probability  # kept from the same predictions
        self._fit(x)
        kinds = ("total", "aleatoric", "epistemic") + (("probability",) if probability else ())
        explanations = {}
        try:
            for kind in kinds:
                try:
                    game.use_uncertainty(kind)
                    explanations[kind] = self._approximate(budget, random_state)
                except UnavailableUncertaintyError:
                    if kind == "probability":
                        raise  # e.g. DUQ gives only a total uncertainty and no probabilities
        finally:
            game.with_probability = False
            game.use_uncertainty(chosen)
        return explanations

    def explain_over_seeds(
        self,
        x: Any,
        seeds: int | Sequence[int] = 5,
        budget: int | None = None,
        *,
        random_state: int | None = None,
    ) -> tuple[InteractionValues, InteractionValues]:
        """Explain one input with the random models of several seeds: mean and spread.

        With few samples, the random models of one seed decide much of an explanation. This
        explains the input once per seed (same coalitions, same target class) and returns the
        mean and the standard deviation: a value whose spread is as large as itself says little.

        Args:
            x: The input, in the form the masker expects.
            seeds: The seeds of the representer, or their number (``5`` means ``0, ..., 4``).
            budget: Number of coalitions to evaluate per seed.
            random_state: The seed of the approximator, the same for every seed.

        Returns:
            The mean and the standard deviation (``ddof=1``) of the interaction values; the
            baseline value of the mean is the mean uncertainty without any player.

        Raises:
            ValueError: If fewer than two seeds are given.
        """
        from shapiq.interaction_values import InteractionValues

        seeds = list(range(seeds)) if isinstance(seeds, int) else list(seeds)
        if len(seeds) < 2:
            msg = "explain_over_seeds needs at least two seeds."
            raise ValueError(msg)
        random_state = self._seed(random_state)
        game = self._game
        original_seed, original_target = game.seed, game.target_class
        self._fit(x)
        if game.uncertainty == "probability":  # the same class for every seed
            game.target_class = game.target
        explanations = []
        try:
            for seed in seeds:
                game.use_seed(seed)
                explanations.append(self._approximate(budget, random_state))
        finally:
            game.target_class = original_target
            game.use_seed(original_seed)
            self._prediction, self._predicted = None, False
        keys = list(dict.fromkeys(k for iv in explanations for k in iv.interaction_lookup))
        values = np.array([[iv[key] for key in keys] for iv in explanations])
        baselines = np.array([iv.baseline_value for iv in explanations])
        first = explanations[0]
        return tuple(  # type: ignore[return-value]
            InteractionValues(
                values=dict(zip(keys, map(float, numbers), strict=True)),
                index=first.index,
                max_order=first.max_order,
                min_order=first.min_order,
                n_players=first.n_players,
                baseline_value=float(baseline),
                estimated=first.estimated,
                estimation_budget=first.estimation_budget,
            )
            for numbers, baseline in (
                (values.mean(axis=0), baselines.mean()),
                (values.std(axis=0, ddof=1), baselines.std(ddof=1)),
            )
        )

    def _fit(self, x: Any) -> None:
        """Set the input of the game; check once that a token mask changes the prediction."""
        if hasattr(x, "to_numpy"):  # a row of a pandas DataFrame
            x = x.to_numpy()
        self.imputer.fit(x)
        self._prediction, self._predicted = None, False
        game = self._game
        if isinstance(game.masker, TokenMasker) and not self._tokens_checked:
            self._tokens_checked = True
            empty, full = game.value_function(
                np.stack([game.empty_coalition, game.grand_coalition])
            )
            if empty == full:
                warnings.warn(
                    "Hiding all tokens does not change the prediction: the model seems to ignore "
                    f"{game.masker.mask_name!r}. Use mask='pixels' for this model.",
                    stacklevel=3,
                )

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
    def prediction(self) -> tuple[int, float] | None:
        """The predicted class of the last explained input and its mean probability.

        The mean is over the predictions of the representer for the whole input. ``None`` for
        regression or representations without class probabilities.
        """
        if not self._predicted:
            self._predicted = True
            try:
                probs = self._game._class_probabilities(self._game.predict_input())[0]  # noqa: SLF001
                index = int(np.argmax(probs))
                self._prediction = index, float(probs[index])
            except UnavailableUncertaintyError:
                self._prediction = None
        return self._prediction

    def class_name(self, index: int) -> str:
        """The name of a class (the first of a list of synonyms, as in ImageNet), else its index."""
        try:
            name = str(self._class_names[index]) if self._class_names is not None else None
        except (IndexError, KeyError):
            name = None
        return f"class {index}" if name is None else name.split(", ")[0]

    def prediction_text(self) -> str | None:
        """The prediction as text, e.g. ``"prediction: tabby cat (p = 87.3%)"``."""
        shown = self._shown_prediction(show_prediction=True)
        return None if shown is None else f"prediction: {shown[0]} (p = {shown[1]:.1%})"

    def _shown_prediction(self, show_prediction: bool) -> tuple[str, float] | None:  # noqa: FBT001
        """The predicted class and its probability for the plots, if it is to be shown."""
        if not show_prediction or self.prediction is None:
            return None
        index, probability = self.prediction
        return self.class_name(index), probability

    def _value_label(self, interaction_values: Any = None) -> str | dict[str, str]:
        """What the values explain, for the axes of the plots (per panel for a dict)."""
        game = self._game
        target = f"p({self.class_name(game.target)})" if game.uncertainty == "probability" else None
        single = target or "uncertainty"
        if not isinstance(interaction_values, dict):
            return single
        return {
            str(kind): f"p({self.class_name(game.target)})" if kind == "probability" else single
            for kind in interaction_values
        }

    def _image_and_regions(self, image: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return the image to draw (default: the explained input) and the player of its pixels."""
        masker = self._game.masker
        if not isinstance(masker, ImageMasker):
            msg = "An image needs an ImageMasker (grid, patch_size, ...)."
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

    def plot(
        self,
        interaction_values: InteractionValues,
        image: Any = None,
        *,
        show_prediction: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Plot the effects of the regions over the image (:func:`~shapiq.plot.image_plot`).

        Without images (e.g. tables) it plots the strongest effects of the features as bars
        (:func:`~shapiq.plot.effects_plot`), named by :attr:`feature_names`.

        Args:
            interaction_values: The result of :meth:`explain`.
            image: The image to draw, of any size (e.g. the original photo). Defaults to the
                explained input.
            show_prediction: Whether to show the predicted class at the top right.
            **kwargs: Passed to ``image_plot`` or ``effects_plot``, e.g. ``top_k``, ``title``,
                ``interactions``, ``focus`` or the ``spread`` of :meth:`explain_over_seeds`.

        Returns:
            The figure and the axes of the plot.
        """
        from shapiq.plot.image import effects_plot, image_plot

        table = not isinstance(self._game.masker, ImageMasker) and image is None
        if not table:
            image, regions = self._image_and_regions(image)
        kwargs.setdefault("value_label", self._value_label())
        kwargs.setdefault("prediction", self._shown_prediction(show_prediction))
        if table:
            kwargs.setdefault("feature_names", self.feature_names)
            return effects_plot(interaction_values, **kwargs)
        return image_plot(interaction_values, image, regions=regions, **kwargs)

    def plot_network(
        self,
        interaction_values: InteractionValues,
        image: Any = None,
        *,
        title: str | None = None,
        show_prediction: bool = True,
        show: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Draw the network plot with the numbered regions of the image (needs ``max_order=2``).

        Without images (e.g. tables) the nodes are named by :attr:`feature_names`.

        Args:
            interaction_values: The result of :meth:`explain`.
            image: The image to draw, of any size. Defaults to the explained input.
            title: A headline.
            show_prediction: Whether to show the predicted class at the top right.
            show: Whether to show the plot.
            **kwargs: Passed to :meth:`shapiq.InteractionValues.plot_network`.

        Returns:
            The figure and the axis of the plot (or ``None`` if ``show=True``).
        """
        import matplotlib.pyplot as plt

        from shapiq.plot.utils import add_prediction

        if not isinstance(self._game.masker, ImageMasker) and image is None:
            kwargs.setdefault("feature_names", self.feature_names)
        else:
            overview, crops = player_images(*self._image_and_regions(image))
            kwargs.update(center_image=overview, feature_image_patches=crops)
        fig, ax = interaction_values.plot_network(show=False, **kwargs)
        if title:
            fig.suptitle(title, x=0.02, ha="left", fontsize=12)
        add_prediction(fig, self._shown_prediction(show_prediction))
        if show:
            plt.show()
            return None
        return fig, ax

    def plot_heatmap(
        self,
        interaction_values: InteractionValues | Mapping[str, InteractionValues],
        image: Any = None,
        *,
        title: str | None = None,
        show_prediction: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Draw the heatmap (:func:`~shapiq.plot.heatmap_plot`), e.g. of a decomposition.

        For images, the crops of the regions label the rows and columns, else
        :attr:`feature_names`.

        Args:
            interaction_values: The result of :meth:`explain` or :meth:`explain_decomposition`.
            image: The image to take the crops from, of any size. Defaults to the explained input.
            title: A headline.
            show_prediction: Whether to show the predicted class at the top right.
            **kwargs: Passed to ``heatmap_plot``, e.g. ``sort`` or ``annotate``.

        Returns:
            The figure and the axes of the plot (or ``None`` if ``show=True``).
        """
        from shapiq.plot.heatmap import heatmap_plot

        kwargs.setdefault("value_label", self._value_label(interaction_values))
        if isinstance(interaction_values, dict) and "probability" in interaction_values:
            kwargs.setdefault("share_scale", False)  # a probability is no entropy
        kwargs.setdefault("prediction", self._shown_prediction(show_prediction))
        named = "feature_images" in kwargs or "feature_names" in kwargs
        if not named and isinstance(self._game.masker, ImageMasker):
            kwargs["feature_images"] = player_images(*self._image_and_regions(image))[1]
        elif not named:
            kwargs["feature_names"] = self.feature_names
        return heatmap_plot(interaction_values, title=title, **kwargs)


def _group_players(
    groups: Mapping[str, Sequence[str | int]], names: list[str] | None, n_columns: int
) -> tuple[np.ndarray, list[str]]:
    """The player of every column and the names of the players; ungrouped columns stay alone."""
    names = names or [str(i) for i in range(n_columns)]
    group_of = {str(column): str(group) for group, columns in groups.items() for column in columns}
    unknown = set(group_of) - set(names) - {str(i) for i in range(n_columns)}
    if unknown:
        msg = f"groups name unknown columns: {sorted(unknown)}."
        raise ValueError(msg)
    labels = [group_of.get(name, group_of.get(str(i), name)) for i, name in enumerate(names)]
    players = list(dict.fromkeys(labels))  # in the order of the columns
    return np.array([players.index(label) for label in labels]), players


def _model_parts(model: Any) -> Iterator[Any]:
    """The modules of the model of a representer: of the predictor, ensemble members, wrappers."""
    predictor = getattr(model, "predictor", None)
    candidates = list(predictor) if isinstance(predictor, list | tuple) else [predictor]
    candidates += [getattr(candidate, "model", None) for candidate in candidates]
    for candidate in candidates:
        yield from candidate.modules() if hasattr(candidate, "modules") else [candidate]


def _token_size(model: Any) -> int:
    """The token (patch) size of the vision transformer inside a probly representer."""
    for part in _model_parts(model):
        size = getattr(getattr(part, "config", None), "patch_size", None)
        if isinstance(size, int):
            return size
    msg = "The token size of the model is unknown: pass TokenMasker(..., token_size=16)."
    raise ValueError(msg)


def _id2label(model: Any) -> Mapping[int, str] | None:
    """The class names (``config.id2label``) of a transformers model in a representer, if any."""
    for part in _model_parts(model):
        labels = getattr(getattr(part, "config", None), "id2label", None)
        if labels:
            return {int(key): str(value) for key, value in labels.items()}
    return None
