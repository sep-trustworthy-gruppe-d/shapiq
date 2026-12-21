"""Explain the uncertainty of a model with Shapley values and interactions.

:class:`ProblyExplainer` shows which players (features, image regions, ...) raise or lower the
total, aleatoric or epistemic uncertainty of a probly representer. Build the representer with
probly's pipeline (a method, then ``probly.representer.representer``)::

    rep = representer(dropout(vit, p=0.1, shared_mask=True), num_samples=32)
    explainer = ProblyExplainer(rep, masker=ImageMasker(grid=3))  # or data=X_train for tables
    interaction_values = explainer.explain(pixel_values)
    decomposition = explainer.explain_decomposition(pixel_values)  # all three, at the cost of one
    mean, spread = explainer.explain_over_seeds(pixel_values)  # how much depends on the seed

:class:`FeatureMasker`, :class:`ImageMasker` and :class:`TokenMasker` define the players of tables,
images and vision transformers; subclass :class:`Masker` for any other data.
:class:`ProblyImputer` is the game, and :func:`uncertainty` computes the uncertainties of repeated
predictions. ``probly`` and ``torch`` come with the extra ``pip install 'shapiq[probly]'``.
"""

from .explainer import ProblyExplainer
from .imputer import ProblyImputer
from .maskers import FeatureMasker, ImageMasker, Masker, TokenMasker
from .measures import uncertainty

__all__ = [
    "FeatureMasker",
    "ImageMasker",
    "Masker",
    "ProblyExplainer",
    "ProblyImputer",
    "TokenMasker",
    "uncertainty",
]
