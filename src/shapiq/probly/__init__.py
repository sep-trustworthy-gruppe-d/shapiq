"""Explain the uncertainty of a model with Shapley values and interactions.

:class:`ProblyExplainer` shows which players (features, image regions, ...) raise or lower the
total, aleatoric or epistemic uncertainty of a probly representer, or the probability of its
predicted class. Build the representer with probly's pipeline (a method, then
``probly.representer.representer``); every kind works: samplers (dropout, Bayesian, ...),
ensembles, Laplace approximations, and models that predict a distribution or credal set::

    rep = representer(dropout(vit, p=0.1, shared_mask=True), num_samples=8)
    explainer = ProblyExplainer(rep, grid=3)  # 3 x 3 regions; or superpixels=12, mask="tokens"
    interaction_values = explainer.explain(pixel_values)
    decomposition = explainer.explain_decomposition(pixel_values)  # all three, at the cost of one
    mean, spread = explainer.explain_over_seeds(pixel_values)  # how much depends on the seed

:class:`ProblyImputer` is the game; :class:`FeatureMasker`, :class:`ImageMasker`,
:class:`TokenMasker` and :class:`CallableMasker` define the players of tables, images, vision
transformers and any other data; :func:`uncertainty` computes the uncertainties of repeated
predictions. ``probly`` and ``torch`` come with the extra ``pip install 'shapiq[probly]'``.
"""

from .explainer import ProblyExplainer
from .imputer import ProblyImputer
from .maskers import CallableMasker, FeatureMasker, ImageMasker, Masker, TokenMasker
from .measures import uncertainty
from .representer import logits_model

__all__ = [
    "CallableMasker",
    "FeatureMasker",
    "ImageMasker",
    "Masker",
    "ProblyExplainer",
    "ProblyImputer",
    "TokenMasker",
    "logits_model",
    "uncertainty",
]
