"""Explain the uncertainty of a model with Shapley values and interactions.

The :class:`ProblyExplainer` shows which players (features, image patches, ...) raise or lower the
uncertainty (total, aleatoric or epistemic) of a model. The model is a probly representer, built
with probly's pipeline: choose a method, then ``probly.representer.representer``::

    from probly.method import dropout
    from probly.representer import representer

    rep = representer(dropout(vit, p=0.1, shared_mask=True), num_samples=8)
    explainer = ProblyExplainer(rep, grid=3, uncertainty="epistemic")  # 3 x 3 regions
    interaction_values = explainer.explain(pixel_values)
    decomposition = explainer.explain_decomposition(pixel_values)  # all three, at the cost of one

Every kind of representer works: samplers of random models (dropout, dropconnect, Bayesian, ...),
ensembles (``representer(ensemble(vit, num_members=5))``), Laplace approximations, and models that
predict a distribution or credal set (evidential, conformal, ...), which ``probly.quantification``
decomposes. The explainer converts the inputs (NumPy arrays become tensors on the device of the
model) and the outputs itself. A masker defines the players, so tabular data, images and custom
data work.

- :class:`ProblyExplainer` explains the uncertainty of one input with any interaction index.
- :class:`ProblyImputer` is its game: the uncertainty of the model when only some players are
  present.
- :class:`FeatureMasker`, :class:`ImageMasker` and :class:`CallableMasker` define the players of
  tables, images (a ``grid``, patches of a ``patch_size`` or any ``regions``) and any other data.
- :func:`uncertainty` computes the total, aleatoric and epistemic uncertainty of repeated
  predictions.

``probly`` and ``torch`` come with the ``probly`` extra: ``pip install 'shapiq[probly]'``.
"""

from .explainer import ProblyExplainer
from .imputer import ProblyImputer
from .maskers import CallableMasker, FeatureMasker, ImageMasker, Masker
from .measures import uncertainty
from .representer import logits_model

__all__ = [
    "CallableMasker",
    "FeatureMasker",
    "ImageMasker",
    "Masker",
    "ProblyExplainer",
    "ProblyImputer",
    "logits_model",
    "uncertainty",
]
