"""Explain the uncertainty of a model with Shapley values and interactions.

The :class:`ProblyExplainer` shows which players (features, image patches, ...) raise or lower the
uncertainty (total, aleatoric or epistemic) of a model with several predictions per input. Pass any
model made uncertainty-aware with ``probly`` as a representer, e.g. a vision transformer::

    from probly.representer import uncertainty_representer

    rep = uncertainty_representer(vit, method="dropout", p=0.1, num_samples=8)
    explainer = ProblyExplainer(rep, grid=3, uncertainty="epistemic")  # 3 x 3 regions
    interaction_values = explainer.explain(pixel_values)
    decomposition = explainer.explain_decomposition(pixel_values)  # all three, at the cost of one

The explainer recognizes probly representers and converts the inputs (NumPy arrays become tensors on
the device of the model) and outputs (samples of logits or probabilities) itself. A masker defines
the players, so tabular data, images and custom data work.

- :class:`ProblyExplainer` explains the uncertainty of one input with any interaction index.
- :class:`ProblyImputer` is its game: the uncertainty of the model when only some players are
  present.
- :class:`FeatureMasker`, :class:`ImageMasker` and :class:`CallableMasker` define the players of
  tables, images (a ``grid``, patches of a ``patch_size`` or any ``regions``) and any other data.
- :func:`uncertainty` computes the total, aleatoric and epistemic uncertainty of repeated
  predictions.

The explainer itself needs only ``numpy``; ``probly``, ``torch`` and ``transformers`` come with the
``probly`` extra: ``pip install 'shapiq[probly]'``.
"""

from .explainer import ProblyExplainer
from .imputer import ProblyImputer
from .maskers import CallableMasker, FeatureMasker, ImageMasker, Masker
from .measures import uncertainty

__all__ = [
    "CallableMasker",
    "FeatureMasker",
    "ImageMasker",
    "Masker",
    "ProblyExplainer",
    "ProblyImputer",
    "uncertainty",
]
