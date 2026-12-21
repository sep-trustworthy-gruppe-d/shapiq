"""
Explaining the Uncertainty of an Image Classifier
==================================================

This example shows which parts of an image make a classifier *uncertain*, with
:class:`~shapiq.probly.ProblyExplainer`. The uncertainty comes from ``probly``: a method such as
Monte Carlo dropout turns the model into a representer that predicts every input several times.
The players are regions of the image, and the value of a coalition is the uncertainty of these
predictions when only its regions are present. Shapley values and interactions then show which
regions raise or lower the uncertainty, and which act together.

The classifier is the small vision transformer DeiT-tiny :cite:p:`Touvron.2021`, downloaded on
first use.
"""

# sphinx_gallery_thumbnail_number = 2

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from probly.method import dropout
from probly.representer import representer
from scipy.ndimage import gaussian_filter
from skimage.segmentation import slic
from transformers import AutoImageProcessor, ViTForImageClassification
from transformers.utils import logging

from shapiq.probly import ImageMasker, ProblyExplainer, TokenMasker

# %%
# Make the Model Uncertainty-Aware with probly
# ---------------------------------------------
# probly's pipeline: a method (here dropout before every linear layer, with one mask for the
# whole batch), then a representer that predicts every input ``num_samples`` times.

logging.disable_progress_bar()  # no progress bars in the output
name = "facebook/deit-tiny-patch16-224"
model = ViTForImageClassification.from_pretrained(name).eval()
rep = representer(dropout(model, p=0.1, shared_mask=True), num_samples=8)

asset = Path("docs/source/demos/fixlip/assets/elephant.jpg")  # in the repository, found from here
here = Path.cwd().resolve()
root = next(folder for folder in (here, *here.parents) if (folder / asset).exists())
photo = ImageOps.fit(Image.open(root / asset).convert("RGB"), (224, 224))
processor = AutoImageProcessor.from_pretrained(name, use_fast=True)
x = processor(photo, do_resize=False, return_tensors="pt")["pixel_values"][0].numpy()

# %%
# Explain All Uncertainties at Once
# ----------------------------------
# The players are the 3 x 3 regions of the image. With a :class:`~shapiq.probly.TokenMasker`, an
# absent region is hidden behind the mask token of the vision transformer (its patches have 16 x 16
# pixels) instead of being grayed out.
# :meth:`~shapiq.probly.ProblyExplainer.explain_decomposition` explains the total, aleatoric and
# epistemic uncertainty, and the probability of the predicted class, from the same predictions.

class_names = [name.split(",")[0] for name in model.config.id2label.values()]
options = {
    "index": "k-SII",
    "max_order": 2,
    "approximator": "exact",
    "class_names": class_names,
}
explainer = ProblyExplainer(rep, masker=TokenMasker(16, grid=3), **options)
decomposition = explainer.explain_decomposition(x, probability=True)
print(explainer.prediction)

# %%
# The heatmap shows all regions and their pairwise interactions, one panel per explained value.
# The probability has its own scale, as it is no entropy.

explainer.plot_heatmap(decomposition, photo)
plt.show()

# %%
# Where the Model Is Uncertain
# -----------------------------
# The image plot colors every region by its effect on the epistemic uncertainty (red raises it,
# blue lowers it) and draws the strongest interactions as lines between the regions.

explainer.plot(decomposition["epistemic"], photo)
plt.show()

# %%
# What Makes the Prediction
# --------------------------
# The same plot for the probability of the predicted class.

label = f"p({explainer.prediction[0]})"
explainer.plot(decomposition["probability"], photo, value_label=label)
plt.show()

# %%
# How Much Depends on the Random Models?
# ---------------------------------------
# With few samples, the dropout masks of one seed decide much of an explanation.
# :meth:`~shapiq.probly.ProblyExplainer.explain_over_seeds` explains the image with the masks of
# several seeds. The error bars are the standard deviation over the seeds: an effect shorter than
# its error bar may be noise.

mean, spread = explainer.explain_over_seeds(x, n_seeds=2)
explainer.plot(mean, photo, spread=spread)
plt.show()

# %%
# Superpixels and a Blurred Baseline
# -----------------------------------
# Instead of a grid, the regions can be any partition of the pixels, e.g. superpixels that follow
# the edges of the objects, and an absent region can show another image instead of a constant
# color, e.g. a blurred copy.

superpixels = slic(np.asarray(photo), n_segments=8, start_label=0)
blurred = gaussian_filter(x, sigma=(0, 11, 11))
masker = ImageMasker(regions=superpixels, baseline=blurred)
superpixel_explainer = ProblyExplainer(rep, masker=masker, **options)
explanation = superpixel_explainer.explain(x)
superpixel_explainer.plot(explanation, photo)
plt.show()
