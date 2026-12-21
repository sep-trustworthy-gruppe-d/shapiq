"""
Explaining the Uncertainty of a Tabular Classifier
===================================================

This example shows which columns of a table make a classifier *uncertain*, with
:class:`~shapiq.probly.ProblyExplainer`. As for images, ``probly`` turns the model into a
representer that predicts every row several times, here with Monte Carlo dropout. The players
are the columns, and an absent column takes its mean over background data. Shapley values and
interactions then show which columns raise or lower the uncertainty, for one row and over many.
"""

# sphinx_gallery_thumbnail_number = 1

from __future__ import annotations

import matplotlib.pyplot as plt
import torch
from probly.method import dropout, ensemble
from probly.representer import representer
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from shapiq.plot import bar_plot, beeswarm_plot
from shapiq.probly import FeatureMasker, ProblyExplainer, uncertainty

# %%
# A Small Network, Made Uncertainty-Aware with probly
# ----------------------------------------------------
# Eight standardized columns of the breast cancer data and a small network. probly's pipeline:
# dropout before every linear layer (one mask for the whole batch), then a representer that
# predicts every row 32 times. With fewer samples, the values depend much on the seed.

cancer = load_breast_cancer(as_frame=True)
table = cancer.data.iloc[:, :8]
table = ((table - table.mean()) / table.std()).astype("float32")
X_train, X_test, y_train, y_test = train_test_split(
    table, cancer.target, test_size=0.2, random_state=0
)

inputs, targets = torch.tensor(X_train.to_numpy()), torch.tensor(y_train.to_numpy())


def train(model: torch.nn.Module) -> torch.nn.Module:
    """Train a network on the training rows."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(300):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(inputs), targets).backward()
        optimizer.step()
    return model.eval()


torch.manual_seed(0)
model = train(torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 2)))
rep = representer(dropout(model, p=0.2, shared_mask=True), num_samples=32)

# %%
# Explain the Most Uncertain Row
# -------------------------------
# The background data is a ``pandas.DataFrame``, so the columns name the players in every plot.
# :meth:`~shapiq.probly.ProblyExplainer.explain_over_seeds` explains the row with the random
# models of several seeds: the error bars show how much of an effect may be noise.

background = X_train.iloc[:100]
classes = list(cancer.target_names)
explainer = ProblyExplainer(
    rep,
    data=background,
    index="k-SII",
    max_order=2,
    approximator="exact",
    class_names=classes,
)
with torch.no_grad():
    epistemic = uncertainty(rep(torch.tensor(X_test.to_numpy())).samples, "epistemic")
row = X_test.iloc[int(epistemic.argmax())]
mean, spread = explainer.explain_over_seeds(row, n_seeds=5)
print(explainer.prediction)
explainer.plot(mean, spread=spread, title="Epistemic uncertainty")

# %%
# All Uncertainties at Once
# --------------------------
# The total, aleatoric and epistemic uncertainty and the probability of the predicted class,
# from the same predictions, side by side.

explainer.plot_heatmap(explainer.explain_decomposition(row, probability=True))

# %%
# Which Columns Make the Model Uncertain Overall?
# ------------------------------------------------
# :meth:`~shapiq.probly.ProblyExplainer.explain_X` explains many rows. The bar plot shows the mean
# absolute effect of every column and pair on the uncertainty, the beeswarm plot how the value of
# a column relates to its effect.

rows = X_test.iloc[:40]
explanations = explainer.explain_X(rows.to_numpy())
names = explainer.feature_names
bar_plot(explanations, feature_names=names, abbreviate=False)
beeswarm_plot(explanations, rows, feature_names=names, abbreviate=False, show=False)

# %%
# Group Related Columns
# ---------------------
# Radius, perimeter and area all measure the size of a cell, so they share their effect.
# The ``groups`` of a :class:`~shapiq.probly.FeatureMasker` give the player of every column, so
# columns become one player (as for the one-hot columns of a category).

players = ["size", "texture", "smoothness", "compactness", "concavity", "concave points"]
masker = FeatureMasker(background.mean(), groups=[0, 1, 0, 0, 2, 3, 4, 5])
grouped = ProblyExplainer(rep, masker=masker, feature_names=players, class_names=classes)
grouped.plot(grouped.explain(row), title="Epistemic uncertainty, size as one player")

# %%
# A Method That Is Trained: a Deep Ensemble
# ------------------------------------------
# Dropout works with any trained network. Other probly methods change the network before the
# training, e.g. an ensemble: ``ensemble`` returns copies with new random weights, and every
# member is trained on its own. Where the members disagree, the model is epistemically uncertain.
# The representer of an ensemble needs no ``num_samples``: every member predicts once.

members = ensemble(model, num_members=5, reset_params=True)
for seed, member in enumerate(members):
    torch.manual_seed(seed)
    train(member)
ensemble_explainer = ProblyExplainer(
    representer(members), data=background, approximator="exact", class_names=classes
)
ensemble_explainer.plot(ensemble_explainer.explain(row), title="Epistemic uncertainty, ensemble")
plt.show()
