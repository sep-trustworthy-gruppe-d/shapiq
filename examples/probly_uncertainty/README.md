# Explaining the uncertainty of MC dropout on a photo of a cat

`explain_cat.py` explains the predictive uncertainty of a vision transformer with Monte Carlo
(MC) dropout on one photo, with the game `ProblyUncertaintyGame` from
`shapiq_games.probly_uncertainty` and its member predictor `ProblyViT` (variant B). Variant A,
which builds the same members by hand, is described below.

This folder is not part of the example gallery: it is not listed in `EXAMPLE_GROUPS` in
`docs/source/conf.py`, and the script's name does not start with `plot_`, so the docs build
never runs it (it downloads a model and runs for about a minute on a CPU).

## Running it

```bash
uv sync --all-extras --group test --group lint
uv pip install "probly==0.9.1"   # probly is not in pyproject.toml yet
uv run python examples/probly_uncertainty/explain_cat.py
```

The first run downloads `google/vit-base-patch32-384` (about 350 MB). The image is
scikit-image's photo of Chelsea the cat (CC0, ships with scikit-image), cropped to its middle
300 x 300 pixels. The players are the four quadrants of the crop (6 x 6 of the model's 12 x 12
patches each); absent quadrants are replaced by a zero mask token.

The script prints the Shapley values of the total (TU), aleatoric (AU), and epistemic (EU)
uncertainty, two checks (efficiency and phi_TU = phi_AU + phi_EU), and the run time. It writes
two images to `output/`, which git ignores:

- `quadrants.png`: the crop with the four players,
- `shapley_heatmap.png`: the Shapley values per uncertainty, on one color scale.

## The two variants

Both produce a `MemberPredictor`, which the game `ProblyUncertaintyGame` turns into
uncertainties.

**Variant B, `ProblyViT`**, builds everything in one call. The script uses it:

```python
predictor = ProblyViT.from_pretrained(image, grid=2, p=0.1, num_samples=8, seed=0)
```

**Variant A, `RepresenterPredictor`**, takes a finished probly representer and builds the same
members by hand. For a Hugging Face ViT:

```python
import torch
from probly import method
from probly.representer import representer
from transformers import ViTForImageClassification, ViTImageProcessor

from shapiq_games.probly_uncertainty import RepresenterPredictor
from shapiq_games.vision._regions import token_players


class Logits(torch.nn.Module):
    """Return the logits of a Hugging Face model as a tensor, for probly."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values, bool_masked_pos=None):
        return self.model(pixel_values=pixel_values, bool_masked_pos=bool_masked_pos).logits


model_id = "google/vit-base-patch32-384"
processor = ViTImageProcessor.from_pretrained(model_id)
model = ViTForImageClassification.from_pretrained(model_id).eval()
model.vit.embeddings.mask_token = torch.nn.Parameter(torch.zeros(1, 1, 768))
dropout_model = method.dropout(
    Logits(model), p=0.1, predictor_type="logit_classifier", shared_mask=True
)
members = representer(dropout_model, num_samples=8)
pixel_values = processor(images=[image], return_tensors="pt")["pixel_values"]
predictor = RepresenterPredictor(members, pixel_values, token_players(12, 2, 2), seed=0)
```

`Logits` is needed because probly cannot read the output object of a Hugging Face model, and
the mask token because `ViTForImageClassification` has none; without these two steps the call
fails.

Variant A does not care how the representer draws its members, so it also works with other
probly methods, for example a deep ensemble instead of MC dropout. probly's `method.ensemble`
makes `num_members` copies of the model and resets their weights, so the members have to be
trained before they are explained:

```python
ensemble = method.ensemble(Logits(model), num_members=5, predictor_type="logit_classifier")
predictor = RepresenterPredictor(representer(ensemble), pixel_values, token_players(12, 2, 2))
```

The representer must return categorical distributions, hence
`predictor_type="logit_classifier"`; without it, `RepresenterPredictor` raises a `TypeError`.

|  | A: `RepresenterPredictor` | B: `ProblyViT` |
|---|---|---|
| Works with | any probly representer whose model takes a patch mask: other models, ensembles, other probly methods | Hugging Face `ViTForImageClassification` with MC dropout only |
| Setup | by hand: logits wrapper, mask token, dropout, representer, patch order | one call, from an image or from a loaded model |
| Pitfalls | a wrong patch order or a forgotten detail still runs and gives wrong values silently; the model's own dropout layers (see below) are the caller's problem | hides its choices (zero mask token, dropout before every linear layer including the classifier) behind one call |
| Guards | none beyond the shape of the inputs | checks `grid` and `num_samples`, leaves the given model unchanged, switches off the model's own dropout |
| Values | identical: `test_both_variants_give_the_same_game` in `tests/shapiq_games/test_probly_uncertainty.py` compares both bit for bit, and on the cat both gave `max \|phi_A - phi_B\| = 0` | |
| Run time | the same, as B delegates to A | |

## Results on the cat (p = 0.1, 8 members, seed 0)

The model predicts the whole crop as "Egyptian cat" (0.59), "tiger cat" (0.26), and "tabby cat"
(0.11). Both variants give these Shapley values, in nats:

| Player | phi_TU | phi_AU | phi_EU |
|---|---|---|---|
| 0 top left (left eye) | -0.442 | -0.456 | +0.014 |
| 1 top right (right eye, forehead) | -0.631 | -0.606 | -0.024 |
| 2 bottom left (whiskers, fur) | -0.192 | -0.178 | -0.014 |
| 3 bottom right (nose) | -0.463 | -0.482 | +0.019 |
| v(empty) | 2.859 | 2.766 | 0.093 |
| v(N) | 1.131 | 1.044 | 0.088 |

Efficiency holds up to 2e-7 (the check evaluates v(N) in a batch of one, the exact computer in
a batch of 16, which rounds differently in float32), phi_TU = phi_AU + phi_EU up to 2e-16.
Building the members takes about 0.2 s (model from the cache), the three games about 50 s.

## Findings

**The epistemic uncertainty is tiny.** EU is below 0.1 nats for every coalition, and its
Shapley values have mixed signs around zero: the eight members almost agree, and nearly all of
the uncertainty is aleatoric. The pretrained ViT was trained without dropout, and with p = 0.1
the dropout masks barely make the members differ.

**The seed matters, a lot.** The game is deterministic for a fixed seed, but the seed picks the
eight dropout masks, and with only eight members another draw gives other values. TU of the
empty coalition, the four single quadrants, and the grand coalition for seeds 0 to 4:

| Seed | v(empty) | v({0}) | v({1}) | v({2}) | v({3}) | v(N) |
|---|---|---|---|---|---|---|
| 0 | 2.859 | 1.850 | 1.507 | 3.187 | 2.549 | 1.131 |
| 1 | 3.415 | 1.902 | 1.290 | 3.654 | 2.186 | 0.842 |
| 2 | 3.527 | 1.960 | 1.168 | 3.419 | 2.871 | 0.996 |
| 3 | 3.736 | 1.378 | 1.614 | 3.710 | 1.957 | 0.933 |
| 4 | 3.555 | 1.960 | 1.562 | 3.751 | 2.381 | 1.037 |

v(empty) does not depend on the image (all patches are masked) but ranges from 2.86 to 3.74
over the seeds; seed 0, used above, gives the lowest value. The Shapley values move with the
seed as well.

**One quadrant alone can raise the uncertainty.** Showing only the bottom left quadrant (whiskers
and fur) gives more TU than showing nothing for seeds 0, 1, and 4, and slightly less for seeds 2
and 3. The other quadrants always lower it. The model has not learned what a mask token means,
so "nothing visible" is not a neutral baseline.

**MC dropout changes the masked model's prediction.** Without dropout, the model is almost
uniform on the fully masked image (entropy 5.65 nats, the maximum over 1,000 classes is 6.91).
With dropout, the mean of the eight members has an entropy of only 2.9 to 3.7 nats. Dropout on
a model that was not trained with it does not just add noise to the prediction, it moves it.

**The three games evaluate the same coalitions three times.** Each game asks the predictor for
all 16 coalitions again, so one run of the script makes about 430 forward passes
where about 130 (16 coalitions x 8 members) would do. Caching the probabilities, or a game
that returns all three measures at once, would cut the run time to a third.

**probly switches on the model's own dropout.** During sampling, probly puts every
`nn.Dropout` into training mode, including the model's own. Those draw one mask per input, so a
coalition's value would depend on the batch. `ProblyViT` sets their probability to zero;
variant A leaves this to the caller. For `google/vit-base-patch32-384` it does not matter, as
its own dropout is 0.0.

## Open questions for the group

- Dropout probability and number of members: with eight members the values depend strongly on
  the seed. More members, or averaging over several seeds?
- MC dropout on a model trained without dropout, or a deep ensemble?
- Mask token or removing the tokens of absent players (`"remove"` in shapiq's `ViTTokenModel`)?
  Removal does not work with shared dropout masks yet, as the mask's shape depends on the
  sequence length.
- Should `ProblyViT` switch off the model's own dropout, or reject models that have some?
- probly as an extra in `pyproject.toml` (its own extra, or part of `games`)?
