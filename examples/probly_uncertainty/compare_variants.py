"""Compare the two member predictors of the probly uncertainty game on a photo of a cat.

Variant A wires a probly representer around a Hugging Face vision transformer by hand and hands
it to :class:`RepresenterPredictor`; variant B, :class:`ProblyViT`, does the same in one call.
Both explain the total (TU), aleatoric (AU), and epistemic (EU) uncertainty of Monte Carlo
dropout with the exact Shapley values of four players: the quadrants of the image.

The script prints the Shapley values of both variants, checks efficiency and
phi_TU = phi_AU + phi_EU, times both variants, and saves two images to ``output/`` next to this
file: the crop with its quadrants, and a heatmap of the Shapley values. The first run downloads
the model (about 350 MB).

Run it from the repository root::

    uv run python examples/probly_uncertainty/compare_variants.py
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from probly import method
from probly.representer import representer
from skimage import data
from transformers import ViTForImageClassification, ViTImageProcessor

from shapiq import ExactComputer
from shapiq_games.probly_uncertainty import (
    ProblyUncertaintyGame,
    ProblyViT,
    RepresenterPredictor,
)
from shapiq_games.vision._regions import token_players
from shapiq_games.vision._vit import VIT_MODEL_ID

if TYPE_CHECKING:
    from collections.abc import Callable

P = 0.1  # dropout probability, as in the group's notebook
NUM_SAMPLES = 8  # members, as in the group's notebook
SEED = 0
BATCH_SIZE = 16
GRID = 2  # 2 x 2 players: the quadrants
N_PLAYERS = GRID * GRID
CROP = 300  # side of the square crop from the middle of the 300 x 451 photo

QUADRANTS = ("top left", "top right", "bottom left", "bottom right")  # players 0 to 3
UNCERTAINTIES = {"total": "TU", "aleatoric": "AU", "epistemic": "EU"}
OUTPUT = Path(__file__).parent / "output"

# blue = lowers the uncertainty, gray = no effect, red = raises it
DIVERGING = LinearSegmentedColormap.from_list("phi", ["#257de0", "#efefef", "#ec4647"])


def load_cat() -> np.ndarray:
    """Return the middle 300 x 300 of scikit-image's photo of Chelsea the cat (CC0)."""
    image = data.chelsea()  # (300, 451, 3) uint8, ships with scikit-image
    top = (image.shape[0] - CROP) // 2
    left = (image.shape[1] - CROP) // 2
    return image[top : top + CROP, left : left + CROP]


class Logits(torch.nn.Module):
    """Variant A by hand: return the logits of the Hugging Face model as a tensor, for probly."""

    def __init__(self, model: ViTForImageClassification) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, pixel_values: torch.Tensor, bool_masked_pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.model(pixel_values=pixel_values, bool_masked_pos=bool_masked_pos).logits


def build_variant_a(image: np.ndarray) -> RepresenterPredictor:
    """Load the model and build the representer by hand, as the docstring of variant A says."""
    processor = ViTImageProcessor.from_pretrained(VIT_MODEL_ID)
    model = ViTForImageClassification.from_pretrained(VIT_MODEL_ID).eval()
    # the classifier has no mask token; a zero one, as in shapiq's ViTTokenModel and variant B.
    # The model's own dropout is 0.0, so unlike variant B there is nothing to switch off.
    hidden_size = model.config.hidden_size
    model.vit.embeddings.mask_token = torch.nn.Parameter(torch.zeros(1, 1, hidden_size))
    dropout_model = method.dropout(
        Logits(model), p=P, predictor_type="logit_classifier", shared_mask=True
    )
    members = representer(dropout_model, num_samples=NUM_SAMPLES)
    pixel_values = processor(images=[image], return_tensors="pt")["pixel_values"]
    side = model.config.image_size // model.config.patch_size  # 12 patches per side
    return RepresenterPredictor(
        members,
        pixel_values,
        token_players(side, GRID, GRID),
        seed=SEED,
        batch_size=BATCH_SIZE,
    )


def build_variant_b(image: np.ndarray) -> ProblyViT:
    """Load the model and build everything in one call."""
    return ProblyViT.from_pretrained(
        image, grid=GRID, p=P, num_samples=NUM_SAMPLES, seed=SEED, batch_size=BATCH_SIZE
    )


def explain(predictor: RepresenterPredictor | ProblyViT) -> dict[str, dict]:
    """Return the Shapley values, v(empty), and v(N) of the game for every uncertainty."""
    results = {}
    for uncertainty in UNCERTAINTIES:
        game = ProblyUncertaintyGame(predictor, N_PLAYERS, uncertainty=uncertainty)
        values = ExactComputer(game, N_PLAYERS)(index="SV", order=1)
        grand = float(game(np.ones((1, N_PLAYERS), dtype=bool))[0])  # centered: v(N) - v(empty)
        results[uncertainty] = {
            "phi": np.array([values[(player,)] for player in range(N_PLAYERS)]),
            "empty": game.empty_value,
            "grand": grand + game.empty_value,
        }
    return results


def run(
    name: str,
    build: Callable[[np.ndarray], RepresenterPredictor | ProblyViT],
    image: np.ndarray,
) -> dict:
    """Build a variant and explain it, timing both steps."""
    start = time.perf_counter()
    predictor = build(image)
    built = time.perf_counter()
    results = explain(predictor)
    done = time.perf_counter()
    return {
        "name": name,
        "predictor": predictor,
        "results": results,
        "setup": built - start,
        "explain": done - built,
    }


def print_variant(variant: dict) -> None:
    """Print the table of Shapley values and the two checks of one variant."""
    results = variant["results"]
    print(f"\nVariant {variant['name']}")
    print(f"  setup (load model, build members): {variant['setup']:6.2f} s")
    print(f"  Shapley values (3 games, exact):    {variant['explain']:6.2f} s")
    header = "".join(f"{'phi_' + short:>10}" for short in UNCERTAINTIES.values())
    print(f"\n  {'player':<16}{header}")
    for player, quadrant in enumerate(QUADRANTS):
        row = "".join(f"{results[u]['phi'][player]:>+10.4f}" for u in UNCERTAINTIES)
        print(f"  {player} {quadrant:<14}{row}")
    rows = {
        "sum of phi": [results[u]["phi"].sum() for u in UNCERTAINTIES],
        "v(N) - v(empty)": [results[u]["grand"] - results[u]["empty"] for u in UNCERTAINTIES],
        "v(empty)": [results[u]["empty"] for u in UNCERTAINTIES],
        "v(N)": [results[u]["grand"] for u in UNCERTAINTIES],
    }
    for label, numbers in rows.items():
        print(f"  {label:<16}" + "".join(f"{number:>+10.4f}" for number in numbers))

    efficiency = max(
        abs(results[u]["phi"].sum() - (results[u]["grand"] - results[u]["empty"]))
        for u in UNCERTAINTIES
    )
    phi = {u: results[u]["phi"] for u in UNCERTAINTIES}
    additivity = np.abs(phi["total"] - (phi["aleatoric"] + phi["epistemic"])).max()
    print("\n  checks (both should be about 0):")
    print(f"    efficiency, max |sum phi - (v(N) - v(empty))|: {efficiency:.2e}")
    print(f"    additivity, max |phi_TU - (phi_AU + phi_EU)|:  {additivity:.2e}")


def print_prediction(predictor: ProblyViT) -> None:
    """Print the top classes of the whole crop, averaged over the members."""
    probabilities = predictor(np.ones((1, N_PLAYERS), dtype=bool))[0].mean(axis=0)
    print(f"Prediction of the whole crop (mean over {NUM_SAMPLES} members):")
    for index in np.argsort(probabilities)[::-1][:3]:
        print(f"  {probabilities[index]:.3f}  {predictor.categories[index]}")


def pixel_players(predictor: ProblyViT) -> np.ndarray:
    """Return the player of every pixel of the crop, from the player of every patch."""
    side = predictor.patch_players.shape[0]
    patch = np.arange(CROP) * side // CROP  # the patch row (and column) of every pixel
    return predictor.patch_players[np.ix_(patch, patch)]


def save_quadrants(image: np.ndarray, regions: np.ndarray, path: Path) -> None:
    """Save the crop with the borders and names of the players."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image)
    ax.contour(regions, levels=np.arange(N_PLAYERS) + 0.5, colors="white", linewidths=2)
    for player, quadrant in enumerate(QUADRANTS):
        rows, cols = np.nonzero(regions == player)
        ax.text(
            cols.mean(),
            rows.mean(),
            f"{player}\n{quadrant}",
            ha="center",
            va="center",
            fontsize=11,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
    ax.set_title(f"Players: the quadrants of the {CROP} x {CROP} crop")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_heatmap(image: np.ndarray, regions: np.ndarray, variants: list[dict], path: Path) -> None:
    """Save one panel per variant (rows) and uncertainty (columns), on one color scale."""
    limit = max(np.abs(v["results"][u]["phi"]).max() for v in variants for u in UNCERTAINTIES)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)
    gray = image.mean(axis=2)
    fig, axes = plt.subplots(
        len(variants), len(UNCERTAINTIES), figsize=(11, 3.8 * len(variants)), squeeze=False
    )
    for row, variant in enumerate(variants):
        for col, (uncertainty, short) in enumerate(UNCERTAINTIES.items()):
            ax = axes[row, col]
            phi = variant["results"][uncertainty]["phi"]
            ax.imshow(gray, cmap="gray")
            image_layer = ax.imshow(phi[regions], cmap=DIVERGING, norm=norm, alpha=0.7)
            for player in range(N_PLAYERS):
                rows, cols = np.nonzero(regions == player)
                ax.text(
                    cols.mean(),
                    rows.mean(),
                    f"{phi[player]:+.3f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
                )
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"phi_{short} ({uncertainty})")
            if col == 0:
                ax.set_ylabel(f"Variant {variant['name']}")
    colorbar = fig.colorbar(image_layer, ax=axes, shrink=0.8)
    colorbar.set_label("Shapley value in nats (red raises, blue lowers the uncertainty)")
    fig.suptitle(f"MC dropout on the cat: p = {P}, {NUM_SAMPLES} members, seed {SEED}")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Explain both variants, print the comparison, and save the two images."""
    image = load_cat()
    variants = [run("A", build_variant_a, image), run("B", build_variant_b, image)]
    variant_b = variants[1]["predictor"]

    print_prediction(variant_b)
    for variant in variants:
        print_variant(variant)
    difference = max(
        np.abs(variants[0]["results"][u]["phi"] - variants[1]["results"][u]["phi"]).max()
        for u in UNCERTAINTIES
    )
    print(f"\nA vs. B, max |phi_A - phi_B| over all games: {difference:.2e}")

    OUTPUT.mkdir(exist_ok=True)
    regions = pixel_players(variant_b)
    save_quadrants(image, regions, OUTPUT / "quadrants.png")
    save_heatmap(image, regions, variants, OUTPUT / "shapley_heatmap.png")
    print(f"\nSaved {OUTPUT / 'quadrants.png'} and {OUTPUT / 'shapley_heatmap.png'}")


if __name__ == "__main__":
    main()
