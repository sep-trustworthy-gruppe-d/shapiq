"""Explain the uncertainty of a vision transformer with Monte Carlo dropout on a photo of a cat.

This file is what a user of the game writes: the user input. The constants at the top set the
image, the model, the uncertainty setup, and what is explained; :func:`build_predictor` builds
the probly representer from them and hands it to :class:`RepresenterPredictor`.

The script builds the members as a user of the game does: :func:`vit_for_probly` prepares a copy
of a Hugging Face vision transformer, probly inserts shared-mask dropout and builds the
representer, and :class:`RepresenterPredictor` hides the patches of absent players. It explains
the members' total (TU), aleatoric (AU), and epistemic (EU) uncertainty with the exact Shapley
values of four players: the quadrants of the image.

The script prints the Shapley values, checks efficiency and phi_TU = phi_AU + phi_EU, times the
run, and saves two images to ``output/`` next to this file: the crop with its quadrants, and a
heatmap of the Shapley values. The first run downloads the model (about 350 MB).

Run it from the repository root::

    uv run python examples/probly_uncertainty/user_input_cat_example.py
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from probly import method
from probly.representer import representer
from skimage import data
from transformers import ViTForImageClassification, ViTImageProcessor

from shapiq import ExactComputer
from shapiq_games.probly_uncertainty import (
    ProblyUncertaintyGame,
    RepresenterPredictor,
    vit_for_probly,
)
from shapiq_games.vision._regions import token_players

if TYPE_CHECKING:
    from collections.abc import Callable

# --- User input -------------------------------------------------------------------------------
# Diagram: layer 1 "Der User gibt rein", one block per box.

# Image: the cat photo from scikit-image (see load_cat), cropped to a square
CROP = 300  # side of the square crop from the middle of the 300 x 451 photo

# Model: a pretrained vision transformer
MODEL_ID = "google/vit-base-patch32-384"  # 384 x 384 pixels in 32 x 32 patches
PATCH_SIDE = 12  # a 12 x 12 patch grid

# Uncertainty setup: Monte Carlo dropout
P = 0.1  # dropout probability, as in the group's notebook
NUM_SAMPLES = 8  # members, as in the group's notebook
SEED = 0  # picks the members' dropout masks
BATCH_SIZE = 16  # coalitions per forward pass

# What is explained: the players and the uncertainty measures (one game per measure)
GRID = 2  # 2 x 2 players: the quadrants
N_PLAYERS = GRID * GRID
PATCH_PLAYERS = token_players(PATCH_SIDE, GRID, GRID)  # the player of every patch, (12, 12)
UNCERTAINTIES = {"total": "TU", "aleatoric": "AU", "epistemic": "EU"}

# --- Output ------------------------------------------------------------------------------------
QUADRANTS = ("top left", "top right", "bottom left", "bottom right")  # players 0 to 3
OUTPUT = Path(__file__).parent / "output"

# blue = lowers the uncertainty, gray = no effect, red = raises it
DIVERGING = LinearSegmentedColormap.from_list("phi", ["#257de0", "#efefef", "#ec4647"])


def load_cat() -> np.ndarray:
    """Return the middle 300 x 300 of scikit-image's photo of Chelsea the cat (CC0)."""
    image = data.chelsea()  # (300, 451, 3) uint8, ships with scikit-image
    top = (image.shape[0] - CROP) // 2
    left = (image.shape[1] - CROP) // 2
    return image[top : top + CROP, left : left + CROP]


def build_predictor(image: np.ndarray) -> tuple[RepresenterPredictor, list[str]]:
    """Load the model, build the members with probly, and return the predictor and class names."""
    processor = ViTImageProcessor.from_pretrained(MODEL_ID)
    model = ViTForImageClassification.from_pretrained(MODEL_ID).eval()
    pixel_values = processor(images=[image], return_tensors="pt")["pixel_values"]
    categories = [str(model.config.id2label[i]) for i in range(len(model.config.id2label))]

    # Diagram (PIPELINE_NOTES.svg): the user builds the boxes from the bottom up.
    # box "ViT (Kopie)": logits as a tensor, a zero mask token, no dropout of its own
    prepared = vit_for_probly(model)
    # box "probly Representer": shared-mask dropout before every linear layer, NUM_SAMPLES members
    pred = method.dropout(prepared, p=P, predictor_type="logit_classifier", shared_mask=True)
    members = representer(pred, num_samples=NUM_SAMPLES)
    # box "RepresenterPredictor": players -> patch mask, fixed seed
    predictor = RepresenterPredictor(
        members, pixel_values, PATCH_PLAYERS, seed=SEED, batch_size=BATCH_SIZE
    )
    return predictor, categories


def explain(predictor: RepresenterPredictor) -> dict[str, dict]:
    """Return the Shapley values, v(empty), and v(N) of the game for every uncertainty."""
    results = {}
    for uncertainty in UNCERTAINTIES:
        # Diagram: box "ProblyUncertaintyGame", on top of the RepresenterPredictor
        game = ProblyUncertaintyGame(predictor, N_PLAYERS, uncertainty=uncertainty)
        # Diagram: box "ExactComputer"; down: the game, up: the Shapley values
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
    build: Callable[[np.ndarray], tuple[RepresenterPredictor, list[str]]],
    image: np.ndarray,
) -> dict:
    """Build the predictor and explain it, timing both steps."""
    start = time.perf_counter()
    predictor, categories = build(image)
    built = time.perf_counter()
    results = explain(predictor)
    done = time.perf_counter()
    return {
        "name": name,
        "predictor": predictor,
        "categories": categories,
        "results": results,
        "setup": built - start,
        "explain": done - built,
    }


def print_variant(variant: dict) -> None:
    """Print the table of Shapley values and the two checks of one variant."""
    results = variant["results"]
    print(f"\n{variant['name']}")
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


def print_prediction(predictor: RepresenterPredictor, categories: list[str]) -> None:
    """Print the top classes of the whole crop, averaged over the members."""
    probabilities = predictor(np.ones((1, N_PLAYERS), dtype=bool))[0].mean(axis=0)
    print(f"Prediction of the whole crop (mean over {NUM_SAMPLES} members):")
    for index in np.argsort(probabilities)[::-1][:3]:
        print(f"  {probabilities[index]:.3f}  {categories[index]}")


def pixel_players() -> np.ndarray:
    """Return the player of every pixel of the crop, from the player of every patch."""
    patch = np.arange(CROP) * PATCH_SIDE // CROP  # the patch row (and column) of every pixel
    return PATCH_PLAYERS[np.ix_(patch, patch)]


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
                ax.set_ylabel(variant["name"])
    colorbar = fig.colorbar(image_layer, ax=axes, shrink=0.8)
    colorbar.set_label("Shapley value in nats (red raises, blue lowers the uncertainty)")
    fig.suptitle(f"MC dropout on the cat: p = {P}, {NUM_SAMPLES} members, seed {SEED}")
    fig.savefig(path, dpi=150, bbox_inches="tight")  # tight: keeps the colorbar label whole
    plt.close(fig)


def main() -> None:
    """Explain the members, print the results, and save the two images."""
    # Diagram: box "user_input_cat_example.py (Start)", the top of the call chain
    image = load_cat()
    variants = [run("MC dropout", build_predictor, image)]

    print_prediction(variants[0]["predictor"], variants[0]["categories"])
    for variant in variants:
        print_variant(variant)

    # Diagram: box "Ausgabe"; the table is printed above, the two images are written to output/
    OUTPUT.mkdir(exist_ok=True)
    regions = pixel_players()
    save_quadrants(image, regions, OUTPUT / "quadrants.png")
    save_heatmap(image, regions, variants, OUTPUT / "shapley_heatmap.png")
    print(f"\nSaved {OUTPUT / 'quadrants.png'} and {OUTPUT / 'shapley_heatmap.png'}")


if __name__ == "__main__":
    main()
