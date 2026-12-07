"""Render presentation plots using only the already saved benchmark report."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
REPORT = HERE / "benchmark_results.md"
text = REPORT.read_text(encoding="utf-8")

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfe",
        "axes.edgecolor": "#cbd5e1",
        "axes.labelcolor": "#263445",
        "text.color": "#182433",
        "xtick.color": "#465568",
        "ytick.color": "#465568",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "grid.color": "#d8e0e9",
        "grid.alpha": 0.75,
        "legend.frameon": False,
    }
)
COLORS = {"svarm": "#1769aa", "regression": "#e07a2d", "Standard ViT": "#1769aa", "Stage-2 Surrogate ViT": "#dc6b42"}
BUDGETS = [150, 300, 500, 750]


def rows(section: str) -> list[list[str]]:
    match = re.search(rf"## {re.escape(section)}.*?\n\n(.*?)(?=\n## |\Z)", text, re.S)
    if not match:
        raise ValueError(f"Section not found: {section}")
    out = []
    for line in match.group(1).splitlines():
        if line.startswith("|") and not re.match(r"\|[\s:|-]+\|$", line):
            out.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return out[1:]


def list_value(raw: str) -> list[float]:
    raw = raw.strip().strip("`")
    return [float(v) for v in ast.literal_eval(raw)]


def panel_grid(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


# Plot 1: Part B averages and per-image min/max bands.
part_b = rows("Part B: SVARM-IQ and regression vs ExactComputer")
images = ["GoldenRetriever.jpeg", "DogCat.jpeg", "blurryFrog.jpeg", "GuitarDog.jpeg"]
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), constrained_layout=True)
for method in ("svarm", "regression"):
    mse_values, precision_values = [], []
    for budget in BUDGETS:
        selected = [r for r in part_b if r[1] == method and int(r[2]) == budget]
        mse_values.append([float(r[3]) for r in selected])
        precision_values.append([float(r[5]) for r in selected])
    means = [np.mean(v) for v in mse_values]
    lower = [means[i] - min(v) for i, v in enumerate(mse_values)]
    upper = [max(v) - means[i] for i, v in enumerate(mse_values)]
    axes[0].errorbar(BUDGETS, means, yerr=np.array([lower, upper]), marker="o", capsize=4,
                     linewidth=2, color=COLORS[method], label=method.upper(), markersize=6)
    p_means = [np.mean(v) for v in precision_values]
    p_lower = [p_means[i] - min(v) for i, v in enumerate(precision_values)]
    p_upper = [max(v) - p_means[i] for i, v in enumerate(precision_values)]
    axes[1].errorbar(BUDGETS, p_means, yerr=np.array([p_lower, p_upper]), marker="o", capsize=4,
                     linewidth=2, color=COLORS[method], label=method.upper(), markersize=6)
axes[0].set_yscale("log")
axes[0].set_title("k-SII convergence (mean ± min–max across 4 images)")
axes[0].set_xlabel("Evaluation budget")
axes[0].set_ylabel("MSE (log scale)")
axes[0].set_xticks(BUDGETS)
axes[0].legend()
panel_grid(axes[0])
axes[1].set_title("Top-5 pair hit rate (mean ± min–max)")
axes[1].set_xlabel("Evaluation budget")
axes[1].set_ylabel("Precision@5")
axes[1].set_ylim(-0.04, 1.08)
axes[1].set_xticks(BUDGETS)
axes[1].legend()
panel_grid(axes[1])
fig.suptitle("SVARM-IQ and regression convergence", fontsize=15, fontweight="bold")
fig.savefig(HERE / "plot_1_svarm_convergence.png", dpi=240, bbox_inches="tight")
plt.close(fig)


# Parse Part D into a keyed record of exact values already in the report.
part_d = rows("Part D: Standard ViT vs Stage-2 Surrogate ViT")
records = {}
for r in part_d:
    if len(r) < 7:
        continue
    records[(r[0], r[1], r[2])] = {
        "target": r[3],
        "shapley": list_value(r[4]),
        "deletion": list_value(r[5]),
        "singleton": list_value(r[6]),
    }

# Plot 2: four clear panels.
part_c = rows("Part C: 512-coalition runtime comparison (Standard ViT)")
fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
ax = axes[0, 0]
x = np.arange(len(images))
pixel = [float(next(r[1] for r in part_c if r[0] == name)) for name in images]
token = [float(next(r[2] for r in part_c if r[0] == name)) for name in images]
w = 0.34
ax.bar(x - w / 2, pixel, w, label="Pixel nulling", color="#7b8794")
ax.bar(x + w / 2, token, w, label="Bucketed token dropping", color="#218c74")
ax.set_xticks(x, ["Golden\nRetriever", "DogCat", "blurry\nFrog", "GuitarDog"])
ax.set_ylabel("Runtime (s)")
ax.set_title("512-coalition runtime")
ax.legend(fontsize=8)
panel_grid(ax)
ax.text(0.04, 0.95, "1.80× speedup on GuitarDog", transform=ax.transAxes,
        va="top", color="#176b58", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#b8ddd2"})

def draw_deletion(ax: plt.Axes, image: str, notion: str, title: str, ylabel: str) -> None:
    for model in ("Standard ViT", "Stage-2 Surrogate ViT"):
        vals = records[(image, model, notion)]["deletion"]
        ax.plot(np.arange(len(vals)), vals, marker="o", markersize=4, linewidth=2,
                color=COLORS[model], label=model)
    ax.set_title(title)
    ax.set_xlabel("Patches removed (deletion order)")
    ax.set_ylabel(ylabel)
    ax.set_xticks([0, 2, 4, 6, 8, 9])
    ax.legend(fontsize=8)
    panel_grid(ax)

draw_deletion(axes[0, 1], "GoldenRetriever.jpeg", "target_probability",
              "GoldenRetriever · target probability", "Target probability")
draw_deletion(axes[1, 0], "GuitarDog.jpeg", "target_probability",
              "GuitarDog · target probability (acoustic guitar)", "Target probability")
draw_deletion(axes[1, 1], "GuitarDog.jpeg", "epistemic",
              "GuitarDog · epistemic deletion", r"Coalition entropy $H_{epi}(x_S)$")
fig.suptitle("Bucket batching and deletion behavior", fontsize=15, fontweight="bold")
fig.savefig(HERE / "plot_2_speedup_and_deletion.png", dpi=240, bbox_inches="tight")
plt.close(fig)


# Plot 3: patch-wise exact Shapley values and singleton coalition entropies.
patches = [f"({i // 3},{i % 3})" for i in range(9)]
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.3), constrained_layout=True)
for ax, key, title, ylabel in (
    (axes[0], "shapley", r"Exact Shapley attribution $\varphi_i$ · target_probability", r"Shapley attribution $\varphi_i$"),
    (axes[1], "singleton", r"Singleton coalition entropy $H_{epi}(x_{\{i\}})$", r"Epistemic entropy $H_{epi}(x_{\{i\}})$"),
):
    for offset, model in ((-w / 2, "Standard ViT"), (w / 2, "Stage-2 Surrogate ViT")):
        vals = records[("GuitarDog.jpeg", model, "target_probability" if key == "shapley" else "epistemic")][key]
        ax.bar(np.arange(9) + offset, vals, w, color=COLORS[model], label=model)
    ax.set_title(title)
    ax.set_xlabel("Patch (row, column)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(9), patches, rotation=35)
    ax.axhline(0, color="#526273", linewidth=0.9)
    ax.legend(fontsize=8)
    panel_grid(ax)
fig.suptitle("GuitarDog patch attribution and uncertainty", fontsize=15, fontweight="bold")
fig.savefig(HERE / "plot_3_guitardog_attributions.png", dpi=240, bbox_inches="tight")
plt.close(fig)

print("Saved plot_1_svarm_convergence.png")
print("Saved plot_2_speedup_and_deletion.png")
print("Saved plot_3_guitardog_attributions.png")
