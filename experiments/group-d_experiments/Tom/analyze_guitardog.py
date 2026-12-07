"""Isolated GuitarDog MC-dropout and exact 3x3 k-SII analysis.

Reads only GuitarDog.jpeg and the existing Stage-2 checkpoint. It never trains.
"""
from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

try:
    import shapiq.tree.conversion.cext  # noqa: F401
except ImportError:
    _stub = types.ModuleType("shapiq.tree.conversion.cext")
    _stub.create_edge_tree_arrays = None  # type: ignore[attr-defined]
    sys.modules["shapiq.tree.conversion.cext"] = _stub

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent
PROBLY_TOM = HERE.parents[3] / "probly" / "experiments" / "group-d_experiments" / "Tom"
IMAGE_PATH = PROBLY_TOM / "Pictures" / "GuitarDog.jpeg"
CHECKPOINT = PROBLY_TOM / "checkpoints" / "vit_surrogate.pt"
GRID = (3, 3)
N_SAMPLES = 4
SEED = 42

sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(PROBLY_TOM))
from Tom.games import ProblyImageGame
from Tom.probly_adapter import ProblyModelWrapper
from shapiq import ExactComputer
from vit_probly_bridge import build_probly_vit, load_vit_surrogate


class TorchMCDropout:
    def __init__(self, model: torch.nn.Module, samples: int = N_SAMPLES):
        self.model = model
        self.samples = samples

    def __call__(self, images: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.asarray(images), dtype=torch.float32,
                             device=next(self.model.parameters()).device)
        modules = [m for m in self.model.modules() if isinstance(m, torch.nn.Dropout)]
        states = [m.training for m in modules]
        for module in modules:
            module.train(True)
        try:
            with torch.inference_mode():
                draws = []
                for _ in range(self.samples):
                    logits = self.model(x)
                    if isinstance(logits, (tuple, list)):
                        logits = logits[0]
                    draws.append(logits.softmax(-1).cpu().numpy())
            return np.stack(draws, axis=1)
        finally:
            for module, training in zip(modules, states):
                module.train(training)


def load_image() -> np.ndarray:
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(IMAGE_PATH)
    image = Image.open(IMAGE_PATH).convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    x = np.asarray(image, dtype=np.float32) / 255.0
    x = (x - np.asarray([.485, .456, .406], dtype=np.float32)) / np.asarray(
        [.229, .224, .225], dtype=np.float32
    )
    return x.transpose(2, 0, 1)


def all_coalitions() -> np.ndarray:
    ids = np.arange(1 << 9, dtype=np.uint16)
    return ((ids[:, None] >> np.arange(9, dtype=np.uint16)) & 1).astype(bool)


def entropy(probability: np.ndarray) -> float:
    p = np.clip(probability, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum())


def exact_game(image, predictor, target, notion, *, segmentation="grid", batch_size=64):
    wrapper = ProblyModelWrapper(predictor, num_samples=N_SAMPLES, mc_chunk_size=4)
    game = ProblyImageGame(image, wrapper, notion=notion, target_class=target,
                           segmentation=segmentation, grid=GRID, batch_size=batch_size)
    masks = all_coalitions()
    started = time.perf_counter()
    values = game.value_function(masks)  # Batched GPU evaluation; seeds cache used by ExactComputer.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    interactions = ExactComputer(game)(index="k-SII", order=2).interactions
    first = np.asarray([float(interactions.get((i,), 0.0)) for i in range(9)])
    pairs = {(int(k[0]), int(k[1])): float(v) for k, v in interactions.items() if len(k) == 2}
    return {"values": values, "first": first, "pairs": pairs, "elapsed": elapsed,
            "game": game}


def top_pairs(pairs, n=5):
    return sorted(pairs.items(), key=lambda item: abs(item[1]), reverse=True)[:n]


def patch_name(i):
    return f"({i // 3},{i % 3})"


def top_name(categories, i):
    name = categories[i]
    return name.replace(",", "") if isinstance(name, str) else str(name)


def overlay_heat(ax, image, values, title, *, cmap="coolwarm", interactions=None):
    from Tom.visualization import display_image
    rgb = display_image(image)
    ax.imshow(rgb)
    vals = np.asarray(values, dtype=float).reshape(3, 3)
    yy, xx = np.indices((224, 224))
    heat = vals[yy * 3 // 224, xx * 3 // 224]
    lim = max(float(np.max(np.abs(vals))), 1e-9)
    im = ax.imshow(heat, cmap=cmap, alpha=.62, vmin=-lim, vmax=lim)
    centers = [(x, y) for y in (224 / 6, 224 / 2, 224 * 5 / 6)
               for x in (224 / 6, 224 / 2, 224 * 5 / 6)]
    for i, (cx, cy) in enumerate(centers):
        ax.text(cx, cy, f"{vals.flat[i]:+.4f}", ha="center", va="center", color="white",
                fontsize=8, weight="bold", bbox={"facecolor": "black", "alpha": .62,
                                                    "edgecolor": "white", "pad": 2})
    if interactions:
        max_pair = max((abs(v) for v in interactions.values()), default=1.0) or 1.0
        for (i, j), value in top_pairs(interactions):
            (x0, y0), (x1, y1) = centers[i], centers[j]
            ax.plot([x0, x1], [y0, y1], color="#ffe34d" if value >= 0 else "#35efff",
                    linewidth=1.0 + 2.3 * abs(value) / max_pair, alpha=.95)
    ax.set_title(title, fontsize=11, weight="semibold")
    ax.axis("off")
    cb = ax.figure.colorbar(im, ax=ax, fraction=.047, pad=.025)
    cb.ax.tick_params(labelsize=7)
    return im


def make_figure(image, vit_metrics, vit_target, vit_epi, simplex_samples, top3, categories,
                vgg_target, standard_phi, surrogate_phi, pixel_seconds, token_seconds):
    from Tom.visualization import display_image
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), constrained_layout=True)
    ax = axes[0, 0]
    ax.imshow(display_image(image))
    for edge in (224 / 3, 448 / 3):
        ax.axhline(edge, color="white", linewidth=1.8)
        ax.axvline(edge, color="white", linewidth=1.8)
    info = (f"Top-1: {top_name(categories, vit_metrics['top1'])}\n"
            f"p̄ = {vit_metrics['confidence']:.3f}   Δp = {vit_metrics['width']:.3f}\n"
            f"H_epi = {vit_metrics['h_epi']:.3f}")
    ax.text(.025, .025, info, transform=ax.transAxes, ha="left", va="bottom", color="white",
            fontsize=10, bbox={"facecolor": "black", "alpha": .76, "pad": 6})
    ax.set_title("GuitarDog.jpeg · ViT + MC-Dropout", fontsize=11, weight="semibold")
    ax.axis("off")

    overlay_heat(axes[0, 1], image, vit_target["first"],
                 r"ViT target_probability · exact Shapley $\varphi_i$")
    overlay_heat(axes[0, 2], image, vit_epi["first"],
                 r"ViT epistemic · $\varphi_i$ + top-5 $\phi_{i,j}$",
                 interactions=vit_epi["pairs"])

    from Tom.visualization import plot_credal_simplex
    labels = [top_name(categories, i) for i in top3]
    plot_credal_simplex(simplex_samples, axes[1, 0], class_indices=top3,
                        class_names=labels, title="ViT credal simplex · top-3 classes")

    overlay_heat(axes[1, 1], image, vgg_target["first"],
                 r"VGG-16 target_probability · exact Shapley $\varphi_i$")

    ax = axes[1, 2]
    pos = np.arange(9)
    width = .37
    ax.bar(pos - width / 2, standard_phi, width, color="#1769aa", label="Standard ViT")
    ax.bar(pos + width / 2, surrogate_phi, width, color="#e47742", label="Stage-2 Surrogate ViT")
    ax.axhline(0, color="#536273", linewidth=.8)
    ax.set_xticks(pos, [patch_name(i) for i in range(9)], rotation=35)
    ax.set_xlabel("Patch (row, column)")
    ax.set_ylabel(r"Exact Shapley attribution $\varphi_i$")
    speedup = pixel_seconds / token_seconds if token_seconds else float("inf")
    ax.set_title(f"Standard vs Stage-2 · token speedup {speedup:.2f}×", fontsize=11, weight="semibold")
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, speedup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained", action="store_true", help="load cached ImageNet weights")
    args = parser.parse_args()
    if not args.pretrained:
        parser.error("pass --pretrained")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Existing Stage-2 checkpoint is required; training is disabled: {CHECKPOINT}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this isolated run")

    started = time.perf_counter()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = "cuda"
    from torchvision.models import VGG16_Weights, vgg16
    import timm

    categories = VGG16_Weights.DEFAULT.meta["categories"]
    image = load_image()
    coalitions = all_coalitions()
    standard_model = timm.create_model("vit_small_patch16_224", pretrained=True,
                                       drop_rate=.3, pos_drop_rate=.3)
    standard = build_probly_vit(standard_model, num_samples=N_SAMPLES, dropout_p=0.0,
                                device=device, mean=(0., 0., 0.), std=(1., 1., 1.))
    surrogate_model = timm.create_model("vit_small_patch16_224", pretrained=True,
                                        drop_rate=.3, pos_drop_rate=.3)
    load_vit_surrogate(surrogate_model, CHECKPOINT)
    surrogate = build_probly_vit(surrogate_model, num_samples=N_SAMPLES, dropout_p=0.0,
                                 device=device, mean=(0., 0., 0.), std=(1., 1., 1.))

    standard_samples = standard.predict(image[None], num_samples=N_SAMPLES)[0]
    mean_prob = standard_samples.mean(axis=0)
    target = int(mean_prob.argmax())
    top3 = np.argsort(mean_prob)[-3:][::-1].tolist()
    h_total = entropy(mean_prob)
    h_alea = float(np.mean([entropy(p) for p in standard_samples]))
    metrics = {"top1": target, "confidence": float(mean_prob[target]),
               "lo": float(standard_samples[:, target].min()),
               "hi": float(standard_samples[:, target].max())}
    metrics["width"] = metrics["hi"] - metrics["lo"]
    metrics["h_total"], metrics["h_alea"], metrics["h_epi"] = h_total, h_alea, h_total - h_alea

    # One shared prediction cache ensures identical Monte Carlo draws for both notions.
    standard_target = exact_game(image, standard, target, "target_probability", batch_size=64)
    standard_epi = exact_game(image, standard, target, "epistemic", batch_size=64)
    surrogate_target = exact_game(image, surrogate, target, "target_probability", batch_size=64)

    # Bucketed native token dropping and pixel masking, both over the same 512 coalitions.
    pixel_seconds = standard_target["elapsed"]
    token_game = ProblyImageGame(image, ProblyModelWrapper(standard, num_samples=N_SAMPLES),
                                 notion="target_probability", target_class=target,
                                 segmentation="patches", grid=GRID, batch_size=64)
    token_started = time.perf_counter()
    token_game.value_function(coalitions)
    torch.cuda.synchronize()
    token_seconds = time.perf_counter() - token_started

    vgg_model = vgg16(weights=VGG16_Weights.DEFAULT).to(device).eval()
    for module in vgg_model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = .3
    vgg_predictor = TorchMCDropout(vgg_model)
    vgg_samples = vgg_predictor(image[None])[0]
    vgg_mean = vgg_samples.mean(axis=0)
    vgg_top = int(vgg_mean.argmax())
    vgg_target = exact_game(image, vgg_predictor, vgg_top, "target_probability", batch_size=16)

    fig, speedup = make_figure(image, metrics, standard_target, standard_epi,
                               standard_samples[None], top3, categories, vgg_target,
                               standard_target["first"], surrogate_target["first"],
                               pixel_seconds, token_seconds)
    output_png = HERE / "guitardog_complete_analysis.png"
    fig.savefig(output_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    target_pairs = top_pairs(standard_target["pairs"])
    epi_pairs = top_pairs(standard_epi["pairs"])
    lines = [
        "# GuitarDog single-image analysis", "",
        "Image: `GuitarDog.jpeg` only. ImageNet resize 224×224, /255, mean/std normalization, CHW.",
        f"GPU: `{torch.cuda.get_device_name(0)}`. MC-Dropout samples: `{N_SAMPLES}`; seed `{SEED}`.",
        "Exact `k-SII`, `max_order=2`, 3×3=9 players, all 512 coalitions via `ExactComputer`.",
        "Stage-2 used the existing checkpoint; no training was run.", "",
        "## ViT + Probly MC-Dropout", "",
        f"- Top-1: **{top_name(categories, target)}** (ImageNet {target})",
        f"- Mean confidence p̄: `{metrics['confidence']:.6f}`; credal interval: "
        f"`[{metrics['lo']:.6f}, {metrics['hi']:.6f}]`; Δp: `{metrics['width']:.6f}`",
        f"- Entropies (nats): H_total `{h_total:.6f}`, H_alea `{h_alea:.6f}`, "
        f"H_epi `{metrics['h_epi']:.6f}`", "",
        "### target_probability · exact first-order Shapley φᵢ", "",
        "| Patch | φᵢ |", "|---|---:|",
    ]
    lines += [f"| {patch_name(i)} | {v:+.7f} |" for i, v in enumerate(standard_target["first"])]
    lines += ["", "### epistemic · exact first-order Shapley φᵢ", "", "| Patch | φᵢ |", "|---|---:|"]
    lines += [f"| {patch_name(i)} | {v:+.7f} |" for i, v in enumerate(standard_epi["first"])]
    lines += ["", "### Top-5 2-way k-SII interactions", "",
              "| target_probability pair | φᵢⱼ |", "|---|---:|"]
    lines += [f"| {patch_name(i)} ↔ {patch_name(j)} | {v:+.7f} |" for (i, j), v in target_pairs]
    lines += ["", "| epistemic pair | φᵢⱼ |", "|---|---:|"]
    lines += [f"| {patch_name(i)} ↔ {patch_name(j)} | {v:+.7f} |" for (i, j), v in epi_pairs]
    lines += ["", "## Direct model / masking comparisons", "",
              f"- VGG-16 top-1: **{top_name(categories, vgg_top)}** (ImageNet {vgg_top}), "
              f"mean confidence `{vgg_mean[vgg_top]:.6f}`; heatmap shows exact target_probability φᵢ.",
              f"- Stage-2 target-probability φᵢ vs standard ViT: see bottom-right panel; "
              f"target class held fixed at standard ViT top-1 ({target}).",
              f"- Standard ViT 512-coalition wall time: pixel nulling `{pixel_seconds:.3f}s`; "
              f"bucketed token dropping `{token_seconds:.3f}s`; speedup `{speedup:.2f}×`.",
              f"- Total isolated analysis wall time: `{elapsed:.2f}s`.", "",
              f"Saved figure: `{output_png.name}`.", ""]
    (HERE / "guitardog_results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"ViT top-1 {top_name(categories, target)} ({target}); p={metrics['confidence']:.4f}; "
          f"H_epi={metrics['h_epi']:.4f}")
    print(f"VGG top-1 {top_name(categories, vgg_top)} ({vgg_top}); p={vgg_mean[vgg_top]:.4f}")
    print(f"Pixel={pixel_seconds:.2f}s; token={token_seconds:.2f}s; speedup={speedup:.2f}x")
    print(f"Total={elapsed:.2f}s; wrote {output_png.name} and guitardog_results.md")


if __name__ == "__main__":
    main()
