"""Benchmark pixel masking vs ViT token dropping and SVARM-IQ vs exact SLIC k-SII.

Run from this repository with ``python experiments/group-d_experiments/Tom/benchmark_svarm_and_vit.py --pretrained``.
"""
from __future__ import annotations

import argparse
import sys
import time
import tempfile
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Tom import ProblyImageExplainer, ProblyModelWrapper
from Tom.games import ProblyImageGame
from Tom.models import ViTShapleyBackbone
from Tom.run_demo import MCDropoutPredictor
from shapiq import ExactComputer

DEFAULT_IMAGES = (Path(__file__).resolve().parents[4] / "probly" / "experiments" / "group-d_experiments" / "Tom" / "Pictures")
IMAGE_NAMES = ("GoldenRetriever.jpeg", "DogCat.jpeg", "blurryFrog.jpeg")
BUDGETS = (150, 300, 500, 750)



class BenchmarkViTPredictor:
    """User-side MC-Dropout callable with an optimized token-mask path."""
    def __init__(self, backbone, samples=16):
        self.backbone = backbone
        self.mc = MCDropoutPredictor(backbone.model, samples=samples)

    def __call__(self, images):
        return self.mc(images)

    def predict_tokens(self, images, active_patches):
        return self.backbone.predict_tokens(images, active_patches)

    def predict_token_samples(self, images, active_patches, num_samples=16):
        return self.backbone.predict_token_samples(images, active_patches, num_samples=num_samples)

def load_images(folder):
    from PIL import Image
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    result = []
    for name in IMAGE_NAMES:
        path = folder / name
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        array = (np.asarray(image, dtype=np.float32) / 255 - mean) / std
        result.append((name, array.transpose(2, 0, 1)))
    if not result:
        raise FileNotFoundError(f"No benchmark images found in {folder}")
    return result


def top5(interactions):
    return {key for key, _ in sorted(((k, v) for k, v in interactions.items() if len(k) == 2),
                                     key=lambda kv: abs(kv[1]), reverse=True)[:5]}


def scores(iv):
    return {tuple(key): float(value) for key, value in iv.interactions.items()}


def compare(gt, approx):
    keys = set(gt) | set(approx)
    errors = np.array([approx.get(key, 0.) - gt.get(key, 0.) for key in keys])
    a, b = top5(gt), top5(approx)
    return float(np.mean(errors ** 2)), float(np.mean(np.abs(errors))), len(a & b) / 5


def benchmark_image(name, image, model, backbone, budgets, random_state, approximators, n_segments=10):
    # Pixel-space masking and native token dropping use the same 3x3 super-patch grid.
    patch_grid = (3, 3)
    rows = []
    for method, segmentation in (("Pixel nulling", "grid"), ("Token dropping", "patches")):
        game = ProblyImageGame(image, model, notion="epistemic", segmentation=segmentation,
                               grid=patch_grid, batch_size=8)
        started = time.perf_counter()
        values = game(np.eye(game.n_players, dtype=bool))
        elapsed = time.perf_counter() - started
        # Deletion curve: remove players in descending contribution order.
        order = np.argsort(-values)
        deletion = []
        coalition = np.ones(game.n_players, dtype=bool)
        for player in order:
            coalition[player] = False
            deletion.append(float(game(coalition[None, :])[0]))
        rows.append({"image": name, "method": method, "seconds": elapsed,
                     "epistemic": values.tolist(), "deletion": deletion})

    slic_game = ProblyImageGame(image, model, notion="epistemic", segmentation="slic", n_segments=n_segments)
    exact = scores(ExactComputer(slic_game)(index="k-SII", order=2))
    for approximator in approximators:
        for budget in budgets:
            started = time.perf_counter()
            iv = ProblyImageExplainer(image, model, notion="epistemic", segmentation="slic",
                n_segments=n_segments, index="k-SII", max_order=2, approximator=approximator,
                budget=budget, random_state=random_state).explain()
            seconds = time.perf_counter() - started
            mse, mae, precision = compare(exact, scores(iv))
            rows.append({"image": name, "approximator": approximator, "budget": budget,
                         "mse": mse, "mae": mae, "precision_at_5": precision, "seconds": seconds})
    return rows


def save_outputs(rows, outdir):
    import matplotlib.pyplot as plt
    masking = [row for row in rows if "method" in row]
    approximation = [row for row in rows if "approximator" in row]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for method in ("Pixel nulling", "Token dropping"):
        selected = [r for r in masking if r["method"] == method]
        if selected:
            width = max(len(r["deletion"]) for r in selected)
            curves = [np.pad(r["deletion"], (0, width-len(r["deletion"])), constant_values=np.nan) for r in selected]
            axes[0, 0].plot(np.nanmean(curves, axis=0), marker="o", label=method)
            widths = max(len(r["epistemic"]) for r in selected)
            epis = [np.pad(r["epistemic"], (0, widths-len(r["epistemic"])), constant_values=np.nan) for r in selected]
            axes[0, 1].plot(np.nanmean(epis, axis=0), marker="o", label=method)
            axes[1, 0].bar(method, np.mean([r["seconds"] for r in selected]))
    axes[0, 0].set(title="Deletion curve", xlabel="Removed players", ylabel="Epistemic uncertainty")
    axes[0, 0].legend()
    axes[0, 1].set(title="Epistemic values by player", xlabel="Player index", ylabel="Epistemic uncertainty")
    axes[0, 1].legend()
    axes[1, 0].set(title="Masking runtime", ylabel="Seconds")
    for approximator in sorted({r["approximator"] for r in approximation}):
        selected = [r for r in approximation if r["approximator"] == approximator]
        budgets = sorted({r["budget"] for r in selected})
        axes[1, 1].plot(budgets, [np.mean([r["mse"] for r in selected if r["budget"] == b]) for b in budgets],
                     marker="o", label=approximator)
    axes[1, 1].set(title="SLIC k-SII MSE vs exact", xlabel="Evaluation budget", ylabel="MSE")
    axes[1, 1].legend(); fig.tight_layout(); fig.savefig(outdir / "svarm_vs_groundtruth.png", dpi=160); plt.close(fig)
    # Additional panel data for requested mask comparison is captured in report tables.
    lines = ["# SVARM-IQ and ViT masking benchmark", "",
             "Exact reference: SLIC with 10 players, epistemic score, k-SII through order 2. ",
             "Top-5 precision is the overlap of the five largest absolute pair interactions.", "",
             "## Part A: masking comparison", "",
             "| Image | Masking | Runtime (s) | Epistemic values (player order) |", "|---|---|---:|---|"]
    for row in masking:
        lines.append(f"| {row['image']} | {row['method']} | {row['seconds']:.3f} | `{np.round(row['epistemic'], 5).tolist()}` |")
    lines += ["", "## Part B: SVARM-IQ and regression vs ExactComputer", "",
              "| Image | Method | Budget | MSE | MAE | Precision@5 | Runtime (s) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in approximation:
        lines.append(f"| {row['image']} | {row['approximator']} | {row['budget']} | {row['mse']:.6g} | {row['mae']:.6g} | {row['precision_at_5']:.3f} | {row['seconds']:.3f} |")
    (outdir / "benchmark_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")



class SmokePredictor:
    """Tiny deterministic predictor with a token-dropping interface for CPU smoke checks."""
    def __init__(self):
        self.patch_embed = SimpleNamespace(patch_size=(2, 2))

    def __call__(self, images):
        x = np.asarray(images)
        signal = x.reshape(len(x), -1).mean(axis=1)
        p = 1.0 / (1.0 + np.exp(-signal))
        base = np.stack((1 - p, p), axis=-1)
        # Distinct but valid sample draws exercise epistemic scoring and sample protocol.
        return np.stack((base, np.roll(base, 1, axis=1), base), axis=1)

    def predict_tokens(self, images, active_patches):
        active = np.asarray(active_patches, dtype=float).mean(axis=1)
        return np.stack((-active, active), axis=1)

    def predict_token_samples(self, images, active_patches, num_samples=3):
        logits = self.predict_tokens(images, active_patches)
        return np.stack([logits + ((i % 2) * 0.1) for i in range(num_samples)], axis=1)


def run_smoke_test():
    """Exercise both benchmark branches using a tiny CPU-only synthetic setup."""
    started = time.perf_counter()
    image = np.linspace(0, 1, 3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8)
    model = ProblyModelWrapper(SmokePredictor(), num_samples=3)
    rows = benchmark_image("synthetic-8x8", image, model, None, (20,), 7,
                           ("svarm",), n_segments=4)
    if len([row for row in rows if "method" in row]) != 2:
        raise AssertionError("Smoke test did not complete both masking paths")
    if not any("approximator" in row for row in rows):
        raise AssertionError("Smoke test did not complete the SVARM comparison")
    with tempfile.TemporaryDirectory(prefix="shapiq-vit-smoke-") as temp_dir:
        output_dir = Path(temp_dir)
        save_outputs(rows, output_dir)
        expected = (output_dir / "svarm_vs_groundtruth.png", output_dir / "benchmark_results.md")
        for path in expected:
            if not path.is_file() or path.stat().st_size == 0:
                raise AssertionError(f"Smoke test output missing or empty: {path.name}")
    elapsed = time.perf_counter() - started
    print(f"CPU smoke test passed: pixel/token masking, SVARM vs exact, PNG + Markdown ({elapsed:.2f}s)")
    if elapsed >= 5:
        raise AssertionError(f"CPU smoke test took {elapsed:.2f}s; expected under 5s")


def resolve_device(device):
    return ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained", action="store_true", help="load ImageNet pretrained timm ViT")
    parser.add_argument("--smoke-test", action="store_true", help="run the small CPU-only synthetic check")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--regression", action="store_true", help="include KernelSHAPIQ regression baseline")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.smoke_test:
        if args.pretrained:
            parser.error("--smoke-test and --pretrained are mutually exclusive")
        run_smoke_test()
        return
    if not args.pretrained:
        parser.error("Pass --pretrained to run the real-model benchmark.")
    device = resolve_device(args.device)
    from Tom.run_demo import load_images as load_preprocessed_images
    images = load_preprocessed_images(args.images)
    backbone = ViTShapleyBackbone(model_name="vit_small_patch16_224", pretrained=True, device=device)
    model = ProblyModelWrapper(BenchmarkViTPredictor(backbone))
    methods = ("svarm", "regression") if args.regression else ("svarm",)
    records = []
    for name, image in images:
        records.extend(benchmark_image(name, image, model, backbone, args.budgets, args.seed, methods))
    outdir = Path(__file__).resolve().parent
    save_outputs(records, outdir)
    print(f"Saved {outdir / 'svarm_vs_groundtruth.png'} and {outdir / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
