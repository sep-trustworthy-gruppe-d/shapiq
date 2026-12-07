"""Benchmark pixel masking vs ViT token dropping and SVARM-IQ vs exact SLIC k-SII.

Run from this repository with ``python experiments/group-d_experiments/Tom/benchmark_svarm_and_vit.py --pretrained``.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
import tempfile
from types import ModuleType, SimpleNamespace
from pathlib import Path

try:
    import shapiq.tree.conversion.cext  # noqa: F401
except ImportError:
    _cext_stub = ModuleType("shapiq.tree.conversion.cext")
    _cext_stub.create_edge_tree_arrays = None  # type: ignore[attr-defined]
    sys.modules["shapiq.tree.conversion.cext"] = _cext_stub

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
IMAGE_NAMES = ("GoldenRetriever.jpeg", "DogCat.jpeg", "blurryFrog.jpeg", "GuitarDog.jpeg")
BUDGETS = (150, 300, 500, 750)
PROBLY_TOM_DIR = Path(__file__).resolve().parents[4] / "probly" / "experiments" / "group-d_experiments" / "Tom"
SURROGATE_CHECKPOINT = PROBLY_TOM_DIR / "checkpoints" / "vit_surrogate.pt"
SURROGATE_TRAIN_DATA = PROBLY_TOM_DIR.parents[2] / "data" / "imagenette_train_subset_80"
MC_SAMPLES = 10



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


class CachedProblyViT:
    """Keep bridge token samples fixed across target-probability and entropy games."""
    def __init__(self, bridge):
        self.bridge = bridge
        self.model = bridge.model
        self.num_samples = bridge.num_samples
        self._token_samples = {}

    def __call__(self, images):
        return self.predict(images)

    def predict(self, images, **kwargs):
        return self.bridge.predict(images, **kwargs)

    def predict_tokens(self, images, active_patches, **kwargs):
        return self.bridge.predict_tokens(images, active_patches, **kwargs)

    def clear_cache(self):
        self._token_samples.clear()

    def predict_token_samples(self, images, active_patches, num_samples=None, **kwargs):
        images = np.asarray(images)
        active_patches = np.asarray(active_patches, dtype=bool)
        count = self.num_samples if num_samples is None else int(num_samples)
        keys = [
            hashlib.blake2b(np.ascontiguousarray(image).view(np.uint8), digest_size=16).digest()
            + np.packbits(mask).tobytes() + count.to_bytes(4, "little")
            for image, mask in zip(images, active_patches)
        ]
        missing = list(dict.fromkeys(key for key in keys if key not in self._token_samples))
        if missing:
            key_to_index = {key: i for i, key in enumerate(keys)}
            indices = [key_to_index[key] for key in missing]
            samples = self.bridge.predict_token_samples(
                images[indices], active_patches[indices], num_samples=count, **kwargs
            )
            self._token_samples.update(zip(missing, samples))
        return np.stack([self._token_samples[key] for key in keys])

def load_images(folder):
    """Use exactly run_demo's resize, scaling, ImageNet normalization, and CHW layout."""
    from Tom.run_demo import load_images as load_demo_images
    return load_demo_images(folder)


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


def all_coalitions(n_players):
    masks = np.arange(1 << n_players, dtype=np.uint64)
    return ((masks[:, None] >> np.arange(n_players, dtype=np.uint64)) & 1).astype(bool)


def exact_shapley_from_values(values, n_players):
    """Compute exact first-order Shapley attributions from values indexed by bitmask."""
    result = np.zeros(n_players, dtype=float)
    denominator = math.factorial(n_players)
    for player in range(n_players):
        bit = 1 << player
        for mask in range(1 << n_players):
            if mask & bit:
                continue
            size = int(mask.bit_count())
            weight = math.factorial(size) * math.factorial(n_players - size - 1) / denominator
            result[player] += weight * (values[mask | bit] - values[mask])
    return result


def collect_surrogate_comparison(images, predictors, target_classes):
    """Collect coalition curves, exact Shapley values, and singleton coalition values."""
    results = {}
    for image_name, image in images:
        for model_name, predictor in predictors.items():
            wrapper = ProblyModelWrapper(predictor, num_samples=MC_SAMPLES)
            for notion in ("target_probability", "epistemic"):
                game = ProblyImageGame(
                    image, wrapper, notion=notion, target_class=target_classes[image_name],
                    segmentation="patches", grid=(3, 3), batch_size=64,
                )
                coalitions = all_coalitions(game.n_players)
                raw_values = game.value_function(coalitions)
                shapley = exact_shapley_from_values(raw_values, game.n_players)
                order = np.argsort(-np.abs(shapley))
                mask = (1 << game.n_players) - 1
                deletion = [float(raw_values[mask])]
                for player in order:
                    mask &= ~(1 << int(player))
                    deletion.append(float(raw_values[mask]))
                singleton_values = [float(raw_values[1 << i]) for i in range(game.n_players)]
                results[(image_name, model_name, notion)] = {
                    "shapley": shapley.tolist(), "deletion": deletion,
                    "singletons": singleton_values,
                    "target_class": int(target_classes[image_name]),
                }
    return results


def make_bridge_predictors(device):
    """Load standard and Stage-2-surrogate models through the probly bridge."""
    sys.path.insert(0, str(PROBLY_TOM_DIR))
    from vit_probly_bridge import build_probly_vit, finetune_vit_surrogate, load_vit_surrogate
    import timm

    if not SURROGATE_CHECKPOINT.is_file():
        if not SURROGATE_TRAIN_DATA.is_dir():
            raise FileNotFoundError(f"External Stage-2 training subset is missing: {SURROGATE_TRAIN_DATA}")
        print("No Stage-2 checkpoint found; fine-tuning for 3 CUDA epochs on the external Imagenette subset.")
        train_model = timm.create_model("vit_small_patch16_224", pretrained=True)
        finetune_vit_surrogate(
            train_model, data_dir=SURROGATE_TRAIN_DATA, download=False,
            epochs=3, batch_size=4, image_size=224, super_grid=(4, 4),
            learning_rate=1e-5, device=device, checkpoint_path=SURROGATE_CHECKPOINT,
        )
        print(f"Saved Stage-2 checkpoint: {SURROGATE_CHECKPOINT}")

    standard_model = timm.create_model(
        "vit_small_patch16_224", pretrained=True, drop_rate=0.3, pos_drop_rate=0.3,
    )
    surrogate_model = timm.create_model(
        "vit_small_patch16_224", pretrained=True, drop_rate=0.3, pos_drop_rate=0.3,
    )
    load_vit_surrogate(surrogate_model, SURROGATE_CHECKPOINT)
    standard = CachedProblyViT(build_probly_vit(
        standard_model, num_samples=MC_SAMPLES, dropout_p=0.0, device=device,
        mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0),
    ))
    surrogate = CachedProblyViT(build_probly_vit(
        surrogate_model, num_samples=MC_SAMPLES, dropout_p=0.0, device=device,
        mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0),
    ))
    return {"Standard ViT": standard, "Stage-2 Surrogate ViT": surrogate}


def benchmark_image(name, image, model, backbone, budgets, random_state, approximators, n_segments=10):
    # Pixel-space masking and native token dropping use the same 3x3 super-patch grid.
    patch_grid = (3, 3)
    rows = []
    for method, segmentation in (("Pixel nulling", "grid"), ("Token dropping", "patches")):
        game = ProblyImageGame(image, model, notion="epistemic", segmentation=segmentation,
                               grid=patch_grid, batch_size=8)
        started = time.perf_counter()
        # Time the complete 3x3 coalition lattice so native bucket batching is exercised.
        game.value_function(all_coalitions(game.n_players))
        elapsed = time.perf_counter() - started
        values = game.value_function(np.eye(game.n_players, dtype=bool))
        # Deletion curve: remove players in descending contribution order.
        order = np.argsort(-values)
        deletion = []
        coalition = np.ones(game.n_players, dtype=bool)
        for player in order:
            coalition[player] = False
            deletion.append(float(game(coalition[None, :])[0]))
        rows.append({"image": name, "method": method, "seconds": elapsed,
                     "timed_coalitions": 1 << game.n_players,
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


def save_outputs(rows, outdir, surrogate_results=None, training_note=None, classification_summary=None):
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
             "Exact reference: SLIC with 10 players, epistemic score, k-SII through order 2.",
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
    report_path = outdir / "benchmark_results.md"
    if surrogate_results is not None:
        images = list(IMAGE_NAMES)
        model_names = ("Standard ViT", "Stage-2 Surrogate ViT")
        fig, axes = plt.subplots(5, 4, figsize=(24, 19), squeeze=False)
        for column, image_name in enumerate(images):
            runtime_rows = [r for r in masking if r["image"] == image_name]
            runtime_map = {r["method"]: r["seconds"] for r in runtime_rows}
            labels = ["Pixel nulling", "Bucketed\ntoken dropping"]
            values = [runtime_map.get("Pixel nulling", np.nan), runtime_map.get("Token dropping", np.nan)]
            axes[0, column].bar(labels, values, color=("#6b8eae", "#e17c55"))
            axes[0, column].set_title(f"{image_name}\n512 coalitions, runtime comparison")
            axes[0, column].set_ylabel("Runtime (s)")
            if all(np.isfinite(values)) and values[1] > 0:
                axes[0, column].text(0.5, 0.96, f"speedup {values[0] / values[1]:.2f}×",
                                     ha="center", va="top", transform=axes[0, column].transAxes)

            for row, notion, ylabel in (
                (1, "target_probability", "Target probability f(x_S)"),
                (2, "epistemic", "Coalition entropy H_epi(x_S)"),
            ):
                for model_name in model_names:
                    result = surrogate_results[(image_name, model_name, notion)]
                    axes[row, column].plot(
                        range(len(result["deletion"])), result["deletion"], marker="o",
                        label=model_name,
                    )
                axes[row, column].set_xlabel("Players removed in descending |φ_i| order")
                axes[row, column].set_ylabel(ylabel)
                axes[row, column].legend(fontsize="small")
                axes[row, column].set_title(f"{image_name}: {notion.replace('_', ' ')} deletion")

            x = np.arange(9)
            width = 0.38
            for offset, model_name in enumerate(model_names):
                target = surrogate_results[(image_name, model_name, "target_probability")]
                axes[3, column].bar(x + (offset - 0.5) * width, target["shapley"], width,
                                    label=model_name)
                entropy = surrogate_results[(image_name, model_name, "epistemic")]
                axes[4, column].plot(x, entropy["singletons"], marker="o", label=model_name)
            axes[3, column].set_title(f"{image_name}: target-probability Shapley attribution")
            axes[3, column].set_xlabel("Player i")
            axes[3, column].set_ylabel("Shapley attribution φ_i")
            axes[3, column].set_xticks(x)
            axes[3, column].legend(fontsize="small")
            axes[4, column].set_title(f"{image_name}: one-player coalition uncertainty")
            axes[4, column].set_xlabel("Player i")
            axes[4, column].set_ylabel("Coalition entropy H_epi(x_{i})")
            axes[4, column].set_xticks(x)
            axes[4, column].legend(fontsize="small")
        fig.suptitle("Bucket batching and Stage-2 ViT surrogate comparison", fontsize=16)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(outdir / "surrogate_and_batching_comparison.png", dpi=160)
        plt.close(fig)

        lines += ["", "## Part C: 512-coalition runtime comparison (Standard ViT)", "",
                  "| Image | Pixel nulling (s) | Bucketed token dropping (s) | Speedup (pixel/token) |",
                  "|---|---:|---:|---:|"]
        for image_name in images:
            timing = {r["method"]: r["seconds"] for r in masking if r["image"] == image_name}
            pixel, token = timing["Pixel nulling"], timing["Token dropping"]
            lines.append(f"| {image_name} | {pixel:.3f} | {token:.3f} | {pixel / token:.2f}× |")
        if classification_summary is not None:
            lines += ["", "## Input preprocessing and Standard ViT top-1", "",
                      "Images use the exact `run_demo.py` resize, `/255.0`, ImageNet mean/std normalization, and CHW layout.",
                      "| Image | Top-1 | ImageNet index | Mean confidence |", "|---|---|---:|---:|"]
            for image_name in images:
                result = classification_summary[image_name]
                lines.append(f"| {image_name} | {result['label']} | {result['index']} | {result['confidence']:.4f} |")
        lines += ["", "## Part D: Standard ViT vs Stage-2 Surrogate ViT", "",
                  f"Stage-2 setup: {training_note or 'existing checkpoint'}.",
                  "Target class is the Standard ViT full-image top prediction for each image.",
                  "φ_i is an exact Shapley attribution; H_epi(x_S) is the epistemic entropy of coalition S.",
                  "Singleton H_epi values are coalition values H_epi(x_{i}), not Shapley attributions.", "",
                  "| Image | Model | Notion | Target class | Shapley φ_i (player order) | Deletion values f(x_S) (start full image) | Singleton coalition values |",
                  "|---|---|---|---:|---|---|---|"]
        for image_name in images:
            for model_name in model_names:
                for notion in ("target_probability", "epistemic"):
                    result = surrogate_results[(image_name, model_name, notion)]
                    lines.append(
                        f"| {image_name} | {model_name} | {notion} | {result['target_class']} | "
                        f"`{np.round(result['shapley'], 5).tolist()}` | "
                        f"`{np.round(result['deletion'], 5).tolist()}` | "
                        f"`{np.round(result['singletons'], 5).tolist()}` |"
                    )
        lines += ["", "New overview figure: `surrogate_and_batching_comparison.png`."]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")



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
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    if device != "cuda" or not torch.cuda.is_available():
        parser.error("This comparison requires a CUDA-enabled NVIDIA GPU.")
    print(f"Using {torch.cuda.get_device_name(0)} via {torch.__version__}")
    images = load_images(args.images)
    predictors = make_bridge_predictors(device)
    standard_model = ProblyModelWrapper(predictors["Standard ViT"], num_samples=MC_SAMPLES)
    target_classes = {}
    classification_summary = {}
    from torchvision.models import VGG16_Weights
    categories = VGG16_Weights.DEFAULT.meta["categories"]
    for name, image in images:
        torch.manual_seed(args.seed)
        samples = predictors["Standard ViT"].predict(image[None, ...], num_samples=MC_SAMPLES)
        probabilities = samples.mean(axis=1)[0]
        target_classes[name] = int(probabilities.argmax())
        classification_summary[name] = {
            "index": target_classes[name], "label": categories[target_classes[name]],
            "confidence": float(probabilities[target_classes[name]]),
        }
    methods = ("svarm", "regression") if args.regression else ("svarm",)
    records = []
    for name, image in images:
        records.extend(benchmark_image(name, image, standard_model, None, args.budgets, args.seed, methods))
    comparison = collect_surrogate_comparison(images, predictors, target_classes)
    outdir = Path(__file__).resolve().parent
    save_outputs(
        records, outdir, surrogate_results=comparison,
        classification_summary=classification_summary,
        training_note=("Imagenette2-160 external training subset: 80 images (8 per class, 10 classes); "
                       "3 CUDA epochs, batch 4, RandomResizedCrop + horizontal flip, 4x4 coalition grid, "
                       "AdamW lr=1e-5; all four benchmark images excluded"),
    )
    print(f"Saved {outdir / 'surrogate_and_batching_comparison.png'} and {outdir / 'benchmark_results.md'}")


if __name__ == "__main__":
    main()
