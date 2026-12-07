"""Model adapters for torch, sklearn and arbitrary prediction callables."""
from __future__ import annotations

from typing import Any, Callable
import numpy as np


class ModelAdapter:
    def __init__(self, model: Any, *, predict_fn: Callable | None = None, device: str | None = None):
        self.model, self.predict_fn, self.device = model, predict_fn, device

    def predict(self, x: Any) -> np.ndarray:
        if self.predict_fn is not None:
            return np.asarray(self.predict_fn(x))
        if callable(getattr(self.model, "predict_proba", None)):
            return np.asarray(self.model.predict_proba(np.asarray(x)))
        if callable(getattr(self.model, "predict", None)) and not hasattr(self.model, "parameters"):
            return np.asarray(self.model.predict(np.asarray(x)))
        try:
            import torch
            if isinstance(self.model, torch.nn.Module):
                dev = self.device or str(next(self.model.parameters(), torch.empty(0)).device)
                tensor = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
                with torch.no_grad(): out = self.model(tensor)
                if isinstance(out, (tuple, list)): out = out[0]
                return out.detach().cpu().numpy()
        except ImportError:
            pass
        return np.asarray(self.model(x))


class ViTShapleyBackbone(ModelAdapter):
    """Optional timm ViT with pixel masking and token/patch masking support."""
    def __init__(self, model=None, *, checkpoint_path=None, model_name="vit_small_patch16_224", device=None, pretrained=False, drop_rate=0.0, pos_drop_rate=None):
        import torch
        if model is None:
            import timm
            if pos_drop_rate is None:
                pos_drop_rate = drop_rate
            model = timm.create_model(model_name, pretrained=pretrained,
                                      drop_rate=drop_rate, pos_drop_rate=pos_drop_rate)
        if checkpoint_path:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model.load_state_dict(state.get("state_dict", state), strict=False)
        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        super().__init__(model, device=self.device)

    def predict_tokens(self, images, active_patches, *, batch_size=64):
        """Run a batch of token coalitions, bucketing rows with equal active-token counts."""
        import torch
        model = self.model
        x = torch.as_tensor(images, dtype=torch.float32, device=self.device)
        if not all(hasattr(model, name) for name in ("patch_embed", "pos_drop", "blocks", "norm")):
            return self.predict(images)
        with torch.no_grad():
            tokens = model.patch_embed(x)
            if tokens.ndim == 4:
                tokens = tokens.flatten(2).transpose(1, 2)
            tokens = tokens.to(device=x.device)
            batch, patch_count, _ = tokens.shape
            mask = torch.as_tensor(active_patches, dtype=torch.bool, device=tokens.device)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0)
            if mask.shape != (batch, patch_count):
                raise ValueError(f"active_patches must have shape {(batch, patch_count)}, got {tuple(mask.shape)}")
            prefix_count = 0
            for name in ("cls_token", "dist_token"):
                prefix = getattr(model, name, None)
                if prefix is not None:
                    tokens = torch.cat((prefix.to(tokens.device).expand(batch, -1, -1), tokens), dim=1)
                    prefix_count += prefix.shape[1]
            pos_embed = getattr(model, "pos_embed", None)
            if pos_embed is not None:
                if pos_embed.shape[1] != tokens.shape[1]:
                    raise ValueError("ViT positional embedding length does not match patch tokens")
                tokens = tokens + pos_embed.to(tokens.device)
            prefix_tokens = tokens[:, :prefix_count]
            patch_tokens = tokens[:, prefix_count:]
            buckets = {}
            for index, count in enumerate(mask.sum(dim=1).tolist()):
                buckets.setdefault(count, []).append(index)
            output_rows = [None] * batch
            for count, indices in buckets.items():
                for start in range(0, len(indices), max(1, batch_size)):
                    chunk = indices[start : start + max(1, batch_size)]
                    selected = torch.stack([patch_tokens[i, mask[i]] for i in chunk])
                    sequence = torch.cat((prefix_tokens[chunk], selected), dim=1)
                    sequence = model.pos_drop(sequence)
                    for block in model.blocks:
                        sequence = block(sequence)
                    sequence = model.norm(sequence)
                    if getattr(model, "fc_norm", None) is not None:
                        patches = sequence[:, prefix_count:]
                        pooled = patches.mean(dim=1) if count else torch.zeros_like(sequence[:, 0])
                        features = model.fc_norm(pooled)
                    elif prefix_count:
                        features = sequence[:, 0]
                    else:
                        features = sequence[:, prefix_count:].mean(dim=1)
                    head = getattr(model, "head", None)
                    predictions = head(features) if head is not None else features
                    for row, index in enumerate(chunk):
                        output_rows[index] = predictions[row]
            return torch.stack(output_rows).cpu().numpy()


    def predict_token_samples(self, images, active_patches, num_samples=16, *, batch_size=64):
        """Optionally sample token-masked predictions with the model's dropout layers."""
        import torch
        dropouts = [module for module in self.model.modules() if isinstance(module, torch.nn.Dropout)]
        states = [module.training for module in dropouts]
        for module in dropouts:
            module.train(True)
        try:
            return np.stack([
                self.predict_tokens(images, active_patches, batch_size=batch_size)
                for _ in range(num_samples)
            ], axis=1)
        finally:
            for module, training in zip(dropouts, states):
                module.train(training)



ViTAdapter = ViTShapleyBackbone
