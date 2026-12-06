"""Normalize user-provided probabilistic predictors to (N, M, C) samples."""
from __future__ import annotations

import hashlib
import numpy as np
from .models import ModelAdapter


class ProblyModelWrapper:
    """Adapt a ready-to-use probabilistic model, representer, or callable.

    The supplied predictor owns all probly transformations. It may return class
    scores with shape ``(N, C)`` or predictive samples with shape ``(N, M, C)``.
    """

    def __init__(self, model, *, predict_fn=None, num_samples=16, mc_chunk_size=4):
        if model is None and predict_fn is None:
            raise ValueError("Provide a ready-to-use probabilistic model or predict_fn.")
        self.model = model
        self.predict_fn = predict_fn
        self.num_samples = int(num_samples)
        self.mc_chunk_size = max(1, int(mc_chunk_size))
        self._sample_cache = {}
        self.adapter = ModelAdapter(model, predict_fn=predict_fn)

    def predict_samples(self, x):
        array = np.asarray(x)
        keys = [hashlib.blake2b(np.ascontiguousarray(row).view(np.uint8), digest_size=16).digest()
                for row in array]
        missing, missing_idx = [], []
        for i, key in enumerate(keys):
            if key not in self._sample_cache and key not in missing:
                missing.append(key)
                missing_idx.append(i)
        if missing:
            out = np.asarray(self.adapter.predict(array[missing_idx]))
            if out.ndim == 1:
                out = out[:, None]
            if out.ndim == 2:
                out = out[:, None, :]
            if out.ndim != 3:
                raise ValueError("Predictor must return (N, C) or sampled predictions (N, M, C).")
            out = self._to_probabilities(out)
            for key, row in zip(missing, out):
                self._sample_cache[key] = row
        return np.stack([self._sample_cache[key] for key in keys], axis=0)

    @staticmethod
    def _to_probabilities(out):
        out = np.asarray(out)
        if np.any(out < 0) or not np.allclose(out.sum(axis=-1), 1, atol=1e-4):
            z = out - out.max(axis=-1, keepdims=True)
            e = np.exp(z)
            out = e / e.sum(axis=-1, keepdims=True)
        return out

    def predict(self, x, notion="total", target_class=0):
        return self.predict_from_samples(self.predict_samples(x), notion, target_class)

    @staticmethod
    def predict_from_samples(a, notion="total", target_class=0):
        a = np.asarray(a)
        eps = 1e-12
        mean = a.mean(axis=1)
        ent = lambda p: -(p * np.log(np.clip(p, eps, 1))).sum(-1)
        if notion == "target_probability": return mean[:, target_class]
        if notion == "total": return ent(mean)
        if notion == "aleatoric": return ent(a).mean(axis=1)
        if notion == "epistemic": return ent(mean) - ent(a).mean(axis=1)
        if notion == "credal_width": return a[:, :, target_class].max(axis=1) - a[:, :, target_class].min(axis=1)
        if notion == "credal_area":
            from scipy.spatial import ConvexHull
            result = []
            for row in a:
                top = np.argsort(row.mean(axis=0))[-3:]
                try: result.append(float(ConvexHull(row[:, top[:2]]).volume))
                except Exception: result.append(0.)
            return np.asarray(result)
        raise ValueError(f"Unknown notion: {notion}")
