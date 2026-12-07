"""Image coalitional game backed by a ProblyModelWrapper."""
from __future__ import annotations
import numpy as np
from shapiq import Game
from .probly_adapter import ProblyModelWrapper

def _segments(shape, segmentation="grid", grid=(4,4), labels=None, n_segments=16):
    h,w=shape
    if segmentation=="custom":
        if labels is None: raise ValueError("custom segmentation requires labels")
        lab=np.asarray(labels)
        if lab.ndim==3: return lab.astype(bool)
        ids=np.unique(lab); return np.stack([lab==i for i in ids])
    if segmentation in ("patches","grid"):
        gh,gw=grid; yy,xx=np.indices((h,w)); return np.stack([(yy*gh//h==i)&(xx*gw//w==j) for i in range(gh) for j in range(gw)])
    if segmentation=="slic":
        from skimage.segmentation import slic
        lab=slic(np.zeros((h,w,3),dtype=float),n_segments=n_segments,channel_axis=-1,start_label=0)
        return np.stack([lab==i for i in np.unique(lab)])
    raise ValueError(f"Unknown segmentation: {segmentation}")

def _spatial_shape(image):
    """Return image height and width for HWC and CHW input arrays."""
    if image.ndim == 3 and image.shape[0] in (1, 3, 4):
        return image.shape[1], image.shape[2]
    return image.shape[0], image.shape[1]

def _apply_mask(image, mask):
    """Zero pixels outside a spatial mask while preserving HWC or CHW layout."""
    if image.ndim == 3 and image.shape[0] in (1, 3, 4):
        return image * mask[None, :, :]
    return image * mask[:, :, None]

class ProblyImageGame(Game):
    def __init__(self, image, model, *, notion="target_probability", target_class=0, segmentation="grid", grid=(4,4), labels=None, n_segments=16, baseline=None, batch_size=32, **kwargs):
        self.image=np.asarray(image); self.wrapper=model if isinstance(model,ProblyModelWrapper) else ProblyModelWrapper(model)
        self.notion,self.target_class,self.batch_size=notion,target_class,batch_size
        self.segmentation=segmentation
        self.masks=_segments(_spatial_shape(self.image),segmentation,grid,labels,n_segments)
        self._cache={}
        empty=self._evaluate(np.zeros(self.masks.shape[0],bool)) if baseline is None else float(baseline)
        super().__init__(self.masks.shape[0],normalization_value=empty,**kwargs)
    def _evaluate(self, coalition):
        key=tuple(np.asarray(coalition,dtype=bool));
        if key not in self._cache:
            native = (self.segmentation == "patches"
                      and callable(getattr(self.wrapper.model, "predict_tokens", None)))
            if native:
                return self._evaluate_token_coalitions([key])[0]
            mask=np.any(self.masks[np.asarray(key)],axis=0) if np.any(key) else np.zeros(_spatial_shape(self.image),bool)
            x=_apply_mask(self.image, mask)
            self._cache[key]=float(np.asarray(self.wrapper.predict(x[None,...],self.notion,self.target_class)).reshape(-1)[0])
        return self._cache[key]
    def _active_vit_patches(self, coalition):
        """Map each ViT patch center to its coalition's grid/SLIC player."""
        model = self.wrapper.model
        if hasattr(model, "backbone"):
            model = model.backbone
        if hasattr(model, "model"):
            model = model.model
        patch_embed = getattr(model, "patch_embed", None)
        patch_size = getattr(patch_embed, "patch_size", None)
        if patch_size is None:
            raise ValueError("Native patch masking requires a model exposing patch_embed.patch_size")
        if isinstance(patch_size, int): patch_size = (patch_size, patch_size)
        height, width = _spatial_shape(self.image)
        ph, pw = patch_size
        gh, gw = height // ph, width // pw
        # Assign patch centers using the same spatial player masks used by the game.
        centers_y = np.minimum((np.arange(gh) + 0.5) * height / gh, height - 1).astype(int)
        centers_x = np.minimum((np.arange(gw) + 0.5) * width / gw, width - 1).astype(int)
        players = np.argmax(self.masks[:, centers_y[:, None], centers_x[None, :]], axis=0)
        return coalition[players].reshape(-1)

    def value_function(self, coalitions):
        coalitions=np.asarray(coalitions,dtype=bool)
        if (self.segmentation == "patches"
                and callable(getattr(self.wrapper.model, "predict_tokens", None))):
            return self._evaluate_token_coalitions(coalitions)
        missing=[]
        for coalition in coalitions:
            key=tuple(coalition)
            if key not in self._cache and key not in missing: missing.append(key)
        for start in range(0,len(missing),max(1,self.batch_size)):
            keys=missing[start:start+max(1,self.batch_size)]
            images=[]
            for key in keys:
                mask=np.any(self.masks[np.asarray(key)],axis=0) if any(key) else np.zeros(_spatial_shape(self.image),bool)
                images.append(_apply_mask(self.image, mask))
            values=np.asarray(self.wrapper.predict(np.stack(images),self.notion,self.target_class)).reshape(-1)
            self._cache.update(zip(keys,values.tolist()))
        return np.asarray([self._cache[tuple(c)] for c in coalitions],dtype=float)

    def _evaluate_token_coalitions(self, coalitions):
        """Evaluate every uncached token coalition in one bucket-batched predictor call."""
        keys = [tuple(np.asarray(coalition, dtype=bool)) for coalition in coalitions]
        missing = list(dict.fromkeys(key for key in keys if key not in self._cache))
        if missing:
            active = np.stack([
                self._active_vit_patches(np.asarray(key, dtype=bool)) for key in missing
            ])
            images = np.repeat(self.image[None, ...], len(missing), axis=0)
            predictor = self.wrapper.model
            if callable(getattr(predictor, "predict_token_samples", None)):
                logits = np.asarray(predictor.predict_token_samples(
                    images, active, num_samples=self.wrapper.num_samples
                ))
            else:
                logits = np.asarray(predictor.predict_tokens(images, active))[:, None, :]
            logits = logits - logits.max(axis=-1, keepdims=True)
            probabilities = np.exp(logits)
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            values = np.asarray(self.wrapper.predict_from_samples(
                probabilities, self.notion, self.target_class
            )).reshape(-1)
            self._cache.update(zip(missing, values.tolist()))
        return np.asarray([self._cache[key] for key in keys], dtype=float)
