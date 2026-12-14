"""
K-Cond Sampler Injection — fuse K anchor conds with weights during sampling.

Role in the full pipeline:
    per_tile_morph → this module's context manager → the sampler does K weighted forwards per step → SLAT

Core design: **pred-level weighted blending**
    At each denoising step, run one model forward per cond, get K
    noise predictions, then take the weighted sum:
        pred_final = sum(w_i * pred_i)
    CFG is applied once on the final pred (saves one uncond forward)

Why not weight the final SLAT:
    Different anchors have different SLAT active voxels,
    and blending feats directly breaks the later sparse conv. Pred-level blending keeps all K
    forwards on the same x_t.coords.

Reuse points:
- `inject_sampler_multi_image` in
  Code_base/MorphAny3D/trellis/pipelines/trellis_image_to_3d.py is the template (its multidiffusion
  branch takes a uniform mean; we changed that to a weighted sum)
- FlowEulerSampler._inference_model is the monkey-patch target
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from inspect import signature
from typing import Iterator, Sequence

import numpy as np

# core._env must inject sys.path first
from . import _env  # noqa: F401


@lru_cache(maxsize=4)
def _accepts_step_index(infer) -> bool:
    return "step_idx" in signature(infer).parameters


def predict_velocity(sampler, model, x_t, t, cond, step_idx, **kwargs):
    """Call the base sampler directly to avoid applying classifier-free guidance twice."""
    from trellis.pipelines.samplers import FlowEulerSampler

    infer = FlowEulerSampler._inference_model
    # Stock TRELLIS forwards all extra kwargs to the model, which has no
    # step_idx argument. MorphAny3D explicitly accepts the denoising index.
    if _accepts_step_index(infer):
        return infer(sampler, model, x_t, t, cond, step_idx, **kwargs)
    return infer(sampler, model, x_t, t, cond, **kwargs)


def _normalize_weights(weights: Sequence[float]) -> list[float]:
    """Normalize to sum=1; if all zeros, fall back to uniform."""
    w = np.asarray(weights, dtype=np.float64)
    s = w.sum()
    if s <= 1e-8:
        return [1.0 / len(w)] * len(w)
    return (w / s).tolist()


def stack_conds(cond_list: Sequence[dict]) -> dict:
    """Stack K pipeline.get_cond results along dim 0 into a K-cond input.

    Each get_cond returns {"cond": Tensor[1, T, C], "neg_cond": Tensor[1, T, C]}
    Returns:
        {"cond": Tensor[K, T, C], "neg_cond": Tensor[1, T, C]}  # keep a single neg
    """
    import torch

    conds = torch.cat([c["cond"] for c in cond_list], dim=0)
    neg = cond_list[0]["neg_cond"][:1]
    return {"cond": conds, "neg_cond": neg}


@contextmanager
def inject_sampler_k_target(
    pipeline,
    sampler_name: str,
    weights: Sequence[float],
    apply_cfg: bool = True,
) -> Iterator[None]:
    """Context manager: inside it, the named sampler's `_inference_model` is replaced by
    a weighted forward over K conds plus a single uncond CFG.

    The caller must stack the K conds along dim 0 (via :func:`stack_conds`), then pass
    that cond dict to ``pipeline.sample_sparse_structure`` / ``sample_slat`` as usual.

    Implementation notes
    --------------------
    We monkey-patch ``FlowEulerGuidanceIntervalSampler._inference_model``.
    MorphAny3D passes an extra positional step index::

        sampler._inference_model(model, x_t, t, cond, step_idx, **kwargs)

    ``kwargs`` at least contains ``neg_cond, cfg_strength, cfg_interval`` (pushed through
    by ``FlowEulerGuidanceIntervalSampler.sample``). So our
    replacement must **accept step_idx as a positional argument**.

    We call ``FlowEulerSampler._inference_model`` directly (skipping the CFG mixin) to get K
    conditional predictions, fuse them with weights, then apply CFG once under the
    guidance-interval semantics. CFG therefore costs **one uncond forward**, not K.

    Args:
        pipeline: MorphAny3D/TRELLIS pipeline instance
        sampler_name: "sparse_structure_sampler" | "slat_sampler"
        weights: length K; sum should be ≈ 1; this function renormalizes internally
        apply_cfg: whether to apply CFG (by default uses the cfg_strength passed into the sampler)

    Yields:
        None (on enter, replace ``_inference_model``; on exit, restore the original method)

    Example:
        >>> merged = stack_conds([cache_nw["cond_dict"], cache_ne["cond_dict"]])
        >>> with inject_sampler_k_target(pipeline, "slat_sampler", [0.5, 0.5]):
        ...     slat = pipeline.sample_slat(merged, coords, {})
    """
    sampler = getattr(pipeline, sampler_name)
    weights_norm = _normalize_weights(weights)
    K = len(weights_norm)

    # Back up the original method
    old_infer = sampler._inference_model

    def _new_inference_model(
        self,
        model,
        x_t,
        t,
        cond,
        step_idx=None,
        neg_cond=None,
        cfg_strength: float = 0.0,
        cfg_interval=(0.0, 1.0),
        **kwargs,
    ):
        """cond is ``[K, T, C]``; forward each slice, then weight."""
        assert cond.shape[0] == K, f"cond batch {cond.shape[0]} != K={K}"

        # 1) K conditional forwards + weighted fusion (bypass the CFG mixin)
        pred = None
        for i, w in enumerate(weights_norm):
            if w < 1e-6:
                continue
            pi = predict_velocity(
                self, model, x_t, t, cond[i:i + 1], step_idx, **kwargs
            )
            pred = pi * w if pred is None else pred + pi * w

        # 2) CFG (one uncond forward), following guidance-interval semantics
        if apply_cfg and neg_cond is not None and cfg_strength > 0:
            in_interval = cfg_interval[0] <= t <= cfg_interval[1]
            if in_interval:
                neg_pred = predict_velocity(
                    self, model, x_t, t, neg_cond, step_idx, **kwargs
                )
                pred = (1 + cfg_strength) * pred - cfg_strength * neg_pred

        return pred

    sampler._inference_model = _new_inference_model.__get__(sampler, type(sampler))
    try:
        yield
    finally:
        sampler._inference_model = old_infer
