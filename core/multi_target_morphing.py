"""Fuse predictions from multiple anchors at each sampling step, then decode the shared sparse structure and latent features."""

from __future__ import annotations

from typing import Any

from . import _env  # noqa: F401
from .k_cond_sampler import inject_sampler_k_target, stack_conds


def run_k_target_morphing(
    pipeline: Any,
    anchor_caches: dict,
    anchor_ids: list[str],
    weights: list[float],
    morphing_params: dict,
    seed: int,
    save_path: str,
    name: str,
    formats: tuple = ("gaussian",),
    bg_color: tuple = (1.0, 1.0, 1.0),
) -> dict:
    """Run K-target morphing at one tile position and produce a 3D Gaussian.

    Args:
        pipeline: MorphAny3D pipeline (cuda)
        anchor_caches: from `anchor_encoder.encode_anchors_to_cache`
        anchor_ids: participating anchor id list (K of them)
        weights: one-to-one with anchor_ids, sum=1
        morphing_params: {
            "sparse_structure_steps": int, "slat_steps": int,
            "cfg_strength": float, "flags": {"oc_flag":..., ...},
        }
        seed: sampling seed
        save_path: output directory (writes mesh.ply)
        name: this tile's identifier (used in logs)
        formats: Use ("gaussian",)
        bg_color: background color (used at decode)

    Returns:
        {"gaussian": Gaussian, "slat": SparseTensor, "save_path": save_path,
         "coords": Tensor}
    """
    import os

    import torch

    os.makedirs(save_path, exist_ok=True)
    assert len(anchor_ids) == len(weights) and len(anchor_ids) > 0

    # Move each anchor's cond onto pipeline.device and stack them
    device = pipeline.device
    cond_dicts = []
    for aid in anchor_ids:
        c = anchor_caches[aid]["cond"]
        cond_dicts.append({"cond": c["cond"].to(device), "neg_cond": c["neg_cond"].to(device)})
    merged_cond = stack_conds(cond_dicts)

    ss_steps = int(morphing_params.get("sparse_structure_steps", 25))
    slat_steps = int(morphing_params.get("slat_steps", 25))
    cfg_strength = float(morphing_params.get("cfg_strength", 3.5))

    ss_params = {"steps": ss_steps, "cfg_strength": cfg_strength}
    slat_params = {"steps": slat_steps, "cfg_strength": cfg_strength}

    torch.manual_seed(seed)

    # Stage 1: sparse structure — weighted K forwards
    with inject_sampler_k_target(pipeline, "sparse_structure_sampler", weights, apply_cfg=True):
        coords = pipeline.sample_sparse_structure(merged_cond, num_samples=1, sampler_params=ss_params)

    # Stage 2: SLAT — coords are fixed; weighted K forwards denoise feats
    with inject_sampler_k_target(pipeline, "slat_sampler", weights, apply_cfg=True):
        slat = pipeline.sample_slat(merged_cond, coords, slat_params)

    outputs = pipeline.decode_slat(slat, list(formats))

    # Write to disk
    if "gaussian" in outputs:
        g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
        g.save_ply(os.path.join(save_path, "mesh.ply"))

    return {
        "gaussian": outputs.get("gaussian"),
        "slat": slat,
        "coords": coords,
        "save_path": save_path,
        "name": name,
    }
