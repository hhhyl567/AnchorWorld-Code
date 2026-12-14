"""
SLAT Utils — miscellaneous SLAT helpers: load/save anchor cache, .ply→.splat conversion, and so on.

Cache layout (MorphAny3D-compatible, plus fields we added):
    <cache_dir>/<anchor_id>/
        cond.pt         # {"cond": Tensor[1,T,C], "neg_cond": Tensor[1,T,C]}
        slat_init.pt    # Tensor[N, C_in]  — sparse noise feats (optional)
        coords.pt       # Tensor[N, 4]     — sparse coords (optional)
        meta.json       # {seed, label, position, image_path}
        preview.png     # preprocessed anchor image, for debug

Reuse points:
- Base_code/MorphAny3D/trellis/pipelines/trellis_image_to_3d.py L358 — official slat_init.pt / coords.pt format
- save_ply in Base_code/TRELLIS/trellis/representations/gaussian/gaussian_model.py
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any


def cache_dir_for(cache_root: str, anchor_id: str) -> str:
    d = os.path.join(cache_root, anchor_id)
    os.makedirs(d, exist_ok=True)
    return d


def save_anchor_cache(cache_dir: str, cond_dict: dict, slat_init=None, coords=None, meta: dict | None = None, preview=None) -> None:
    """Save every artifact of an anchor into cache_dir.

    Args:
        cache_dir: destination directory (mkdir -p)
        cond_dict: {"cond": Tensor, "neg_cond": Tensor}, saved after moving to CPU
        slat_init: Tensor or None
        coords: Tensor or None
        meta: metadata dict, written to meta.json
        preview: PIL.Image or None, saved as preview.png
    """
    import torch

    os.makedirs(cache_dir, exist_ok=True)
    cond_cpu = {k: (v.detach().cpu() if hasattr(v, "detach") else v) for k, v in cond_dict.items()}
    torch.save(cond_cpu, os.path.join(cache_dir, "cond.pt"))
    if slat_init is not None:
        torch.save(slat_init.detach().cpu(), os.path.join(cache_dir, "slat_init.pt"))
    if coords is not None:
        torch.save(coords.detach().cpu(), os.path.join(cache_dir, "coords.pt"))
    if meta is not None:
        with open(os.path.join(cache_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    if preview is not None:
        preview.save(os.path.join(cache_dir, "preview.png"))


def load_anchor_cache(cache_dir: str, device: str = "cuda") -> dict[str, Any]:
    """Load an anchor cache onto the given device.

    Returns:
        {"cond": {"cond":..,"neg_cond":..}, "slat_init":Tensor|None,
         "coords":Tensor|None, "meta":dict|None}
    """
    import torch

    p = Path(cache_dir)
    if not (p / "cond.pt").exists():
        raise FileNotFoundError(f"anchor cache is missing cond.pt: {cache_dir}")
    # weights_only=False: cond.pt is a dict[str, Tensor] we wrote ourselves, not an untrusted source.
    # Passing it explicitly silences the torch>=2.4 FutureWarning (the future default will flip to True).
    cond = torch.load(p / "cond.pt", map_location=device, weights_only=False)
    slat_init = torch.load(p / "slat_init.pt", map_location=device, weights_only=False) if (p / "slat_init.pt").exists() else None
    coords = torch.load(p / "coords.pt", map_location=device, weights_only=False) if (p / "coords.pt").exists() else None
    meta = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else None
    return {"cond": cond, "slat_init": slat_init, "coords": coords, "meta": meta}


def ply_to_splat(ply_path: str, splat_path: str) -> None:
    """Convert a 3DGS .ply to the antimatter15/splat .splat format (32 bytes/point).

    Layout: xyz(3×f32=12B) + scale(3×f32=12B) + rgba(4×u8=4B) + rot(4×u8=4B).
    - color = SH0 * SH_C0 + 0.5, clamped to [0,1]
    - alpha = sigmoid(opacity)
    - scale = exp(log_scale)
    - rot = normalize(quat), then quantize (q*128+128) to u8
    """
    import numpy as np
    from plyfile import PlyData

    SH_C0 = 0.28209479177387814
    ply = PlyData.read(ply_path)
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    scale = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
    scale = np.exp(scale)
    opacity = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float32)))
    rgb = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32) * SH_C0 + 0.5
    rgb = np.clip(rgb, 0.0, 1.0)
    rgba = np.concatenate([rgb, opacity[:, None]], axis=1)
    rgba_u8 = np.clip(rgba * 255, 0, 255).astype(np.uint8)

    rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    rot_norm = rot / (np.linalg.norm(rot, axis=1, keepdims=True) + 1e-9)
    rot_u8 = np.clip(rot_norm * 128 + 128, 0, 255).astype(np.uint8)

    # Sort by opacity * scale volume — antimatter15/splat uses this as display order
    importance = opacity * np.prod(scale, axis=1)
    order = np.argsort(-importance)
    xyz, scale, rgba_u8, rot_u8 = xyz[order], scale[order], rgba_u8[order], rot_u8[order]

    with open(splat_path, "wb") as f:
        for i in range(xyz.shape[0]):
            f.write(struct.pack("3f", *xyz[i]))
            f.write(struct.pack("3f", *scale[i]))
            f.write(rgba_u8[i].tobytes())
            f.write(rot_u8[i].tobytes())
