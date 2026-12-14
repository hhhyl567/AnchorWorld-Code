"""
per_tile_morph —— Wrapper for one tile's morph call. build_world loops over it.

Behavior:
- decide whether the tile is an anchor (single cond) or a morph tile (K-cond)
- apply single_cond_threshold (if max(weights) > 0.85, fall back to a single cond)
- save SynCity-compatible tile_info.json and mesh.ply
"""

from __future__ import annotations

import json
import os
import shutil

from core import _env  # noqa: F401
from core.multi_target_morphing import run_k_target_morphing
from core.weight_schedules import normalize_and_prune


def _write_tile_info(tile_dir: str, x: int, y: int, weights_map: dict[str, float], anchor_id: str | None, label: str | None) -> None:
    """Write the tile_info.json that SynCity blend_gaussians expects.

    Schema stays minimal — our blend_wrapper fills the extra fields SynCity needs.
    """
    info = {
        "position": [x, y],
        "is_anchor": anchor_id is not None,
        "anchor_id": anchor_id,
        "label": label,
        "weights": weights_map,
    }
    with open(os.path.join(tile_dir, "tile_info.json"), "w") as f:
        json.dump(info, f, indent=2)


def morph_one_tile(
    pipeline,
    tile_info: dict,
    anchor_caches: dict,
    morphing_params: dict,
    out_dir: str,
    seed: int,
    single_cond_threshold: float = 0.85,
) -> dict:
    """Args:
        tile_info: from tile_grid.tile_layout (includes x, y, is_anchor, anchor_id, weights)
        anchor_caches: from anchor_encoder.encode_anchors_to_cache
        morphing_params: sampling params
        out_dir: written to <out_dir>/<x>,<y>/
        seed: global seed (each tile adds an offset: seed + x*100 + y)
        single_cond_threshold: threshold for falling back to a single cond

    Returns:
        {"path": "<out_dir>/<x>,<y>", "gaussian":..., "coords":..., "weights_active":...}
    """
    x, y = tile_info["x"], tile_info["y"]
    tile_dir = os.path.join(out_dir, f"{x},{y}")
    os.makedirs(tile_dir, exist_ok=True)

    weights_map: dict[str, float] = tile_info["weights"]
    anchor_ids_all = list(weights_map.keys())
    weights_all = [weights_map[a] for a in anchor_ids_all]

    # If this tile is an anchor and run_solo already ran, reuse its solo.ply
    if tile_info["is_anchor"]:
        aid = tile_info["anchor_id"]
        cache_dir = anchor_caches[aid]["cache_dir"]
        solo_ply = os.path.join(cache_dir, "solo.ply")
        if os.path.exists(solo_ply):
            shutil.copyfile(solo_ply, os.path.join(tile_dir, "mesh.ply"))
            _write_tile_info(tile_dir, x, y, weights_map, aid, anchor_caches[aid]["meta"].get("label"))
            return {"path": tile_dir, "gaussian": None, "coords": None,
                    "weights_active": {aid: 1.0}, "reused_solo": True}

    # single_cond fallback: if one anchor weight exceeds the threshold, use only that anchor
    w_max = max(weights_all)
    if w_max > single_cond_threshold:
        i_max = weights_all.index(w_max)
        active_ids = [anchor_ids_all[i_max]]
        active_w = [1.0]
    else:
        idx, wnorm = normalize_and_prune(weights_all, threshold=1e-3)
        active_ids = [anchor_ids_all[i] for i in idx]
        active_w = wnorm

    tile_seed = int(seed) + int(x) * 100 + int(y)
    result = run_k_target_morphing(
        pipeline=pipeline,
        anchor_caches=anchor_caches,
        anchor_ids=active_ids,
        weights=active_w,
        morphing_params=morphing_params,
        seed=tile_seed,
        save_path=tile_dir,
        name=f"tile_{x}_{y}",
        formats=("gaussian",),
    )
    _write_tile_info(
        tile_dir, x, y, weights_map,
        anchor_id=tile_info["anchor_id"],
        label=None,
    )
    return {
        "path": tile_dir,
        "gaussian": result["gaussian"],
        "coords": result["coords"],
        "weights_active": {aid: w for aid, w in zip(active_ids, active_w)},
        "reused_solo": False,
    }
