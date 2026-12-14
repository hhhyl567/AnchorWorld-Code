"""
Tile Grid — per-tile weights on each anchor.

Role in the full pipeline:
    anchor_positions → tile_grid → per-tile [w_1, ..., w_K] → multi_target_morphing

Supported weight modes:
    - "barycentric" (default): 4-anchor rectangular bilinear; falls back to softmax_rbf when the anchor count != 4
    - "bilinear": alias of "barycentric"
    - "softmax_rbf": exp(-d^2/T) softmax, any anchor count

Example 3×3 four-corner barycentric result ([nw, ne, sw, se]):
    (0,0)=[1,0,0,0]      (1,0)=[.5,.5,0,0]    (2,0)=[0,1,0,0]
    (0,1)=[.5,0,.5,0]    (1,1)=[.25]*4        (2,1)=[0,.5,0,.5]
    (0,2)=[0,0,1,0]      (1,2)=[0,0,.5,.5]    (2,2)=[0,0,0,1]
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .weight_schedules import bilinear_4corners, softmax_rbf


def compute_tile_weights(
    grid_shape: tuple[int, int],
    anchor_positions: dict[str, tuple[int, int]],
    mode: str = "barycentric",
    temperature: float = 1.0,
) -> np.ndarray:
    """Args:
        grid_shape: (W, H) — matches config `grid: {w, h}`. x ∈ [0, W), y ∈ [0, H)
        anchor_positions: {anchor_id: (x, y)}; insertion order sets the last-axis index
        mode: "barycentric" | "bilinear" | "softmax_rbf"
        temperature: used by softmax_rbf

    Returns:
        np.ndarray shape [H, W, K], K = len(anchor_positions)
        Weights on each tile sum to 1; an anchor position is one-hot
    """
    W, H = grid_shape
    anchor_ids = list(anchor_positions.keys())
    anchor_xy = [anchor_positions[aid] for aid in anchor_ids]
    K = len(anchor_ids)
    weights = np.zeros((H, W, K), dtype=np.float32)

    use_bilinear = mode in ("barycentric", "bilinear") and K == 4
    if use_bilinear:
        # Check whether the 4 anchors sit on the rectangle corners — simple method: sort by (y, x)
        sorted_by_yx = sorted(range(4), key=lambda i: (anchor_xy[i][1], anchor_xy[i][0]))
        tl_i, tr_i = sorted_by_yx[0], sorted_by_yx[1]
        bl_i, br_i = sorted_by_yx[2], sorted_by_yx[3]
        # Ensure TL.x < TR.x and BL.x < BR.x
        if anchor_xy[tl_i][0] > anchor_xy[tr_i][0]:
            tl_i, tr_i = tr_i, tl_i
        if anchor_xy[bl_i][0] > anchor_xy[br_i][0]:
            bl_i, br_i = br_i, bl_i
        corners_ordered = [anchor_xy[tl_i], anchor_xy[tr_i], anchor_xy[bl_i], anchor_xy[br_i]]
        remap = [tl_i, tr_i, bl_i, br_i]  # local 4-weight order -> global K index
    for y in range(H):
        for x in range(W):
            # anchor position is one-hot
            hit = None
            for i, (ax, ay) in enumerate(anchor_xy):
                if ax == x and ay == y:
                    hit = i
                    break
            if hit is not None:
                weights[y, x, hit] = 1.0
                continue
            if use_bilinear:
                w4 = bilinear_4corners((x, y), corners_ordered)
                for local, glob in enumerate(remap):
                    weights[y, x, glob] = w4[local]
            else:
                ws = softmax_rbf((x, y), anchor_xy, temperature=temperature)
                weights[y, x, :] = ws
    return weights


def tile_layout(
    grid_shape: tuple[int, int],
    anchor_positions: dict[str, tuple[int, int]],
    weights: np.ndarray | None = None,
    mode: str = "barycentric",
) -> list[dict]:
    """Expand the grid to a list. Generation order: anchor -> edge-mid -> center.

    Each item:
        {"x": int, "y": int, "is_anchor": bool, "anchor_id": str|None,
         "weights": {anchor_id: float, ...}}
    """
    if weights is None:
        weights = compute_tile_weights(grid_shape, anchor_positions, mode=mode)
    W, H = grid_shape
    anchor_ids = list(anchor_positions.keys())

    tiles: list[dict] = []
    for y in range(H):
        for x in range(W):
            wvec = weights[y, x]
            wmap = {aid: float(wvec[i]) for i, aid in enumerate(anchor_ids)}
            hit = next((aid for aid, (ax, ay) in anchor_positions.items() if ax == x and ay == y), None)
            tiles.append(
                {"x": x, "y": y, "is_anchor": hit is not None, "anchor_id": hit, "weights": wmap}
            )

    def priority(t):
        if t["is_anchor"]:
            return (0, t["y"], t["x"])
        # edge-mid: number of nonzero anchors <= 2
        nonzero = sum(1 for w in t["weights"].values() if w > 1e-3)
        return (nonzero, t["y"], t["x"])

    tiles.sort(key=priority)
    return tiles
