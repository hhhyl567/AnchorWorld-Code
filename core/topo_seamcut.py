"""seam_cut: binary graph-cut compose of per-column ownership across the band shoulder (direction A, a voxel-column version of Kwatra graph-cut).

Current problem: the shoulder's ``(1−w)`` tapered cut is **content-agnostic fixed geometry** — the cut line
``cut − surf = (1−w)(top−g)`` exposes 10+ voxels of "never-a-surface" crust on tall columns (trees/buildings).
The decoder emits those voxels weakly (small and transparent, rendered as background white) — the root cause of
white rings / stumps. bank_h/slope_cut are both hand patches on that fixed curve.

This module writes "which columns are handled as concept (cut to the concept surface + place) and which stay environment"
as a **submodular binary energy**, and max-flow finds the globally optimal labeling:

- Data terms (voxel units):
  - ``D(1) = ε + max(0, bed − g) + max(0, env_surf − surf)``: intrinsic cost of concept handling
    = floating depth of the water column + **height of deleted environment content** (replacing 1 voxel of
    loose soil is cheap, deleting a 15-voxel canopy is expensive — the shoreline therefore skirts tall columns,
    and the tree stands intact on the waterline instead of being chopped into a stump of exposed crust).
  - ``D(0) = κ·w + max(0, surf − g)``: cost of keeping the environment (the topology field says a
    concept belongs here; leaving it blank when the ground is below the concept surface would miss water).
- Smoothness term (seam visibility, voxel units): neighboring columns a, b labeled differently ⇒ the render shows
  a vertical step on the shared edge. The cost is the symmetric form
  ``V = ½·(|surf_a − top_b| + |top_a − surf_b|)``.

The seam automatically follows the contour where "environment ground ≈ concept surface" — the **natural shoreline**.
At tall columns (canopy) V is large and the seam skirts them (do not cut the tree ⇒ no exposed crust ⇒ no white ring).
This is a submodular binary energy, so graph-cut gives the **globally optimal** labeling (not greedy).

Hard constraints: the band core (w > core_thresh) is forced to L=1; the outer ring of the region
(w>w_eps dilated by margin columns) is forced to L=0. κ/ε/margin are pipeline constants, with no class semantics.

Depends on pymaxflow (Boykov–Kolmogorov). Column count is on the order of ~10⁴; the solve is milliseconds.
"""

from __future__ import annotations

import numpy as np

_EPS_COST = 0.5


def seam_cut_labels(
    w_map: np.ndarray,
    surf: np.ndarray,
    bed: np.ndarray,
    env_surf: np.ndarray,
    ground: np.ndarray,
    *,
    core_thresh: float = 0.5,
    w_eps: float = 0.02,
    margin: int = 2,
    kappa: float = 16.0,
    delete_w: float = 0.1,
    big: float = 1e6,
) -> tuple[np.ndarray, dict]:
    """Graph-cut labeling of per-column ownership across the shoulder.

    Args:
        w_map: topology-field weights [p0,p1].
        surf: concept-surface height (placement surface, e.g. S−wδ for a concave type).
        bed: concept-column bottom (lower end of the water column; used for the floating cost).
        env_surf: visible environment surface (column top; empty columns should already have been fallen back to the ground estimate by the caller).
        ground: environment ground estimate (NaNs should already be filled).
        core_thresh: band-core threshold (force L=1).
        w_eps: region threshold (w>w_eps dilated by margin columns is the solve domain).
        margin: columns the solve domain is expanded by (lets the shoreline step slightly outside the ink, a tolerance for natural terrain).
        kappa: topology-field weight coefficient of D(0) (pipeline constant, voxel units).
        delete_w: weight of the "delete environment content" term in D(1) (pipeline constant). 0 = ink is the instruction
            (all in-band environment content yields; the shoreline is decided only by floating / seam visibility); 1 = full
            charge (tall-column exemption comes first, but a built-up area squeezes the waterway down to the forced core —
            for example, when the inflow channel narrowed and was occluded by buildings).
    Returns:
        ``(L, info)``: L bool [p0,p1] (True = concept handling); info holds energy and statistics.
    """
    import maxflow
    from scipy.ndimage import binary_dilation, binary_erosion

    wm = np.asarray(w_map, dtype=np.float64)
    p0, p1 = wm.shape
    surf = np.asarray(surf, dtype=np.float64)
    bed = np.asarray(bed, dtype=np.float64)
    env = np.asarray(env_surf, dtype=np.float64)
    g = np.asarray(ground, dtype=np.float64)

    region = binary_dilation(wm > float(w_eps), iterations=int(margin))
    forced1 = wm > float(core_thresh)
    forced0 = region & ~binary_erosion(region) & ~forced1  # outer ring of the region (band core takes priority)

    pts = np.argwhere(region)
    if len(pts) == 0:
        return np.zeros((p0, p1), dtype=bool), {"energy": 0.0, "n_label1": 0}
    pid = -np.ones((p0, p1), dtype=np.int64)
    pid[region] = np.arange(len(pts))

    x, y = pts[:, 0], pts[:, 1]
    d1 = (_EPS_COST + np.maximum(0.0, bed[x, y] - g[x, y])
          + float(delete_w) * np.maximum(0.0, env[x, y] - surf[x, y]))  # floating + deleted environment content
    d0 = float(kappa) * wm[x, y] + np.maximum(0.0, surf[x, y] - g[x, y])
    f1 = forced1[x, y]
    f0 = forced0[x, y]
    d0 = np.where(f1, big, d0)
    d1 = np.where(f1, 0.0, d1)
    d1 = np.where(f0, big, d1)
    d0 = np.where(f0, 0.0, d0)

    gr = maxflow.GraphFloat(len(pts), 4 * len(pts))
    gr.add_nodes(len(pts))
    # tedge(cap_source, cap_sink): label 1 (source side) pays cap_sink, label 0 pays cap_source
    for k in range(len(pts)):
        gr.add_tedge(k, float(d0[k]), float(d1[k]))
    for k in range(len(pts)):
        for dx, dy in ((1, 0), (0, 1)):
            nx, ny = x[k] + dx, y[k] + dy
            if 0 <= nx < p0 and 0 <= ny < p1 and region[nx, ny]:
                j = pid[nx, ny]
                v = 0.5 * (abs(surf[x[k], y[k]] - env[nx, ny])
                           + abs(env[x[k], y[k]] - surf[nx, ny]))
                gr.add_edge(k, j, v, v)

    energy = float(gr.maxflow())
    L = np.zeros((p0, p1), dtype=bool)
    seg = np.fromiter((gr.get_segment(k) for k in range(len(pts))),
                      dtype=np.int8, count=len(pts))
    L[x, y] = seg == 0  # source side = concept handling
    info = {
        "energy": energy,
        "n_label1": int(L.sum()),
        "n_forced1": int(f1.sum()),
        "n_forced0": int(f0.sum()),
        "n_region": int(len(pts)),
    }
    return L, info
