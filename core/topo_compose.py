"""v9 geometric two-world compose (geo_compose): baseline alignment plus grow/replace by soft weight.

Appearance semantics live in SLAT; macroscopic solid shape lives in SS (see the handoff in dev/topo_explore.md). This module
composes the "environment SS world" and the "pure concept SS world" at the **voxel-coordinate layer**, so a concept (road/river/
wall …) grows its solid shape inside the band only according to the topology soft weight ``w ∈ [0,1]``:

1. Per-column ground ``ground(col)`` = the low percentile of occupied z in that column (default p15), then
   k×k mean smoothing on the planar grid; empty columns are filled with the global default (median of valid columns).
2. Baseline alignment: concept-voxel relative height ``h = z − g_con(col)``, placed at ``z' = g_env(col) + h``.
3. Soft-weight compose (per column, w = skeleton-distance weight):
   - Environment voxel ``e = z − g_env(col)``: ``e ≤ 0`` is always kept; ``e > 0`` is kept iff
     ``e ≤ (1−w)·e_max(col)`` — as w→1, everything above the environment surface yields step by step. If the concept
     **has no growth** on that column (empty column / w≈0) the environment does not yield, so yielding does not leave a hole.
   - Concept voxels: ``h ≥ 0`` is kept iff ``h ≤ w·h_max(col)`` (grow upward from the ground);
     ``h < 0`` (concave concepts) is kept iff ``h ≥ w·h_min(col)``.
   - If a grown concept column top > g_env, solid-fill [g_env, column top] (prevents floating / white holes);
     if the column top < g_env (ditch-like) do not fill.
4. Clamp z' to [z_lo, z_hi] and deduplicate on output.

The operator is **uniform** across concept classes: no per-class sign switch or special-case branch — the concept itself (via the
geometry of its SS world) decides whether it raises or concaves. The operator only aligns baselines and grows/replaces by w.
Entirely training-free (pure numpy coordinate ops; it does not enter the sampling loop).

coords convention: ``[N,4]`` int, column 0 = batch (always 0), columns 1,2 = planar, column 3 = vertical z.
"""

from __future__ import annotations

import numpy as np

# Weights ≤ this value count as "no concept contribution" (strictly unchanged outside the band).
W_EPS = 1e-6

# Global switch for the ground estimator: the pipeline sets it once from geo.ground_method before compose
# (one process, one generation, so ~20 internal call sites do not each grow a parameter). Default "pct" behavior is unchanged.
_GROUND_METHOD = "pct"


def set_ground_method(method: str) -> None:
    global _GROUND_METHOD
    if method not in ("pct", "pmf"):
        raise ValueError(f"unknown ground method {method!r} (expect pct|pmf)")
    _GROUND_METHOD = method


def _as_np4(coords) -> np.ndarray:
    import torch

    if torch.is_tensor(coords):
        coords = coords.detach().cpu().numpy()
    arr = np.asarray(coords)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"coords shape {arr.shape} expected [N,4]")
    return arr.astype(np.int64, copy=False)


def _check_w(w: np.ndarray, n: int, name: str) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    if w.shape[0] != n:
        raise ValueError(f"{name} length {w.shape[0]} != coords N={n}")
    return np.clip(w, 0.0, 1.0)


def estimate_ground_map(
    coords,
    grid_shape: tuple[int, int],
    *,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    default_ground: float | None = None,
    method: str | None = None,
) -> np.ndarray:
    """Per-column ground height map ``[P0, P1]`` (float, in voxel z units).

    ``ground(col)`` = the ``ground_pct`` low percentile ("lower" rank) of the
    column's occupied z values; empty columns take ``default_ground`` (default:
    median of valid columns); the map is then ``smooth_k``×``smooth_k`` mean
    smoothed (``smooth_k <= 1`` disables smoothing).

    When ``method="pmf"``, use progressive morphological filtering (``estimate_ground_map_pmf``,
    with ``ground_pct`` as its ``base_pct``); ``method=None`` follows the global setting from
    ``set_ground_method`` (default "pct").
    """
    method = method or _GROUND_METHOD
    if method == "pmf":
        return estimate_ground_map_pmf(
            coords, grid_shape, base_pct=ground_pct, smooth_k=smooth_k,
            default_ground=default_ground,
        )
    if method != "pct":
        raise ValueError(f"unknown ground method {method!r} (expect pct|pmf)")
    from scipy.ndimage import uniform_filter

    arr = _as_np4(coords)
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    if p0 < 1 or p1 < 1:
        raise ValueError(f"grid_shape {grid_shape} must be positive")
    if not (0.0 < ground_pct <= 100.0):
        raise ValueError("ground_pct must be in (0, 100]")

    g = np.full((p0, p1), np.nan, dtype=np.float64)
    if arr.shape[0] > 0:
        x = np.clip(arr[:, 1], 0, p0 - 1)
        y = np.clip(arr[:, 2], 0, p1 - 1)
        z = arr[:, 3].astype(np.float64)
        key = x * p1 + y
        order = np.lexsort((z, key))  # primary key column, secondary key z ascending (in-column percentile needs order)
        ks, zs = key[order], z[order]
        uniq, start = np.unique(ks, return_index=True)
        end = np.append(start[1:], len(ks))
        n = end - start
        rank = np.floor((ground_pct / 100.0) * (n - 1)).astype(np.int64)
        g[uniq // p1, uniq % p1] = zs[start + rank]

    valid = np.isfinite(g)
    if default_ground is None:
        default_ground = float(np.median(g[valid])) if bool(valid.any()) else 0.0
    g[~valid] = float(default_ground)
    if int(smooth_k) > 1:
        g = uniform_filter(g, size=int(smooth_k), mode="nearest")
    return g


def _open2d(f: np.ndarray, w: int) -> np.ndarray:
    """Morphological opening with a square flat structuring element (separable min/max filters along axes, exactly equivalent)."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d

    e = minimum_filter1d(minimum_filter1d(f, w, axis=0, mode="nearest"),
                         w, axis=1, mode="nearest")
    return maximum_filter1d(maximum_filter1d(e, w, axis=0, mode="nearest"),
                            w, axis=1, mode="nearest")


def estimate_ground_map_pmf(
    coords,
    grid_shape: tuple[int, int],
    *,
    base_pct: float = 15.0,
    smooth_k: int = 5,
    default_ground: float | None = None,
    windows: tuple[int, ...] = (3, 7, 15, 31),
    dh0: float = 1.0,
    dh_slope: float = 0.24,
    dh_max: float = 8.0,
) -> np.ndarray:
    """Progressive morphological filter (PMF, Zhang et al. 2003) ground estimate, replacing the per-column percentile.

    A per-column low percentile is robust only "inside the column": for floating geometry (island canopies, bridge decks, sparse fake columns)
    the column-bottom percentile is the floating object itself — the ground is overestimated, and then band surface B, the cut line, and the growth metric
    all rise with it. PMF discriminates progressively in the **spatial domain**: start from the percentile column bottom, run morphological
    opening with growing windows (opening removes bumps narrower than the window), and any column bottom that sits above the opened surface
    by more than threshold dh_k is labeled non-ground and pressed back to the opened value. The threshold widens with window size by slope
    ``dh_k = min(dh0 + dh_slope·(w_k − w_{k−1}), dh_max)`` — a real gentle terrain slope grows linearly in height difference under a
    large window and is kept; only a "sudden narrow tall block" (floating object / lone column) is shaved.

    Args:
        base_pct: in-column low percentile of the initial surface (same meaning as ground_pct, to reject in-column
            underground artifacts — PMF only handles the spatial domain; in-column robustness still comes from the percentile).
        windows: increasing window sequence (voxels); should cover the planar size of the largest "non-ground block".
        dh0 / dh_slope / dh_max: height-difference threshold base / slope coefficient / cap (voxels).
        Remaining parameters match ``estimate_ground_map``; empty columns are nearest-neighbor filled, then smoothed.
    """
    from scipy.ndimage import distance_transform_edt, uniform_filter

    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    raw = estimate_ground_map(coords, grid_shape, ground_pct=base_pct,
                              smooth_k=1, default_ground=np.nan, method="pct")
    trusted = np.isfinite(raw)
    if not trusted.any():
        return np.zeros((p0, p1), dtype=np.float64) + float(default_ground or 0.0)

    fill_idx = distance_transform_edt(~trusted, return_distances=False,
                                      return_indices=True)
    z = raw[fill_idx[0], fill_idx[1]]  # full-field initial surface (empty column = nearest trusted column)

    prev_w = 1
    for w_k in windows:
        w_k = int(w_k)
        if w_k <= 1:
            continue
        dh_k = min(dh0 + dh_slope * (w_k - prev_w), dh_max)
        opened = _open2d(z, w_k)
        flag = trusted & (z - opened > dh_k)
        z[flag] = opened[flag]
        prev_w = w_k

    # Empty columns follow the nearest trusted column after filtering (not the initial surface)
    z[~trusted] = z[fill_idx[0][~trusted], fill_idx[1][~trusted]]

    if default_ground is None:
        default_ground = float(np.median(z[trusted]))
    z[~np.isfinite(z)] = float(default_ground)
    if int(smooth_k) > 1:
        z = uniform_filter(z, size=int(smooth_k), mode="nearest")
    return z


def band_growth_coverage(
    coords,
    weights,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    band_thresh: float = 0.5,
    min_growth: float = 4.0,
) -> dict:
    """In-band column growth coverage: a generic (class-agnostic) concept-SS quality metric.

    For each occupied column take ``h_max(col) = max(z) − ground(col)``; coverage is the fraction of in-band columns
    (column-mean weight > ``band_thresh``) with ``h_max ≥ min_growth``.
    Depends only on the map soft weight and that concept's own SS output; no class special case.

    Returns:
        ``{"coverage", "n_band_cols", "n_grown", "h_max_median", "h_max_p90"}``.
    """
    arr = _as_np4(coords)
    w = _check_w(weights, arr.shape[0], "weights")
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    g = estimate_ground_map(
        arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
    )
    if arr.shape[0] == 0:
        return {
            "coverage": 0.0, "n_band_cols": 0, "n_grown": 0,
            "h_max_median": float("nan"), "h_max_p90": float("nan"),
        }
    x = np.clip(arr[:, 1], 0, p0 - 1)
    y = np.clip(arr[:, 2], 0, p1 - 1)
    h = arr[:, 3].astype(np.float64) - g[x, y]
    key = x * p1 + y
    h_max = np.full(p0 * p1, -np.inf, dtype=np.float64)
    w_sum = np.zeros(p0 * p1, dtype=np.float64)
    cnt = np.zeros(p0 * p1, dtype=np.float64)
    np.maximum.at(h_max, key, h)
    np.add.at(w_sum, key, w)
    np.add.at(cnt, key, 1.0)
    occ = cnt > 0
    band = occ & (w_sum / np.maximum(cnt, 1.0) > float(band_thresh))
    n_band = int(band.sum())
    if n_band == 0:
        return {
            "coverage": 0.0, "n_band_cols": 0, "n_grown": 0,
            "h_max_median": float("nan"), "h_max_p90": float("nan"),
        }
    hb = h_max[band]
    grown = hb >= float(min_growth)
    return {
        "coverage": float(grown.mean()),
        "n_band_cols": n_band,
        "n_grown": int(grown.sum()),
        "h_max_median": float(np.median(hb)),
        "h_max_p90": float(np.percentile(hb, 90)),
    }


def compose_geometry(
    env_coords,
    concept_coords,
    env_w,
    concept_w,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    fill: bool = True,
    max_dig: float | None = None,
    z_lo: int = 0,
    z_hi: int = 63,
    return_prov: bool = False,
) -> np.ndarray:
    """Compose one concept SS world into the environment world.

    When ``return_prov=True``, return ``(coords, prov)``: ``prov [X,Y,Z]`` int8
    per-voxel provenance (1 = kept concept voxels and fill above the crust; 0 = environment).

    Args:
        env_coords / concept_coords: ``[N,4]`` int voxel coords (same world).
        env_w / concept_w: per-voxel soft weights ``w ∈ [0,1]`` (constant per
            planar column in practice — e.g. skeleton-distance weights).
        grid_shape: planar voxel grid ``(P0, P1)``.
        fill: solid-fill ``[floor(g_env), top]`` for grown concept columns whose
            top rises above the environment ground.
        max_dig: cap the dig depth of concept voxels at ``g_env(col) − max_dig``
            (stops concept-world foundations/roots from piercing the environment floor and hanging as "icicles"; None = unlimited).
            Applies uniformly to every concept class.

    Returns:
        composed ``[M,4]`` int64 coords (sorted, deduplicated, batch col = 0).
    """
    env = _as_np4(env_coords)
    con = _as_np4(concept_coords)
    w_env = _check_w(env_w, env.shape[0], "env_w")
    w_con = _check_w(concept_w, con.shape[0], "concept_w")
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    z_lo, z_hi = int(z_lo), int(z_hi)
    if z_hi < z_lo:
        raise ValueError("z_hi must be >= z_lo")

    g_env = estimate_ground_map(
        env, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
    )
    g_con = estimate_ground_map(
        con, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
    )

    # Concepts first grow/dig inside their own columns; the environment-yield rule needs to know which columns really have concept growth
    # (if the environment yielded on an empty concept column it would leave a hole).
    p0i, p1i = p0, p1
    has_con = np.zeros((p0i, p1i), dtype=bool)
    con_kept_z: np.ndarray | None = None
    con_kept_xy: tuple[np.ndarray, np.ndarray] | None = None
    if con.shape[0] > 0:
        cx0 = np.clip(con[:, 1], 0, p0i - 1)
        cy0 = np.clip(con[:, 2], 0, p1i - 1)
        h0 = con[:, 3].astype(np.float64) - g_con[cx0, cy0]
        h_max0 = np.full((p0i, p1i), -np.inf, dtype=np.float64)
        h_min0 = np.full((p0i, p1i), np.inf, dtype=np.float64)
        np.maximum.at(h_max0, (cx0, cy0), h0)
        np.minimum.at(h_min0, (cx0, cy0), h0)
        hm0 = np.maximum(h_max0[cx0, cy0], 0.0)
        hn0 = np.minimum(h_min0[cx0, cy0], 0.0)
        active0 = w_con > W_EPS
        keep_con0 = active0 & (
            ((h0 >= 0.0) & (h0 <= w_con * hm0)) | ((h0 < 0.0) & (h0 >= w_con * hn0))
        )
        if bool(keep_con0.any()):
            has_con[cx0[keep_con0], cy0[keep_con0]] = True
            con_kept_z = np.clip(np.rint(g_env[cx0, cy0] + h0), z_lo, z_hi)
            if max_dig is not None:
                dig_floor = np.floor(g_env[cx0, cy0]) - float(max_dig)
                con_kept_z = np.maximum(con_kept_z, dig_floor)
                con_kept_z = np.clip(con_kept_z, z_lo, z_hi)
            con_kept_xy = (cx0, cy0)

    parts: list[np.ndarray] = []

    # ── environment: keep everything at or below the surface; above the surface yield by (1−w); columns with no concept growth do not yield ──
    if env.shape[0] > 0:
        ex = np.clip(env[:, 1], 0, p0i - 1)
        ey = np.clip(env[:, 2], 0, p1i - 1)
        e = env[:, 3].astype(np.float64) - g_env[ex, ey]
        e_max = np.full((p0i, p1i), -np.inf, dtype=np.float64)
        np.maximum.at(e_max, (ex, ey), e)
        em = np.maximum(e_max[ex, ey], 0.0)
        keep_env = (e <= 0.0) | (e <= (1.0 - w_env) * em) | (~has_con[ex, ey])
        parts.append(env[keep_env])

    # ── concept: after baseline alignment, grow by w (h≥0) / dig (h<0) ──────────────────────
    top = np.full((p0i, p1i), -np.inf, dtype=np.float64)  # kept concept column tops
    if con_kept_z is not None:
        kc = keep_con0
        z_new = con_kept_z[kc]
        c_new = con[kc].copy()
        c_new[:, 3] = z_new.astype(np.int64)
        parts.append(c_new)
        np.maximum.at(top, (cx0[kc], cy0[kc]), z_new)

    # ── solid fill: columns whose top > g_env fill [floor(g_env), top] ─────────────
    if fill and np.isfinite(top).any():
        fill_mask = top > g_env
        if bool(fill_mask.any()):
            cols = np.argwhere(fill_mask)
            lo = np.floor(g_env[cols[:, 0], cols[:, 1]]).astype(np.int64)
            hi = top[cols[:, 0], cols[:, 1]].astype(np.int64)
            lo = np.clip(lo, z_lo, z_hi)
            hi = np.clip(hi, z_lo, z_hi)
            cnt = np.maximum(hi - lo + 1, 0)
            total = int(cnt.sum())
            if total > 0:
                fx = np.repeat(cols[:, 0], cnt)
                fy = np.repeat(cols[:, 1], cnt)
                starts = np.repeat(lo, cnt)
                offs = np.arange(total, dtype=np.int64) - np.repeat(
                    np.cumsum(cnt) - cnt, cnt
                )
                fz = starts + offs
                fill_arr = np.stack(
                    [np.zeros(total, dtype=np.int64), fx, fy, fz], axis=1
                )
                parts.append(fill_arr)

    if not parts:
        if return_prov:
            return (
                np.zeros((0, 4), dtype=np.int64),
                np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8),
            )
        return np.zeros((0, 4), dtype=np.int64)
    out = np.concatenate(parts, axis=0)
    out[:, 1] = np.clip(out[:, 1], 0, p0 - 1)
    out[:, 2] = np.clip(out[:, 2], 0, p1 - 1)
    out[:, 3] = np.clip(out[:, 3], z_lo, z_hi)
    key = (out[:, 1] * p1 + out[:, 2]) * (z_hi - z_lo + 1) + (out[:, 3] - z_lo)
    uniq = np.unique(key)
    res = np.zeros((uniq.shape[0], 4), dtype=np.int64)
    res[:, 1] = uniq // ((z_hi - z_lo + 1) * p1)
    res[:, 2] = (uniq // (z_hi - z_lo + 1)) % p1
    res[:, 3] = uniq % (z_hi - z_lo + 1) + z_lo
    if return_prov:
        prov = np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
        if con_kept_z is not None:
            kc = keep_con0
            cxk, cyk = cx0[kc], cy0[kc]
            prov[cxk, cyk, con_kept_z[kc].astype(np.int64) - z_lo] = 1
        if fill and np.isfinite(top).any():
            fmask = top > g_env
            fcols = np.argwhere(fmask)
            for x, y in fcols:
                lo = max(int(np.floor(g_env[x, y])) + 1, z_lo)
                hi = min(int(top[x, y]), z_hi)
                if hi >= lo:
                    prov[x, y, lo - z_lo : hi - z_lo + 1] = 1
        return res, prov
    return res


def band_continuity_ratio(
    coords,
    planar_w,
    *,
    band_thresh: float = 0.5,
) -> dict:
    """Continuity of occupied in-band columns: size of the largest 8-connected component / total band columns.

    Depends only on the map band field and occupancy (no class special case, no gradients). 20 isolated columns (cont≈1/N) and
    a run of 20 connected columns (cont≈20/N) are strictly separated by this metric — "continuous" becomes an optimizable
    objective. An empty band (no band columns) returns 0.

    Args:
        coords: ``[N,4]`` voxel coords (planar columns 1,2) or an ``[X,Y]`` bool occupancy grid.
        planar_w: ``[X,Y]`` float full planar soft band-weight map (skeleton distance field).

    Returns:
        ``{"cont_ratio", "largest_comp", "n_band_cols", "n_occ_band_cols",
        "occ_frac", "largest_hole"}``; ``largest_hole`` = size of the largest 8-connected hole of unoccupied
        in-band columns (break-length measure; smaller is better).
    """
    from scipy.ndimage import label

    pw = np.asarray(planar_w, dtype=np.float64)
    p0, p1 = pw.shape
    arr = np.asarray(coords)
    if arr.ndim == 2 and tuple(arr.shape) == (p0, p1):
        occ = np.asarray(arr, dtype=bool)
    else:
        arr = _as_np4(coords)
        occ = np.zeros((p0, p1), dtype=bool)
        if arr.shape[0] > 0:
            occ[np.clip(arr[:, 1], 0, p0 - 1), np.clip(arr[:, 2], 0, p1 - 1)] = True
    band = pw > float(band_thresh)
    n_band = int(band.sum())
    if n_band == 0:
        return {
            "cont_ratio": 0.0, "largest_comp": 0, "n_band_cols": 0,
            "n_occ_band_cols": 0, "occ_frac": 0.0, "largest_hole": 0,
        }
    st8 = np.ones((3, 3), dtype=int)
    occ_band = band & occ
    n_occ = int(occ_band.sum())
    lab, n_comp = label(occ_band, structure=st8)
    largest = int(np.bincount(lab.ravel())[1:].max()) if n_comp else 0
    hole = band & ~occ
    hlab, n_hole = label(hole, structure=st8)
    largest_hole = int(np.bincount(hlab.ravel())[1:].max()) if n_hole else 0
    return {
        "cont_ratio": float(largest / n_band),
        "largest_comp": largest,
        "n_band_cols": n_band,
        "n_occ_band_cols": n_occ,
        "occ_frac": float(n_occ / n_band),
        "largest_hole": largest_hole,
    }


def grown_column_grid(
    coords,
    grid_shape: tuple[int, int],
    *,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    min_growth: float = 4.0,
) -> np.ndarray:
    """``[X, Y]`` bool: "grown columns" whose in-column max relative height satisfies ``h_max ≥ min_growth``.

    Same ground estimate and threshold semantics as ``band_growth_coverage``; the continuity metric acts on
    this grid (not the full occupancy grid — the concept world's ground slab covers almost every in-band column, so a
    full-occupancy definition has no discriminative power).
    """
    arr = _as_np4(coords)
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    grown = np.zeros((p0, p1), dtype=bool)
    if arr.shape[0] == 0:
        return grown
    g = estimate_ground_map(
        arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
    )
    x = np.clip(arr[:, 1], 0, p0 - 1)
    y = np.clip(arr[:, 2], 0, p1 - 1)
    h = arr[:, 3].astype(np.float64) - g[x, y]
    h_max = np.full((p0, p1), -np.inf, dtype=np.float64)
    np.maximum.at(h_max, (x, y), h)
    return h_max >= float(min_growth)


def compose_geometry_union(
    env_coords,
    donor_coords_list,
    env_w,
    donor_ws,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    fill: bool = True,
    max_dig: float | None = None,
    select: str = "polarity",
    band_thresh: float = 0.5,
    switch_penalty: float = 3.0,
    jump_weight: float = 0.5,
    height_weight: float = 0.3,
    lateral_inherit: bool = False,
    bridge_max_span: int = 0,
    z_lo: int = 0,
    z_hi: int = 63,
    return_prov: bool = False,
) -> tuple:
    """Combine the environment and concept column heights using local ground estimates and the guide mask."""
    if len(donor_coords_list) == 0:
        raise ValueError("donor_coords_list must be non-empty")
    if len(donor_ws) != len(donor_coords_list):
        raise ValueError("donor_ws length must match donor_coords_list")
    select = str(select).lower()
    if select not in ("polarity", "max_height", "dp"):
        raise ValueError(f"select must be polarity|max_height|dp, got {select!r}")
    K = len(donor_coords_list)
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])

    env = _as_np4(env_coords)
    w_env = _check_w(env_w, env.shape[0], "env_w")
    g_env = estimate_ground_map(
        env, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
    )

    # ── per donor: independent ground estimate + the same keep/align rules as compose_geometry ──────
    top_k = np.full((K, p0, p1), -np.inf, dtype=np.float64)  # per-donor per-column column-top z'
    top_dev = np.full((K, p0, p1), -np.inf, dtype=np.float64)  # highest kept h (concept frame)
    bot_dev = np.full((K, p0, p1), np.inf, dtype=np.float64)  # deepest kept h (concept frame)
    kept_parts: list[np.ndarray] = []   # kept concept voxels (with a donor-id column)
    donor_of: list[np.ndarray] = []
    for d, (cd, wd) in enumerate(zip(donor_coords_list, donor_ws)):
        con = _as_np4(cd)
        w_con = _check_w(wd, con.shape[0], f"donor_ws[{d}]")
        if con.shape[0] == 0:
            continue
        g_con = estimate_ground_map(
            con, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
        )
        cx = np.clip(con[:, 1], 0, p0 - 1)
        cy = np.clip(con[:, 2], 0, p1 - 1)
        h = con[:, 3].astype(np.float64) - g_con[cx, cy]
        h_max = np.full((p0, p1), -np.inf, dtype=np.float64)
        h_min = np.full((p0, p1), np.inf, dtype=np.float64)
        np.maximum.at(h_max, (cx, cy), h)
        np.minimum.at(h_min, (cx, cy), h)
        hm = np.maximum(h_max[cx, cy], 0.0)
        hn = np.minimum(h_min[cx, cy], 0.0)
        active = w_con > W_EPS
        keep = active & (((h >= 0.0) & (h <= w_con * hm)) | ((h < 0.0) & (h >= w_con * hn)))
        if not bool(keep.any()):
            continue
        z_new = np.rint(g_env[cx, cy] + h)
        if max_dig is not None:
            dig_floor = np.floor(g_env[cx, cy]) - float(max_dig)
            z_new = np.maximum(z_new, dig_floor)
        z_new = np.clip(z_new, z_lo, z_hi)
        kc = con[keep].copy()
        kc[:, 3] = z_new[keep].astype(np.int64)
        kept_parts.append(kc)
        donor_of.append(np.full(int(keep.sum()), d, dtype=np.int64))
        kcx, kcy = cx[keep], cy[keep]
        np.maximum.at(top_k[d], (kcx, kcy), z_new[keep])
        np.maximum.at(top_dev[d], (kcx, kcy), h[keep])
        np.minimum.at(bot_dev[d], (kcx, kcy), h[keep])

    # ── group polarity (polarity mode only): concept tail height vs environment tail height ─────────
    # Deviation relative to the concept's own ground is also positive for concave classes
    # (the p15 ground sits at the slab bottom), so it cannot express "concave"; use an environment-referenced tail measure instead.
    polarity = +1
    if select in ("polarity", "dp"):
        band_cols = np.isfinite(top_dev).any(axis=0)  # columns where any donor has a kept voxel
        n_band = int(band_cols.sum())
        if n_band == 0:
            print("[union] polarity: no in-band donor columns, default +1")
        else:
            con_q90 = float(
                np.percentile(top_dev[:, band_cols][np.isfinite(top_dev[:, band_cols])], 90)
            )
            # Environment height above ground e_max on the same columns (relative to g_env)
            e_max = np.full((p0, p1), -np.inf, dtype=np.float64)
            if env.shape[0] > 0:
                ex = np.clip(env[:, 1], 0, p0 - 1)
                ey = np.clip(env[:, 2], 0, p1 - 1)
                np.maximum.at(e_max, (ex, ey), env[:, 3].astype(np.float64) - g_env[ex, ey])
            env_band = e_max[band_cols]
            env_band = env_band[np.isfinite(env_band)]
            env_q90 = float(np.percentile(env_band, 90)) if env_band.size else 0.0
            polarity = +1 if con_q90 > env_q90 else -1
            print(
                f"[union] group polarity={'+1' if polarity > 0 else '-1'} "
                f"(concept top_dev q90={con_q90:.1f} vs env band e_max q90={env_q90:.1f}, "
                f"band cols={n_band})"
            )

    # ── pick a donor per column; no donor = keep the hole as-is ────────────────────────────────────
    if select == "max_height" or polarity > 0:
        # Raised type: the highest column top / upward deviation (the two measures rank columns the same, since g_env is per-column).
        valid = np.isfinite(top_dev)  # [K,X,Y]: has a kept voxel (including h=0 ground contact)
        score = np.where(valid, top_dev, -np.inf)
    else:
        # Concave type: first drop tail stray columns (top_dev > in-class in-band q95) (a tall stray column inside a concave
        # class is a reverse donor); among qualified donors take the lowest placed column surface (= the most depressed water/ditch
        # bottom); a column with no qualified donor → leave empty (keep the environment; more reasonable than reverse growth).
        pool = top_dev[np.isfinite(top_dev)]
        q95 = float(np.percentile(pool, 95)) if pool.size else np.inf
        valid = np.isfinite(top_dev) & (top_dev <= q95)
        score = np.where(valid, -top_dev, -np.inf)  # argmax = lowest column surface
        print(f"[union] polarity -1: top_dev q95={q95:.1f} (drop tail stray columns)")
    # Shared by DP / bridging: column-level band mask → skeleton paths
    paths = None
    bridge_vox = None
    if select == "dp" or int(bridge_max_span) > 0:
        wcol = np.zeros((p0, p1), dtype=np.float64)
        if env.shape[0] > 0:
            np.maximum.at(
                wcol,
                (np.clip(env[:, 1], 0, p0 - 1), np.clip(env[:, 2], 0, p1 - 1)),
                w_env,
            )
        paths = band_paths(wcol > float(band_thresh))

    if select == "dp":
        # Viterbi DP along the band skeleton path: emission is the height preference along the polarity direction,
        # transition = column-top jump + switch penalty. The candidate set matches polarity.
        # DP scores flip sign by polarity: +1 higher is better, −1 lower is better (valid has already dropped stray columns).
        score_dp = np.where(polarity > 0, top_dev, -top_dev)
        chosen = np.full((p0, p1), -1, dtype=np.int64)
        for path in paths or []:
            assign = dp_donor_assign_path(
                path,
                score_dp,
                valid,
                height_weight=height_weight,
                jump_weight=jump_weight,
                switch_penalty=switch_penalty,
            )
            for (x, y), d in zip(path, assign):
                if d >= 0:
                    chosen[x, y] = int(d)
        # The skeleton is the band centerline (1 column wide). When lateral_inherit=True, unassigned in-band columns inherit
        # the donor of the nearest skeleton column — measured (v9a round 1) this breaks lateral union coverage (a wall's width
        # coverage comes from lateral donor diversity; inheritance also pins the skeleton donor's no-growth lateral columns) →
        # default False: columns off the skeleton always fall back to the per-column polarity optimum.
        from scipy.ndimage import distance_transform_edt

        assigned = chosen >= 0
        if bool(assigned.any()):
            need = (
                (wcol > float(band_thresh)) & (~assigned) & valid.any(axis=0)
                if lateral_inherit
                else np.zeros((p0, p1), dtype=bool)
            )
            if bool(need.any()):
                dist, inds = distance_transform_edt(~assigned, return_indices=True)
                xs, ys = np.nonzero(need)
                nn_d = chosen[inds[0][xs, ys], inds[1][xs, ys]]
                ok = valid[nn_d, xs, ys]
                chosen[xs[ok], ys[ok]] = nn_d[ok]
            # Fallback: unassigned columns that still have a donor (outside the band / on the shoulder) take the per-column polarity optimum
            # (DP only owns coherence of the in-band trunk; w-scaled feathering is left to the per-column rule).
            rest = (~(chosen >= 0)) & valid.any(axis=0)
            if bool(rest.any()):
                chosen[rest] = np.argmax(score, axis=0)[rest]
        has_con = chosen >= 0
        print(
            f"[union] dp assign: paths={len(paths or [])} served={int(has_con.sum())} "
            f"(gamma={switch_penalty} jump={jump_weight} height={height_weight})"
        )
    else:
        best_score = score.max(axis=0)
        has_con = np.isfinite(best_score)
        chosen = np.where(has_con, np.argmax(score, axis=0), -1).astype(np.int64)
    best_top = np.where(
        chosen[None] == np.arange(top_k.shape[0])[:, None, None],
        top_k, -np.inf,
    ).max(axis=0)  # placed column top of the chosen donor (for fill)

    # ── small-hole bridging (bridge_max_span > 0): skeleton-path interpolation + EDT expansion inside the band width ──
    if int(bridge_max_span) > 0 and paths is not None:
        from scipy.ndimage import distance_transform_edt

        placed = np.where(has_con, best_top, np.nan)  # placed column surface (donor)
        # (a) inside the skeleton path: linear interpolation of the nearest served columns on both sides
        bridged_cols: dict[tuple[int, int], float] = {}
        for path in paths:
            served = np.array([has_con[x, y] for x, y in path], dtype=bool)
            tops = np.array(
                [placed[x, y] if has_con[x, y] else np.nan for x, y in path]
            )
            bridged_cols.update(
                bridge_path_gaps(path, served, tops, max_span=int(bridge_max_span))
            )
        for (x, y), t in bridged_cols.items():
            has_con[x, y] = True
            placed[x, y] = t
        # (b) pinholes of non-skeleton columns inside the band width: EDT flat-extends the nearest served column (distance ≤ max_span)
        wcol2 = np.zeros((p0, p1), dtype=np.float64)
        if env.shape[0] > 0:
            np.maximum.at(
                wcol2,
                (np.clip(env[:, 1], 0, p0 - 1), np.clip(env[:, 2], 0, p1 - 1)),
                w_env,
            )
        band = wcol2 > float(band_thresh)
        hole = band & ~has_con
        if bool(hole.any()) and bool(has_con.any()):
            from scipy.ndimage import label as _label

            # Span limit on the same scale as path segments: a hole component (8-connected, column count) > max_span
            # is left empty as a whole (long holes are kept as-is); only small holes/pinholes enter the EDT flat extension.
            hlab, nhole = _label(hole, structure=np.ones((3, 3), dtype=int))
            if nhole:
                hsizes = np.bincount(hlab.ravel())
                big = hsizes > int(bridge_max_span)
                big[0] = False
                hole = hole & ~big[hlab]
            dist, inds = distance_transform_edt(~has_con, return_indices=True)
            fillable = hole & (dist <= float(bridge_max_span))
            xs, ys = np.nonzero(fillable)
            for x, y in zip(xs.tolist(), ys.tolist()):
                if (x, y) in bridged_cols:
                    continue
                t = placed[int(inds[0, x, y]), int(inds[1, x, y])]
                if np.isfinite(t):
                    bridged_cols[(x, y)] = float(t)
                    has_con[x, y] = True
                    placed[x, y] = float(t)
        for x, y in bridged_cols:
            chosen[x, y] = -2  # bridged-column marker
        if bridged_cols:
            bx = np.array([c[0] for c in bridged_cols], dtype=np.int64)
            by = np.array([c[1] for c in bridged_cols], dtype=np.int64)
            lo = np.floor(g_env[bx, by]).astype(np.int64)
            hi = np.rint(np.array([bridged_cols[c] for c in zip(bx, by)])).astype(np.int64)
            hi = np.maximum(hi, lo)  # if the column surface is below the ground, keep only the ground layer
            cnt = np.maximum(hi - lo + 1, 0)
            total = int(cnt.sum())
            if total > 0:
                fx = np.repeat(bx, cnt)
                fy2 = np.repeat(by, cnt)
                starts = np.repeat(lo, cnt)
                offs = np.arange(total, dtype=np.int64) - np.repeat(
                    np.cumsum(cnt) - cnt, cnt
                )
                bridge_vox = np.stack(
                    [np.zeros(total, dtype=np.int64), fx, fy2, starts + offs],
                    axis=1,
                )
        print(
            f"[union] bridge: {len(bridged_cols)} cols bridged "
            f"(max_span={bridge_max_span})"
        )

    parts: list[np.ndarray] = []
    if bridge_vox is not None:
        parts.append(bridge_vox)
    # Environment rule (same as compose_geometry; columns with no concept donor do not yield)
    if env.shape[0] > 0:
        ex = np.clip(env[:, 1], 0, p0 - 1)
        ey = np.clip(env[:, 2], 0, p1 - 1)
        e = env[:, 3].astype(np.float64) - g_env[ex, ey]
        e_max = np.full((p0, p1), -np.inf, dtype=np.float64)
        np.maximum.at(e_max, (ex, ey), e)
        em = np.maximum(e_max[ex, ey], 0.0)
        keep_env = (e <= 0.0) | (e <= (1.0 - w_env) * em) | (~has_con[ex, ey])
        parts.append(env[keep_env])
    # Voxels of the chosen donor
    concept_vox: list[np.ndarray] = []
    if kept_parts:
        all_con = np.concatenate(kept_parts, axis=0)
        all_donor = np.concatenate(donor_of, axis=0)
        ccx = np.clip(all_con[:, 1], 0, p0 - 1)
        ccy = np.clip(all_con[:, 2], 0, p1 - 1)
        take = chosen[ccx, ccy] == all_donor
        if bool(take.any()):
            parts.append(all_con[take])
            concept_vox.append(all_con[take])
    # fill (same as compose_geometry: solid-fill [floor(g_env), top] when the column top > g_env)
    # Bridged columns already carry their own solid voxels (bridge_vox) and do not go through fill.
    top_sel = np.where(
        has_con & (chosen >= 0) & (best_top > g_env), best_top, -np.inf
    )
    if fill and np.isfinite(top_sel).any():
        cols = np.argwhere(np.isfinite(top_sel))
        lo = np.floor(g_env[cols[:, 0], cols[:, 1]]).astype(np.int64)
        hi = top_sel[cols[:, 0], cols[:, 1]].astype(np.int64)
        lo = np.clip(lo, z_lo, z_hi)
        hi = np.clip(hi, z_lo, z_hi)
        cnt = np.maximum(hi - lo + 1, 0)
        total = int(cnt.sum())
        if total > 0:
            fx = np.repeat(cols[:, 0], cnt)
            fy = np.repeat(cols[:, 1], cnt)
            starts = np.repeat(lo, cnt)
            offs = np.arange(total, dtype=np.int64) - np.repeat(
                np.cumsum(cnt) - cnt, cnt
            )
            parts.append(
                np.stack(
                    [np.zeros(total, dtype=np.int64), fx, fy, starts + offs], axis=1
                )
            )
    if not parts:
        if return_prov:
            return (
                np.zeros((0, 4), dtype=np.int64),
                chosen,
                np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8),
            )
        return np.zeros((0, 4), dtype=np.int64), chosen
    out = np.concatenate(parts, axis=0)
    out[:, 1] = np.clip(out[:, 1], 0, p0 - 1)
    out[:, 2] = np.clip(out[:, 2], 0, p1 - 1)
    out[:, 3] = np.clip(out[:, 3], z_lo, z_hi)
    key = (out[:, 1] * p1 + out[:, 2]) * (z_hi - z_lo + 1) + (out[:, 3] - z_lo)
    uniq = np.unique(key)
    res = np.zeros((uniq.shape[0], 4), dtype=np.int64)
    res[:, 1] = uniq // ((z_hi - z_lo + 1) * p1)
    res[:, 2] = (uniq // (z_hi - z_lo + 1)) % p1
    res[:, 3] = uniq % (z_hi - z_lo + 1) + z_lo
    if return_prov:
        prov = np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
        for cp in concept_vox + ([bridge_vox] if bridge_vox is not None else []):
            if cp is not None and cp.shape[0]:
                prov[cp[:, 1], cp[:, 2], cp[:, 3] - z_lo] = 1
        # fill voxels = concept support (the solid-fill span of top_sel); but the environment crust
        # (z ≤ floor(g_env), the e≤0 span) stays environment provenance — the lower base of a column and the upper
        # concept growth are strictly separated in provenance.
        if fill and np.isfinite(top_sel).any():
            fcols = np.argwhere(np.isfinite(top_sel))
            for x, y in fcols:
                lo = max(int(np.floor(g_env[x, y])) + 1, z_lo)
                hi = min(int(top_sel[x, y]), z_hi)
                if hi >= lo:
                    prov[x, y, lo - z_lo : hi - z_lo + 1] = 1
        return res, chosen, prov
    return res, chosen


# ── donor assignment along skeleton paths (DP) and small-hole bridging ──────────────────────────────────

_NEI8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def band_paths(band_mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Skeletonize the band mask and split it into paths between nodes (column-coordinate sequences, 8-connected).

    A node = a skeleton pixel whose degree ≠ 2 (endpoint degree 1, junction degree ≥3); a path = the degree-2
    chain between nodes; a pure loop (all degree 2) is walked from an arbitrary point. A junction column belongs to several paths (the caller lets a later path
    overwrite an earlier one — a documented approximation; donor assignment at junction columns is not globally consistent).
    """
    from scipy.ndimage import convolve
    from skimage.morphology import skeletonize

    band_mask = np.asarray(band_mask, dtype=bool)
    skel = skeletonize(band_mask)
    if not bool(skel.any()):
        return []
    deg = (
        convolve(skel.astype(np.int32), np.ones((3, 3), dtype=np.int32), mode="constant")
        - skel.astype(np.int32)
    )
    pts = set(map(tuple, np.argwhere(skel).tolist()))
    nodes = {p for p in pts if int(deg[p]) != 2}

    def _neigh(p):
        return [
            (p[0] + dx, p[1] + dy) for dx, dy in _NEI8 if (p[0] + dx, p[1] + dy) in pts
        ]

    seen: set[tuple] = set()
    paths: list[list[tuple[int, int]]] = []

    def _walk(a, b):
        path = [a, b]
        seen.add((a, b))
        seen.add((b, a))
        cur = b
        while cur not in nodes:
            nxts = [q for q in _neigh(cur) if (cur, q) not in seen]
            if not nxts:
                break
            nxt = nxts[0]
            seen.add((cur, nxt))
            seen.add((nxt, cur))
            path.append(nxt)
            cur = nxt
        return path

    for n in nodes:
        for nb in _neigh(n):
            if (n, nb) not in seen:
                paths.append(_walk(n, nb))
    # Pure loops (leftover edges with no node)
    for p in list(pts):
        for nb in _neigh(p):
            if (p, nb) not in seen:
                paths.append(_walk(p, nb))
    return paths


def dp_donor_assign_path(
    path: list[tuple[int, int]],
    top_dev: np.ndarray,
    valid: np.ndarray,
    *,
    height_weight: float = 0.3,
    jump_weight: float = 0.5,
    switch_penalty: float = 3.0,
) -> np.ndarray:
    """Viterbi DP donor assignment on a single skeleton path.

    Objective (pure geometry, no class special case):
        Σ_i −height_weight·top_dev[d_i] (height preference along the polarity direction; the caller has already
        flipped the sign of top_dev by polarity) + Σ jump_weight·|top_i − top_{i−1}|
        + switch_penalty·[d_i ≠ d_{i−1}]
    Constraint: each column may only pick a donor that is ``valid`` on that column; a column with no valid donor stays −1
    (the path is split into feasible segments and each is DP'd separately).

    Returns:
        ``[L]`` int64 donor indices (−1 = no donor, left empty).
    """
    K = int(top_dev.shape[0])
    L = len(path)
    out = np.full(L, -1, dtype=np.int64)
    INF = 1e18

    def _tops(i):
        x, y = path[i]
        return top_dev[:, x, y], valid[:, x, y]

    i = 0
    while i < L:
        _, v = _tops(i)
        if not bool(v.any()):
            i += 1
            continue
        j = i
        while j + 1 < L and bool(_tops(j + 1)[1].any()):
            j += 1
        # DP over path[i..j]
        n = j - i + 1
        V = np.full((n, K), INF)
        ptr = np.full((n, K), -1, dtype=np.int64)
        t0, v0 = _tops(i)
        V[0] = np.where(v0, -height_weight * t0, INF)
        for k in range(1, n):
            tk, vk = _tops(i + k)
            tp, _ = _tops(i + k - 1)
            tp_ok = np.isfinite(tp)
            tp_c = np.where(tp_ok, tp, 0.0)
            for b in range(K):
                if not vk[b]:
                    continue
                trans = (
                    V[k - 1]
                    + np.where(tp_ok, jump_weight * np.abs(tp_c - tk[b]), 0.0)
                    + np.where(np.arange(K) == b, 0.0, switch_penalty)
                )
                a = int(np.argmin(trans))
                V[k, b] = trans[a] - height_weight * tk[b]
                ptr[k, b] = a
        b = int(np.argmin(V[n - 1]))
        for k in range(n - 1, -1, -1):
            out[i + k] = b
            b = int(ptr[k, b]) if k > 0 else -1
        i = j + 1
    return out


def bridge_path_gaps(
    path: list[tuple[int, int]],
    served: np.ndarray,
    placed_top: np.ndarray,
    *,
    max_span: int = 8,
) -> dict[tuple[int, int], float]:
    """Bridge small holes of no-donor columns on a path: linearly interpolate column tops of the nearest served columns on both sides by path distance.

    A hole run is bridged only if its length ≤ ``max_span``; longer runs are left empty as-is. A dangling run at a path endpoint is
    flat-extended from the single-sided column top. Pure geometric closing, one semantics for raised and concave (what is interpolated is the placed column
    surface, polarity-agnostic). Returns ``{column: column top}``.
    """
    L = len(path)
    served = np.asarray(served, dtype=bool)
    placed_top = np.asarray(placed_top, dtype=np.float64)
    out: dict[tuple[int, int], float] = {}
    i = 0
    while i < L:
        if served[i]:
            i += 1
            continue
        j = i
        while j + 1 < L and not served[j + 1]:
            j += 1
        run = j - i + 1
        if run <= int(max_span):
            t0 = placed_top[i - 1] if i > 0 and served[i - 1] else None
            t1 = placed_top[j + 1] if j + 1 < L and served[j + 1] else None
            for k in range(i, j + 1):
                if t0 is not None and t1 is not None:
                    t = t0 + (t1 - t0) * (k - i + 1) / (run + 1)
                elif t0 is not None:
                    t = t0
                elif t1 is not None:
                    t = t1
                else:
                    continue
                out[path[k]] = float(t)
        i = j + 1
    return out


def provenance_point_weights(
    prov_cls: np.ndarray,
    coords,
    n_classes: int,
    *,
    dilate: int = 0,
    dilate_weight: float = 0.5,
) -> np.ndarray:
    """Per-voxel concept weights ``[N, F]`` (SLAT provenance conditioning).

    ``prov_cls`` ``[X,Y,Z]`` int8: per-voxel class ownership of the compose output (≥0 = that class's concept
    donor/fill/bridge, −1 = environment). ``coords`` lines up one-to-one with it (``[N,4]``).
    Concept voxels have weight 1, environment 0; when ``dilate`` > 0 the shell of N voxels outside the core
    (expanded only into environment voxels) takes ``dilate_weight`` — boundary softness is tunable, default 0 = hard boundary.
    """
    from scipy.ndimage import binary_dilation

    prov = np.asarray(prov_cls)
    if prov.ndim != 3:
        raise ValueError(f"prov_cls shape {prov.shape} expected [X,Y,Z]")
    arr = _as_np4(coords)
    F = int(n_classes)
    if F < 1:
        raise ValueError("n_classes must be >= 1")
    if dilate < 0:
        raise ValueError("dilate must be >= 0")
    if not (0.0 <= dilate_weight <= 1.0):
        raise ValueError("dilate_weight must be in [0, 1]")
    wvol = np.zeros((*prov.shape, F), dtype=np.float32)
    for fi in range(F):
        core = prov == fi
        wvol[..., fi][core] = 1.0
        if dilate > 0 and bool(core.any()):
            shell = binary_dilation(core, iterations=int(dilate)) & (prov < 0)
            wvol[..., fi][shell] = float(dilate_weight)
    x = np.clip(arr[:, 1], 0, prov.shape[0] - 1)
    y = np.clip(arr[:, 2], 0, prov.shape[1] - 1)
    z = np.clip(arr[:, 3], 0, prov.shape[2] - 1)
    return wvol[x, y, z]


def provenance_shell_volume(
    prov_cls: np.ndarray,
    fi_list,
    dilate: int,
) -> np.ndarray:
    """Provenance shell voxel mask ``[X,Y,Z]`` bool for a given set of classes.

    Shell = ``dilate`` iterations of city-block dilation of those class cores ∩ environment voxels
    (``prov < 0``), the same shell definition as ``provenance_point_weights``.
    Use: oneway Pass B three-way dispatch — the shell of a concave (polarity<0) concept is recolored with the
    **environment cond** (the bank lip is "local terrain" that merely happens to sit at the water's edge), not the concept cond.
    """
    from scipy.ndimage import binary_dilation

    prov = np.asarray(prov_cls)
    if dilate < 1:
        raise ValueError("dilate must be >= 1 for a shell to exist")
    core = np.zeros(prov.shape, dtype=bool)
    for fi in fi_list:
        core |= prov == int(fi)
    if not bool(core.any()):
        return np.zeros(prov.shape, dtype=bool)
    return binary_dilation(core, iterations=int(dilate)) & (prov < 0)


def band_slab_occupancy(
    planar_w: np.ndarray,
    *,
    z_lo: int = 26,
    z_hi: int = 30,
    band_thresh: float = 0.5,
    z_size: int = 64,
) -> np.ndarray:
    """Band-shaped thin-slab occupancy (SDEdit base): columns with ``w > band_thresh`` are
    occupied for ``z ∈ [z_lo, z_hi)``. A pure map function, no class special case.

    Returns:
        bool ``[X, Y, z_size]``, marking only the [z_lo, z_hi) interval.
    """
    pw = np.asarray(planar_w, dtype=np.float64)
    band = pw > float(band_thresh)
    occ = np.zeros((*pw.shape, int(z_size)), dtype=bool)
    occ[:, :, int(z_lo) : int(z_hi)] = band[:, :, None]
    return occ


def sdedit_blend(z_init, noise, t_start: float):
    """SDEdit half-noise initial point: ``z = (1−t)·z_init + t·ε`` (rectified-flow convention).

    t=0 → pure z_init (no noise, equivalent to not regenerating); t=1 → pure noise (equivalent to no prior).
    """
    t = float(t_start)
    if not (0.0 <= t <= 1.0):
        raise ValueError("t_start must be in [0, 1]")
    return (1.0 - t) * z_init + t * noise


# ── auto channel dispatch (user decision: every concept class goes through one pipeline; the channel is dispatched from measurements) ──────

# Pipeline constants (a documented decision rule, not a config knob and not a class branch):
# if the p90 of in-band column-top deviation (top_dev = column top − the donor's own p15 ground) is below this value (voxels)
# → a ground-hugging concept (geometric deviation is negligible) → the appearance channel.
CHANNEL_FLAT_DEV_P90 = 2.0


def measure_donor_deviation(
    donor_coords_list,
    w_map: np.ndarray,
    env_coords,
    *,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    exclude_z: tuple[int, int] | None = None,
) -> dict:
    """In-band deviation statistics of the donor group (the measurement for auto channel dispatch; same definition and parameters as compose).

    In-band = ``w_map > W_EPS``. Per donor, per column: ``top_dev = max z − g_con(col)``,
    ``bot_dev = min z − g_con(col)``; ``e_max`` of the environment on the same columns.
    Polarity = whether the q90 of concept top_dev exceeds the q90 of environment e_max (tail measure,
    the same rule as the group polarity in compose_geometry_union).
    """
    wm = np.asarray(w_map, dtype=np.float64)
    p0, p1 = wm.shape
    band = wm > W_EPS
    g_env = estimate_ground_map(
        env_coords, (p0, p1), ground_pct=ground_pct, smooth_k=smooth_k
    )
    e_max = np.full((p0, p1), -np.inf, dtype=np.float64)
    env = _as_np4(env_coords)
    if env.shape[0] > 0:
        np.maximum.at(
            e_max,
            (np.clip(env[:, 1], 0, p0 - 1), np.clip(env[:, 2], 0, p1 - 1)),
            env[:, 3].astype(np.float64) - g_env[
                np.clip(env[:, 1], 0, p0 - 1), np.clip(env[:, 2], 0, p1 - 1)
            ],
        )
    env_band = e_max[band]
    env_band = env_band[np.isfinite(env_band)]
    env_q90 = float(np.percentile(env_band, 90)) if env_band.size else 0.0

    tops, bots = [], []
    for cd in donor_coords_list:
        con = _as_np4(cd)
        if con.shape[0] == 0:
            continue
        g_con = estimate_ground_map(
            con, (p0, p1), ground_pct=ground_pct, smooth_k=smooth_k
        )
        cx = np.clip(con[:, 1], 0, p0 - 1)
        cy = np.clip(con[:, 2], 0, p1 - 1)
        inb = band[cx, cy]
        if exclude_z is not None:
            # General rule: the measurement should measure the concept's own geometry and drop voxels in the z interval
            # of the injected prior (the RePaint occupancy slab). The interval is a known pipeline parameter (repaint.thick).
            inb = inb & ~((con[:, 3] >= exclude_z[0]) & (con[:, 3] < exclude_z[1]))
        if not bool(inb.any()):
            continue
        h = con[inb, 3].astype(np.float64) - g_con[cx[inb], cy[inb]]
        key = cx[inb] * p1 + cy[inb]
        hd = np.full(p0 * p1, -np.inf)
        hb = np.full(p0 * p1, np.inf)
        np.maximum.at(hd, key, h)
        np.minimum.at(hb, key, h)
        tops.append(hd[np.isfinite(hd)])
        bots.append(hb[np.isfinite(hb)])
    tops = np.concatenate(tops) if tops else np.array([0.0])
    bots = np.concatenate(bots) if bots else np.array([0.0])
    con_q90 = float(np.percentile(tops, 90))
    return {
        "top_dev_p50": float(np.percentile(tops, 50)),
        "top_dev_p90": float(np.percentile(tops, 90)),
        "top_dev_max": float(tops.max()),
        "bot_dev_p10": float(np.percentile(bots, 10)),
        "bot_dev_min": float(bots.min()),
        "con_q90": con_q90,
        "env_q90": env_q90,
        "polarity": +1 if con_q90 > env_q90 else -1,
        "n_band_cols": int(band.sum()),
        "n_donor_cols": int(tops.size),
    }


def dispatch_concept_channel(stats: dict) -> str:
    """Auto dispatch rule (a pipeline-constant decision, not a class branch):

    - ``top_dev_p90 < CHANNEL_FLAT_DEV_P90`` (ground-hugging; geometric deviation is negligible)
      → ``appearance``;
    - polarity +1 (raised) → ``assemble`` (the shape library can be harvested);
    - polarity −1 (concave) → ``union`` (+ polarity selection).
    """
    if float(stats["top_dev_p90"]) < CHANNEL_FLAT_DEV_P90:
        return "appearance"
    return "assemble" if int(stats["polarity"]) > 0 else "union"


def clear_band_columns(
    coords,
    w,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    ground_keep: int = 2,
    clear_thresh: float = 0.5,
) -> np.ndarray:
    """Appearance-channel geometry for a ground-hugging concept: clear environment columns in the band core above the ground (leave a thin slab so the bottom is not pierced).

    Same family as the environment yield in ``compose_geometry`` (the zero-height special case "concept height = 0"):
    - ``e = z − g(col) ≤ 0`` (crust) is always kept;
    - the band core (``w ≥ clear_thresh``) also keeps the ground slab with ``e < ground_keep``;
    - other ``e > 0`` is kept iff ``e ≤ (1−w)·e_max(col)`` — the shoulder tapers by w,
      and outside the band (w=0) everything is kept as-is.

    Depends only on the map band field and the ground estimate; no class special case.
    """
    arr = _as_np4(coords)
    w = _check_w(w, arr.shape[0], "w")
    if ground_keep < 1:
        raise ValueError("ground_keep must be >= 1")
    if not (0.0 < clear_thresh <= 1.0):
        raise ValueError("clear_thresh must be in (0, 1]")
    if arr.shape[0] == 0:
        return arr
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    g = estimate_ground_map(arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k)
    x = np.clip(arr[:, 1], 0, p0 - 1)
    y = np.clip(arr[:, 2], 0, p1 - 1)
    e = arr[:, 3].astype(np.float64) - g[x, y]
    e_max = np.full((p0, p1), -np.inf, dtype=np.float64)
    np.maximum.at(e_max, (x, y), e)
    em = np.maximum(e_max[x, y], 0.0)
    keep = (e <= (1.0 - w) * em) | ((w >= float(clear_thresh)) & (e < float(ground_keep)))
    return arr[keep]


def paste_donor_plate(
    coords,
    donor_coords_list,
    donor_ws,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    plate_h: int = 2,
    w_thresh: float = W_EPS,
    z_lo: int = 0,
    z_hi: int = 63,
) -> tuple[np.ndarray, np.ndarray]:
    """Appearance channel for a ground-hugging concept: after clearing, paste the **donor world's ground slab** (replacing exposed crust whose appearance commitment is weak
    — the crust comes from the environment and was never generated as a surface).

    Each in-band column: collect voxels with ``h ∈ [0, plate_h)`` (above each donor's own p15 ground)
    across all donor columns, and place their union starting at ``g_env(col)``. Returns ``(coords, prov_add)``:
    prov_add is ``[X,Y,Z]`` int8 (1 = donor plate = concept provenance), for full-commitment SLAT
    provenance coloring. Pure geometry, no class branch.
    """
    arr = _as_np4(coords)
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    g_env = estimate_ground_map(arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k)
    plate_vox: dict[tuple[int, int], set[int]] = {}
    for cd, wd in zip(donor_coords_list, donor_ws):
        con = _as_np4(cd)
        w = _check_w(wd, con.shape[0], "donor_w")
        if con.shape[0] == 0:
            continue
        g_con = estimate_ground_map(con, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k)
        cx = np.clip(con[:, 1], 0, p0 - 1)
        cy = np.clip(con[:, 2], 0, p1 - 1)
        h = con[:, 3].astype(np.float64) - g_con[cx, cy]
        sel = (w > float(w_thresh)) & (h >= 0.0) & (h < float(plate_h))
        if not bool(sel.any()):
            continue
        z_new = np.clip(np.rint(g_env[cx[sel], cy[sel]] + h[sel]), z_lo, z_hi).astype(np.int64)
        for (x, y), z in zip(zip(cx[sel].tolist(), cy[sel].tolist()), z_new.tolist()):
            plate_vox.setdefault((x, y), set()).add(z)
    if not plate_vox:
        return arr, np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
    add = np.array(
        [(0, x, y, z) for (x, y), zs in plate_vox.items() for z in sorted(zs)],
        dtype=np.int64,
    )
    prov = np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
    prov[add[:, 1], add[:, 2], add[:, 3] - z_lo] = 1
    out = np.concatenate([arr, add], axis=0)
    key = (out[:, 1] * p1 + out[:, 2]) * (z_hi - z_lo + 1) + (out[:, 3] - z_lo)
    uniq = np.unique(key)
    res = np.zeros((uniq.shape[0], 4), dtype=np.int64)
    res[:, 1] = uniq // ((z_hi - z_lo + 1) * p1)
    res[:, 2] = (uniq // (z_hi - z_lo + 1)) % p1
    res[:, 3] = uniq % (z_hi - z_lo + 1) + z_lo
    return res, prov


def repaint_known(z, z_init, eps_known, mask, t: float):
    """RePaint-style hard constraint (rectified-flow version): the band region is overwritten by the forward-noised base state.

    ``z_known(t) = (1−t)·z_init + t·ε_known`` (ε_known is drawn once at the start of sampling);
    outside the mask nothing moves. t=1 → ε_known (start from full noise), t=0 → z_init (terminal = the base).
    """
    t = float(t)
    if not (0.0 <= t <= 1.0):
        raise ValueError("t must be in [0, 1]")
    known = (1.0 - t) * z_init + t * eps_known
    import torch

    if torch.is_tensor(z):
        m = mask.to(dtype=torch.bool)
        while m.ndim < z.ndim:
            m = m[..., None]  # broadcast onto z's trailing dims (e.g. [N] → [N,1] against [N,C])
        return torch.where(m, known.to(z.dtype), z)
    return np.where(mask, known, z)


def close_skeleton_gaps(
    coords,
    w_map: np.ndarray,
    served: np.ndarray,
    *,
    band_thresh: float = 0.5,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    fill_mode: str = "top",
    plate_h: int = 2,
    max_span: int = 8,
    hard_cap: int = 64,
    z_lo: int = 0,
    z_hi: int = 63,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Close leftover skeleton gaps (generic post-process after geometric compose).

    Along the band skeleton path, find **runs of columns that did not meet the bar** (``served`` is supplied by the caller in channel semantics:
    raised = growth met the bar, ground-hugging = has a concept plate, concave = has a concave water surface), and fill column by column by linear interpolation of the measured column tops of the nearest
    met columns on both sides; ``fill_mode="top"`` fills from the ground up to the interpolated column top
    (raised), ``"plate"`` fills only the ``[g, g+plate_h)`` slab (ground-hugging). The span
    adapts: start at ``max_span`` and double until the skeleton is fully covered or ``hard_cap`` is reached. Non-skeleton
    columns inside the band are flat-extended from the nearest met column by EDT (the same span cap).

    Depends only on the band skeleton + measured statistics; no class branch. Returns ``(coords, prov_add, stats)``:
    prov_add [X,Y,Z] int8 (1 = filled voxel = concept provenance).
    """
    from scipy.ndimage import distance_transform_edt

    if fill_mode not in ("top", "plate"):
        raise ValueError(f"fill_mode must be top|plate, got {fill_mode!r}")
    arr = _as_np4(coords)
    wm = np.asarray(w_map, dtype=np.float64)
    p0, p1 = wm.shape
    served = np.asarray(served, dtype=bool)
    if served.shape != (p0, p1):
        raise ValueError(f"served shape {served.shape} != {(p0, p1)}")
    band = wm > float(band_thresh)

    g = estimate_ground_map(arr, (p0, p1), ground_pct=ground_pct, smooth_k=smooth_k)
    top = np.full((p0, p1), np.nan, dtype=np.float64)
    if arr.shape[0] > 0:
        np.fmax.at(
            top,
            (np.clip(arr[:, 1], 0, p0 - 1), np.clip(arr[:, 2], 0, p1 - 1)),
            arr[:, 3].astype(np.float64),
        )

    open_mask = band & ~served
    if not bool(open_mask.any()):
        return arr, np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8), {
            "n_filled_cols": 0, "final_span": 0,
        }

    paths = band_paths(band)
    filled: dict[tuple[int, int], float] = {}
    span = int(max_span)
    while bool(open_mask.any()) and span <= int(hard_cap):
        tops_work = top.copy()
        for col, t in filled.items():
            tops_work[col] = t
        new = 0
        for path in paths:
            srv = np.array(
                [bool(served[x, y]) or (x, y) in filled for x, y in path],
                dtype=bool,
            )
            tps = np.array([tops_work[x, y] for x, y in path], dtype=np.float64)
            need = np.array([bool(open_mask[x, y]) for x, y in path])
            got = bridge_path_gaps(path, srv & ~need, tps, max_span=span)
            for col, t in got.items():
                if open_mask[col] and np.isfinite(t):
                    filled[col] = t
                    open_mask[col] = False
                    tops_work[col] = t
                    new += 1
        span *= 2
    # Non-skeleton columns inside the band: EDT flat-extends the nearest met/already-filled column
    still = open_mask
    if bool(still.any()):
        ref = served.copy()
        for col in filled:
            ref[col] = True
        dist, inds = distance_transform_edt(~ref, return_indices=True)
        xs, ys = np.nonzero(still)
        for x, y in zip(xs.tolist(), ys.tolist()):
            if dist[x, y] <= float(hard_cap):
                t = tops_work[int(inds[0, x, y]), int(inds[1, x, y])]
                if np.isfinite(t):
                    filled[(x, y)] = float(t)

    prov_add = np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
    add = []
    for (x, y), t in filled.items():
        gg = g[x, y]
        if fill_mode == "top":
            tt = float(t) if np.isfinite(t) else float(np.floor(gg))
            tt = max(tt, float(np.floor(gg) + 1.0))
            lo, hi = int(np.floor(gg)), int(round(tt))
        else:
            lo = int(np.floor(gg))
            hi = min(lo + int(plate_h) - 1, z_hi)
        hi = min(hi, z_hi)
        for z in range(max(lo, z_lo), hi + 1):
            add.append((0, x, y, z))
    if add:
        a = np.asarray(add, dtype=np.int64)
        prov_add[a[:, 1], a[:, 2], a[:, 3] - z_lo] = 1
        arr = np.concatenate([arr, a], axis=0)
        key = (arr[:, 1] * p1 + arr[:, 2]) * (z_hi - z_lo + 1) + (arr[:, 3] - z_lo)
        uniq = np.unique(key)
        res = np.zeros((uniq.shape[0], 4), dtype=np.int64)
        res[:, 1] = uniq // ((z_hi - z_lo + 1) * p1)
        res[:, 2] = (uniq // (z_hi - z_lo + 1)) % p1
        res[:, 3] = uniq % (z_hi - z_lo + 1) + z_lo
        arr = res
    stats = {"n_filled_cols": len(filled), "final_span": span}
    return arr, prov_add, stats


# ── constructed continuous-surface channel (unified replacement for the union/appearance geometry steps) ──────────────────


def cone_envelope(seed: np.ndarray, lam: float, *, max_iter: int = 64) -> np.ndarray:
    """Conical lower envelope (city-block): ``S(p) = min_q seed(q) + lam·d4(p,q)``.

    Alternate exact 1-D envelopes along the two axes (running-min trick) until a fixed point. The fixed point satisfies
    ``|S(p) − S(nb)| ≤ lam`` for every 4-neighbor — the Lipschitz guarantee of slope bound λ.
    +inf in ``seed`` means unconstrained.
    """
    if lam <= 0:
        raise ValueError("lam must be > 0")
    S = np.asarray(seed, dtype=np.float64).copy()
    a0 = np.arange(S.shape[0], dtype=np.float64)[:, None] * float(lam)
    a1 = np.arange(S.shape[1], dtype=np.float64)[None, :] * float(lam)
    for _ in range(int(max_iter)):
        prev = S
        for arr, ax in ((a0, 0), (a1, 1)):
            lo = np.minimum.accumulate(S - arr, axis=ax) + arr
            hi = np.flip(
                np.minimum.accumulate(np.flip(S + arr, axis=ax), axis=ax), axis=ax
            ) - arr
            S = np.minimum(S, np.minimum(lo, hi))
        if np.array_equal(S, prev):
            break
    return S


def _fill_nan_nearest(g: np.ndarray) -> np.ndarray:
    """Fill NaN columns (no environment voxels) from the nearest valid column — the harmonic solve needs boundary values over the whole field."""
    from scipy.ndimage import distance_transform_edt

    g = np.asarray(g, dtype=np.float64)
    valid = ~np.isnan(g)
    if bool(valid.all()):
        return g
    if not bool(valid.any()):
        return np.zeros_like(g)
    inds = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return g[inds[0], inds[1]]


def _harmonic_base_surface(
    g: np.ndarray, band: np.ndarray, *, anchor: float = 0.0, lam: float = 1.0
) -> np.ndarray:
    """Harmonic solve for the base surface B: inside the band solve ΔB=0 (anchor=0); outside the band Dirichlet B=g.

    A harmonic function is the unique minimizer of the Dirichlet energy ``Σ|∇B|²`` — the smoothest surface achievable under the
    constraint of "matching the environment ground outside the band", and it satisfies the **maximum principle** (in-band values are strictly
    sandwiched between boundary values; no overshoot/bulge by construction). Junctions need no multi-path average: the harmonic equation
    is solved over the whole band domain of any topology, so merges and forks coordinate naturally. ``anchor>0`` degenerates to
    screened Poisson (``anchor·Σ(B−g)² + λ·Σ|∇B|²``), pulling the band interior back toward the environment ground,
    with smoothing scale ≈ sqrt(λ/anchor).

    The map edge is **zero-flux Neumann** (a missing neighbor does not enter the diagonal) — otherwise it is equivalent to pinning
    B=0 on the graph boundary, and a band that touches the graph boundary sags toward 0. When anchor=0, if some band component has
    no out-of-band neighbor (a pure Neumann component, possible only when the band covers the whole map), the Laplacian
    has a constant null space → pin that component's first column to gf (single-point Dirichlet) so the system is solvable.
    """
    from scipy.ndimage import label as cc_label
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import factorized

    p0, p1 = g.shape
    gf = _fill_nan_nearest(g)
    band = np.asarray(band, dtype=bool)
    if not bool(band.any()):
        return gf
    pts = np.argwhere(band)
    pid = -np.ones((p0, p1), dtype=np.int64)
    pid[band] = np.arange(len(pts))

    # anchor=0 singularity guard: each pure Neumann component with no out-of-band neighbor pins one column to gf
    pinned = np.zeros(len(pts), dtype=bool)
    if anchor == 0.0:
        from scipy.ndimage import binary_dilation

        comp, ncomp = cc_label(band)
        for c in range(1, ncomp + 1):
            in_comp = comp == c
            if not bool((binary_dilation(in_comp) & ~band).any()):
                first = np.argwhere(in_comp)[0]
                pinned[pid[first[0], first[1]]] = True

    rows, cols, vals = [], [], []
    rhs = np.zeros(len(pts), dtype=np.float64)
    for k, (x, y) in enumerate(pts):
        if pinned[k]:
            rows.append(k); cols.append(k); vals.append(1.0)
            rhs[k] = gf[x, y]
            continue
        diag = float(anchor)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < p0 and 0 <= ny < p1):
                continue  # zero-flux Neumann on the graph boundary: a missing neighbor does not enter the diagonal
            diag += lam
            if band[nx, ny] and not pinned[pid[nx, ny]]:
                rows.append(k); cols.append(pid[nx, ny]); vals.append(-lam)
            elif band[nx, ny]:
                rhs[k] += lam * gf[nx, ny]  # pinned neighbor = Dirichlet gf
            else:
                rhs[k] += lam * gf[nx, ny]  # out-of-band Dirichlet boundary contribution
        rows.append(k); cols.append(k); vals.append(diag)
        rhs[k] += float(anchor) * gf[x, y]
    A = coo_matrix((vals, (rows, cols)), shape=(len(pts), len(pts))).tocsc()
    try:
        sol = factorized(A)(rhs)
    except Exception:
        return gf
    if not bool(np.isfinite(sol).all()):
        return gf
    B = gf.copy()
    B[band] = sol
    return B


def _smooth_base_surface(
    g: np.ndarray, paths, band: np.ndarray, *, smooth_win: int = 9
) -> np.ndarray:
    """Base surface B: 1-D smooth the environment ground g along band skeleton paths; junctions covered by several paths take the mean;
    non-skeleton columns inside the band are EDT flat-extended from the nearest skeleton column."""
    from scipy.ndimage import distance_transform_edt, uniform_filter1d

    p0, p1 = g.shape
    acc = np.zeros((p0, p1), dtype=np.float64)
    cnt = np.zeros((p0, p1), dtype=np.int64)
    for path in paths:
        if len(path) < 2:
            continue
        v = np.array([g[x, y] for x, y in path], dtype=np.float64)
        vs = uniform_filter1d(v, size=int(smooth_win), mode="nearest")
        for (x, y), vv in zip(path, vs):
            acc[x, y] += vv
            cnt[x, y] += 1
    B = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    known = cnt > 0
    need = band & ~known
    if bool(need.any()) and bool(known.any()):
        _, inds = distance_transform_edt(~known, return_indices=True)
        B[need] = B[inds[0][need], inds[1][need]]
    return np.where(np.isnan(B), g, B)  # outside the band, fall back to g (unused)


def compose_surface_channel(
    env_coords,
    w_map: np.ndarray,
    *,
    polarity: int,
    depth_stats: dict | None = None,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    clear_thresh: float = 0.5,
    max_dig: float = 4.0,
    plate_h: int = 2,
    smooth_win: int = 9,
    band_thresh: float = 0.5,
    z_lo: int = 0,
    z_hi: int = 63,
    slope_cut: bool = False,
    slope_lambda: float = 1.0,
    bank_h: float = 0.0,
    base_surface: str = "smooth",
    base_anchor: float = 0.0,
    seam_cut: bool = False,
    seam_kappa: float = 16.0,
    seam_delete_w: float = 0.1,
    seam_wmin: float = 0.05,
    fill_down: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Assemble guided surface voxels using height, mask weights and donor provenance."""
    arr = _as_np4(env_coords)
    wm = np.asarray(w_map, dtype=np.float64)
    p0, p1 = wm.shape
    if not (0.0 < clear_thresh <= 1.0):
        raise ValueError("clear_thresh must be in (0, 1]")
    if base_surface not in ("smooth", "harmonic"):
        raise ValueError(f"base_surface must be 'smooth'|'harmonic', got {base_surface!r}")
    g = estimate_ground_map(arr, (p0, p1), ground_pct=ground_pct, smooth_k=smooth_k)
    band = wm > float(band_thresh)
    if base_surface == "harmonic":
        B = _harmonic_base_surface(g, band, anchor=base_anchor)
    else:
        paths = band_paths(band)
        B = _smooth_base_surface(g, paths, band, smooth_win=smooth_win)
    S = wm * B + (1.0 - wm) * g  # shoulder feather: w→0 returns to the environment terrain

    # Concept offset (measured donor statistics; fall back to the rule when missing)
    ds = depth_stats or {}
    delta = float(np.clip(abs(float(ds.get("bot_dev_p10", -1.0))), 1.0, max_dig))
    thick = float(ds.get("fill_thick_median", delta))

    top_col = np.full((p0, p1), -np.inf, dtype=np.float64)
    if arr.shape[0] > 0:
        np.maximum.at(
            top_col,
            (np.clip(arr[:, 1], 0, p0 - 1), np.clip(arr[:, 2], 0, p1 - 1)),
            arr[:, 3].astype(np.float64),
        )

    # Environment cut: keep z ≤ cut; the band core is cut to the concept surface (concave = B−δ, ground-hugging = B),
    # and outside the band everything is kept. Concave must be cut to the water surface rather than B — otherwise the water column is covered by crust.
    top_safe = np.nan_to_num(top_col, nan=np.inf)
    seam_L = None
    if polarity < 0 and seam_cut:
        if slope_cut:
            raise ValueError("seam_cut and slope_cut are mutually exclusive (pick one shoulder strategy)")
        # Graph-cut shoulder: per-column binary ownership (cut to the concept surface + place vs keep the environment), max-flow
        # globally optimal. The seam automatically follows the "ground ≈ concept surface" contour (natural shoreline) and skirts tall columns
        # — the exposed-crust band that the (1−w) taper leaves on the shoulder (the root cause of white rings) is eliminated by construction:
        # L=1 columns are cut to the water surface (the exposed face is water), L=0 columns are not cut at all (no new surface).
        surf_grid = S - wm * delta
        bed_grid = surf_grid - wm * thick
        gf = _fill_nan_nearest(g)
        env_surf = np.where(np.isfinite(top_col), top_col, gf)
        from core.topo_seamcut import seam_cut_labels as _seam_cut_labels

        seam_L, seam_info = _seam_cut_labels(
            wm, surf_grid, bed_grid, env_surf, gf,
            core_thresh=float(band_thresh), kappa=float(seam_kappa),
            delete_w=float(seam_delete_w),
        )
        # Suppress sub-resolution shoreline debris: a marginal column with w < seam_wmin, even if graph-cut labels it 1,
        # has a designed water depth w·δ of only a few hundredths of a voxel — placing it only produces debris disconnected from the main water body

        # Cutting without water cover exposes the underlying surface.
        # Such columns fall back entirely to the environment (neither cut nor place) — the shoreline reading is still dominated by the graph cut.
        seam_L = seam_L & (wm >= float(seam_wmin))
        cut = np.where(seam_L, np.minimum(surf_grid, top_safe), top_safe)
    elif polarity < 0 and slope_cut:
        # Lipschitz slope limit: seed from the band-core concept surface B−δ and climb along 4-neighbors at slope λ as a
        # conical lower envelope, then cap by the original column top (where the envelope ≥ top_col, do not cut — strictly unchanged
        # outside the band). The seed must be the band core, not the concept region: an S−wδ seed would fell every tall shoulder column (trees)
        # down near the ground and the wound would be wider.
        # Clamp the band-core cut to the placement surface S−wδ so the water column is not covered by crust.
        surf = B - delta
        cone_seed = np.full((p0, p1), np.inf)
        cone_seed[band] = surf[band]
        cut = cone_envelope(cone_seed, slope_lambda)
        cut = np.minimum(cut, top_safe)
        cut[band] = np.minimum(cut[band], (S - wm * delta)[band])
    else:
        surf_base = B if polarity >= 0 else B - delta
        # Empty columns have top = -inf. At full coverage there is no
        # environment to cut, so retain the no-cut value without 0 * -inf.
        env_term = np.multiply(1.0 - wm, top_col, out=np.full_like(top_col, np.nan),
                               where=(wm != 1.0) | np.isfinite(top_col))
        cut = np.nan_to_num(wm * surf_base + env_term, nan=np.inf)
        if polarity >= 0:
            # Ground-hugging: do not cut the shoulder (w<clear_thresh) — keep the environment voxel for voxel
            # (placement also happens only in the band core; see below; cut and place share the clear_thresh threshold).
            cut = np.where(wm >= float(clear_thresh), cut, top_safe)
        elif float(bank_h) > 0.0:
            # Concave bank-edge flush: cap the cut line at surf+bank_h (a tall column exposes only a shallow-water
            # stump; exposed crust is covered by strongly emitting water voxels — the bank_h docstring mechanism).
            # Acts only on in-band (w>0) columns: outside the band surf_grid=g, and min would wrongly cut legal terrain taller than
            # g+bank_h (guarded by the unit test test_bank_trim_offband_intact).
            surf_grid = S - wm * delta
            trim = np.minimum(cut, surf_grid + float(bank_h))
            cut = np.where(wm > float(W_EPS), trim, cut)
    keep_env = np.ones(arr.shape[0], dtype=bool)
    if arr.shape[0] > 0:
        ex = np.clip(arr[:, 1], 0, p0 - 1)
        ey = np.clip(arr[:, 2], 0, p1 - 1)
        keep_env = arr[:, 3].astype(np.float64) <= cut[ex, ey]

    # Highest remaining environment point of each column. Only if it is below the trough bottom is the gap between the two
    # a support void that needs bridging; with no support below, do not build a thick wall down to the bottom of the world.
    kept_max = np.full((p0, p1), -np.inf, dtype=np.float64)
    if arr.shape[0] > 0 and bool(keep_env.any()):
        np.maximum.at(
            kept_max, (ex[keep_env], ey[keep_env]),
            arr[keep_env, 3].astype(np.float64),
        )

    # Place concept voxels: a ground-hugging slab is pasted only on the band core (w ≥ clear_thresh, the same
    # definition as the shoulder cut — the fix for a road plate that over-covered the shoulder); concave keeps W_EPS (tapered bank slope).
    prov = np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
    add: list[tuple[int, int, int]] = []
    add_concept: list[bool] = []  # register underfill support (False) separately from the concept body (True)
    if polarity >= 0:
        cols = np.argwhere(wm >= float(clear_thresh))
    elif seam_L is not None:
        cols = np.argwhere(seam_L)  # graph-cut shoulder: place only columns labeled 1
    else:
        cols = np.argwhere(wm > float(W_EPS))
    for x, y in cols:
        w = float(wm[x, y])
        s_eff = S[x, y]
        if polarity < 0:
            surf = s_eff - w * delta
            bed = surf - w * thick
            lo, hi = int(np.floor(bed)), int(np.floor(surf))
            if float(bank_h) > 0.0:
                c = float(cut[x, y])
                if np.isfinite(c):
                    hi = max(hi, min(int(np.floor(c)), z_hi))
            # Bridge the gap only when there is a void between the highest remaining environment point below and the trough bottom.
            # Support bottom = kept_max+1, directly 6-adjacent to the existing environment face; if there is nothing below,
            # do not extend. z_lo is only a numeric bound, no longer a geometric support target.
            lo_concept = lo  # bottom of the concept layer (before backfill): [lo_concept, hi] is the concept body
            if fill_down and np.isfinite(kept_max[x, y]) and kept_max[x, y] < lo:
                lo = int(kept_max[x, y]) + 1
        else:
            lo, hi = int(np.floor(s_eff)), int(np.floor(s_eff)) + int(plate_h) - 1
            lo_concept = lo
        lo = max(lo, z_lo)
        hi = min(hi, z_hi)
        for z in range(lo, hi + 1):
            add.append((0, int(x), int(y), z))
            # The underfill span [lo, lo_concept) is only geometric support against floating, not the concept body:
            # do not mark provenance (= environment); appearance gives local rock/soil matrix from the environment condition;
            # concept color belongs only to the actual concept layer, so the support does not become a concept-colored curtain in side view.
            add_concept.append(bool(z >= lo_concept))
    parts = [arr[keep_env]]
    if add:
        a = np.asarray(add, dtype=np.int64)
        ac = np.asarray(add_concept, dtype=bool)
        prov[a[ac, 1], a[ac, 2], a[ac, 3] - z_lo] = 1
        parts.append(a)
    out = np.concatenate(parts, axis=0)
    key = (out[:, 1] * p1 + out[:, 2]) * (z_hi - z_lo + 1) + (out[:, 3] - z_lo)
    uniq = np.unique(key)
    res = np.zeros((uniq.shape[0], 4), dtype=np.int64)
    res[:, 1] = uniq // ((z_hi - z_lo + 1) * p1)
    res[:, 2] = (uniq // (z_hi - z_lo + 1)) % p1
    res[:, 3] = uniq % (z_hi - z_lo + 1) + z_lo
    stats = {
        "delta": delta,
        "thick": thick,
        "n_concept_cols": int(len(cols)),
        "n_env_dropped": int((~keep_env).sum()),
        "cut_grid": cut,
    }
    if seam_L is not None:
        stats["seam"] = seam_info
    # H0 barcode (direction C, measurement only): persistent homology of the band-domain surface — a large merge height = the location
    # and scale of a broken band, used by the quality gate and A/B comparison.
    from core.topo_persistence import surface_h0_barcode

    bc = surface_h0_barcode(S, band)
    stats["surface_h0"] = {
        "n_components": bc["n_components"],
        "summary": bc["summary"],
        "top_gaps": bc["merges"][:5],
    }
    return res, prov, stats
