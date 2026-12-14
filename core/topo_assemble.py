"""Shape-library harvest + curve assembly (v9 plan A): the model only supplies the shape library; layout is guaranteed by construction.

Sampling has been shown not to guarantee continuity (SMC/lookahead/cond_mix/SDEdit are all negative or saturated).
This module replaces sampled layout with construction: harvest continuous grown segments from the concept donor world
(centerline polyline + per-column relative-height profile), and rigidly align each library segment station-by-station
along every edge of the map-band skeleton (2D rotation + translation, height conserved), take the overlapping union,
and close gaps between segments / at junctions with a morphological closing. All pure geometry,
no class special case (raise/concave is handled symmetrically by the compose-side group polarity mechanism — assembly only
carries voxel profiles of height relative to the ground, and is sign-agnostic).

Coordinate convention matches ``topo_compose``: coords [N,4] (batch, x, y, z).
"""

from __future__ import annotations

import numpy as np

from .topo_compose import band_paths, estimate_ground_map, grown_column_grid


def _polyline_len(path: np.ndarray) -> float:
    if len(path) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _tangents(path: np.ndarray) -> np.ndarray:
    """Central-difference tangent angle (radians); endpoints use forward/backward difference."""
    p = np.asarray(path, dtype=np.float64)
    n = len(p)
    if n < 2:
        return np.zeros(n)
    d = np.zeros_like(p)
    d[1:-1] = p[2:] - p[:-2]
    d[0] = p[1] - p[0]
    d[-1] = p[-1] - p[-2]
    return np.arctan2(d[:, 1], d[:, 0])


def resample_polyline(path: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Resample a polyline by arc length. Returns (points [M,2], arc-length positions s [M])."""
    p = np.asarray(path, dtype=np.float64)
    if len(p) < 2:
        return p.copy(), np.zeros(len(p))
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total <= 0:
        return p[:1].copy(), np.zeros(1)
    n = max(2, int(np.ceil(total / step)) + 1)
    si = np.linspace(0.0, total, n)
    pts = np.stack(
        [np.interp(si, s, p[:, 0]), np.interp(si, s, p[:, 1])], axis=-1
    )
    return pts, si


class Segment:
    """A harvested shape-library segment: centerline polyline + per-column voxel profile relative to the ground."""

    def __init__(self, path, cols, length):
        self.path = path            # [L,2] float centerline (donor world coordinates)
        self.cols = cols            # dict (x,y) -> np.ndarray z_rel (relative to that column's ground)
        self.length = length        # centerline arc length (voxels)

    @property
    def n_cols(self):
        return len(self.cols)


def harvest_segments(
    coords,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    min_growth: float = 4.0,
    min_cols: int = 8,
) -> list[Segment]:
    """Harvest continuous grown segments from the concept world (8-connected component → longest skeleton path as centerline).

    A segment's column profile stores voxel height **relative to that column's ground** (p15 smoothed baseline); assembly adds it
    back onto the target baseline — height is conserved, matching compose's alignment semantics.
    """
    from scipy.ndimage import label as _label

    arr = np.asarray(coords, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"coords shape {arr.shape} expected [N,4]")
    grown = grown_column_grid(
        arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k,
        min_growth=min_growth,
    )
    g = estimate_ground_map(arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k)
    lab, n = _label(grown, structure=np.ones((3, 3), dtype=int))
    # Per-column voxel set relative to the ground
    col_zrel: dict[tuple[int, int], list[int]] = {}
    for x, y, z in zip(arr[:, 1], arr[:, 2], arr[:, 3]):
        if grown[x, y]:
            col_zrel.setdefault((int(x), int(y)), []).append(int(z) - int(round(g[x, y])))

    segs: list[Segment] = []
    for ci in range(1, n + 1):
        comp = lab == ci
        ncols = int(comp.sum())
        if ncols < int(min_cols):
            continue
        paths = band_paths(comp)
        if not paths:  # degenerate component (skeletonize empty): treat the whole column run as a loose segment (station = nearest point)
            pa = np.argwhere(comp).astype(np.float64)
            cols = {}
            for x, y in np.argwhere(comp):
                xy = np.array([x, y], dtype=np.float64)
                i = int(np.argmin(((pa - xy) ** 2).sum(axis=1)))
                key = (int(x), int(y))
                cols[key] = (float(i), xy - pa[i], np.asarray(sorted(col_zrel[key])))
            segs.append(Segment(pa, cols, float(ncols)))
            continue
        path = max(paths, key=len)
        pa = np.asarray(path, dtype=np.float64)
        cols = {}
        # Attach each column to the nearest centerline station
        P = pa  # [L,2]
        for x, y in np.argwhere(comp):
            xy = np.array([x, y], dtype=np.float64)
            d2 = ((P - xy) ** 2).sum(axis=1)
            i = int(np.argmin(d2))
            key = (int(x), int(y))
            cols[key] = (
                float(i),                      # station (centerline index)
                xy - P[i],                     # lateral offset vector
                np.asarray(sorted(col_zrel[key])),  # voxel height relative to the ground
            )
        segs.append(Segment(pa, cols, _polyline_len(pa)))
    return segs


def assemble_band(
    edges: list[list[tuple[int, int]]],
    library: list[Segment],
    *,
    z_ref: int = 26,
    step: float = 1.0,
    seed: int = 0,
    grid_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Assemble library segments along skeleton edges → concept-world coords [M,4] (z = z_ref + relative height).

    Per edge: prefer a segment whose intrinsic length ≥ the edge length (the one with the least waste); if none is long enough, splice several
    (union of overlapping stations). Rigid alignment per station: 2D rotation of segment tangent → edge tangent, plus translation.
    """
    if not library:
        raise ValueError("library is empty")
    rng = np.random.default_rng(seed)  # reserved (the current choice is deterministic)
    del rng
    out: dict[tuple[int, int], set[int]] = {}

    for edge in edges:
        ea = np.asarray(edge, dtype=np.float64)
        L = _polyline_len(ea)
        if L < 1e-6:
            continue
        epts, es = resample_polyline(ea, step=step)
        et = _tangents(epts)
        # Pick a segment: the shortest that covers the edge length; otherwise splice the longest
        spliced: list[tuple[Segment, float]] = []  # (seg, arc-length start of the edge span this segment covers)
        remaining = L
        s_cursor = 0.0
        lib_sorted = sorted(library, key=lambda s: s.length)
        while remaining > 1e-6:
            long_enough = [s for s in lib_sorted if s.length >= remaining]
            if long_enough:
                seg = long_enough[0]
                spliced.append((seg, s_cursor))
                break
            seg = max(library, key=lambda s: s.length)
            spliced.append((seg, s_cursor))
            s_cursor += seg.length
            remaining = L - s_cursor
        for seg, s0 in spliced:
            sp = np.asarray(seg.path, dtype=np.float64)
            st = _tangents(sp)
            for (x, y), (si, off, zrel) in seg.cols.items():
                i = int(round(si))
                i = min(max(i, 0), len(sp) - 1)
                # Arc length inside the segment → target arc length on the edge
                s_seg = np.linalg.norm(np.diff(sp, axis=0), axis=1).cumsum()
                s_at = float(s_seg[i - 1]) if i > 0 else 0.0
                s_edge = s0 + s_at
                if s_edge > es[-1] + 1e-6:
                    continue
                # Target point on the edge: linear interpolation
                k = int(np.searchsorted(es, s_edge, side="right")) - 1
                k = min(max(k, 0), len(es) - 2)
                frac = (s_edge - es[k]) / max(es[k + 1] - es[k], 1e-9)
                target = epts[k] * (1 - frac) + epts[k + 1] * frac
                dtheta = et[k] - st[i]
                c, sn = np.cos(dtheta), np.sin(dtheta)
                rot = np.array([[c, -sn], [sn, c]]) @ off
                col = (int(round(target[0] + rot[0])), int(round(target[1] + rot[1])))
                if grid_shape is not None and not (
                    0 <= col[0] < grid_shape[0] and 0 <= col[1] < grid_shape[1]
                ):
                    continue  # drop if rotation lands out of bounds
                out.setdefault(col, set()).update(int(z_ref + z) for z in zrel)

    coords = np.zeros((sum(len(v) for v in out.values()), 4), dtype=np.int64)
    i = 0
    for (x, y), zs in out.items():
        for z in sorted(zs):
            coords[i] = (0, x, y, z)
            i += 1
    return coords


def close_planar_gaps(
    coords: np.ndarray,
    band_mask: np.ndarray,
    *,
    iterations: int = 1,
    z_ref: int = 26,
    fill_within_band: bool = False,
    default_height: int = 8,
) -> np.ndarray:
    """Close gaps between segments / at junctions: morphological closing of the grown planar mask; new columns fill [z_ref, neighbor median column top].

    Fill only inside the band (where band_mask=True); pure geometric closing. When ``fill_within_band=True``,
    also fill every unoccupied in-band column up to the neighbor median column top (harvested segments are only skeleton-wide, and band-width
    coverage depends on this). Isolated columns use ``z_ref + default_height``.
    """
    from scipy.ndimage import binary_closing, label as _label

    arr = np.asarray(coords, dtype=np.int64)
    X, Y = band_mask.shape
    occ = np.zeros((X, Y), dtype=bool)
    if arr.shape[0]:
        occ[arr[:, 1], arr[:, 2]] = True
    closed = binary_closing(occ, structure=np.ones((3, 3)), iterations=int(iterations))
    new_cols = closed & ~occ & band_mask
    if fill_within_band:
        new_cols = (closed & ~occ & band_mask) | (~closed & band_mask)
    if not bool(new_cols.any()):
        return arr
    # Neighbor median column top
    top = np.full((X, Y), np.nan)
    if arr.shape[0]:
        np.maximum.at(top, (arr[:, 1], arr[:, 2]), arr[:, 3])
        top[np.isfinite(top) == False] = np.nan
    add = []
    for x, y in np.argwhere(new_cols):
        nb = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < X and 0 <= ny < Y and np.isfinite(top[nx, ny]):
                    nb.append(top[nx, ny])
        t = int(round(float(np.median(nb)))) if nb else z_ref + int(default_height)
        add.extend([(0, x, y, z) for z in range(z_ref, t + 1)])
    if not add:
        return arr
    return np.concatenate([arr, np.asarray(add, dtype=np.int64)], axis=0)


def segment_top_jitter(seg: Segment) -> float:
    """Median column-top jump (relative to ground) between adjacent stations on a segment centerline — the broken-segment criterion.

    Depends only on segment geometry statistics (no class branch): a continuous wall has similar neighboring column heights; a rubble segment zigzags.
    """
    # station → column top (max z_rel relative to ground; if several columns share a station, take the lateral maximum)
    by_station: dict[int, float] = {}
    for _col, (si, _off, zrel) in seg.cols.items():
        if len(zrel) == 0:
            continue
        i = int(round(si))
        by_station[i] = max(by_station.get(i, -1e9), float(zrel.max()))
    keys = sorted(by_station)
    if len(keys) < 3:
        return 0.0
    tops = np.array([by_station[k] for k in keys])
    return float(np.median(np.abs(np.diff(tops))))
