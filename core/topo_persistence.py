"""Persistent-homology continuity measures — direction C, measurement only, no class specialization.

Two complementary H0 measures:

1. ``surface_h0_barcode``: the **H0 barcode** of the band-domain surface. Nodes = in-band columns, edges =
   4-adjacency, edge weight = |ΔS| (surface height difference of neighboring columns). The merge process of Kruskal's
   minimum spanning tree is exactly the 0-dimensional persistent homology of the **sublevel-set filtration** of that
   edge-weighted graph: every component is born at 0 and dies at the merge height. A large merge height ⇒ only by
   "climbing" a height jump that large can the two sides connect — i.e. the location and scale of a broken band.
   This is a strict topological invariant and does not depend on any class semantics.
2. ``occupancy_components`` + ``component_gap_distances``: 6-connected component count of the concept occupancy
   voxel set, and the minimum Euclidean distance between components (the physical scale of a break).
"""

from __future__ import annotations

import numpy as np


class _DSU:
    __slots__ = ("parent", "rank", "size")

    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.rank = np.zeros(n, dtype=np.int8)
        self.size = np.ones(n, dtype=np.int64)

    def find(self, a: int) -> int:
        p = self.parent
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def surface_h0_barcode(S: np.ndarray, band: np.ndarray) -> dict:
    """H0 barcode of band-domain surface S on the band mask (Kruskal = sublevel-set filtration persistent homology).

    Returns:
        ``merges``: merge-event list ``(height, (x1, y1), (x2, y2))``, in descending
        height; height is that component pair's "death time" = the smallest surface
        jump that must be crossed to connect them. ``n_components``: component count at the end of the
        filtration (t=∞) = the band's own connected-component count. ``summary``: max/p95/median merge height.
    """
    S = np.asarray(S, dtype=np.float64)
    band = np.asarray(band, dtype=bool)
    p0, p1 = S.shape
    pts = np.argwhere(band)
    if len(pts) == 0:
        return {"merges": [], "n_components": 0,
                "summary": {"max": 0.0, "p95": 0.0, "median": 0.0}}
    pid = -np.ones((p0, p1), dtype=np.int64)
    pid[band] = np.arange(len(pts))

    edges = []  # (weight, a, b)
    for k, (x, y) in enumerate(pts):
        for dx, dy in ((1, 0), (0, 1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < p0 and 0 <= ny < p1 and band[nx, ny]:
                edges.append((abs(S[x, y] - S[nx, ny]), k, pid[nx, ny]))
    edges.sort(key=lambda e: e[0])

    dsu = _DSU(len(pts))
    merges = []
    for wt, a, b in edges:
        if dsu.union(a, b):
            pa, pb = pts[a], pts[b]
            merges.append((float(wt), (int(pa[0]), int(pa[1])),
                           (int(pb[0]), int(pb[1]))))
    merges.sort(key=lambda m: -m[0])
    hs = np.array([m[0] for m in merges]) if merges else np.zeros(1)
    n_comp = int(sum(1 for k in range(len(pts)) if dsu.find(k) == k))
    return {
        "merges": merges,
        "n_components": n_comp,
        "summary": {
            "max": float(hs.max()),
            "p95": float(np.percentile(hs, 95)),
            "median": float(np.median(hs)),
        },
    }


def occupancy_components(coords: np.ndarray, *, z_lo: int = 0) -> dict:
    """6-connected components of a voxel set (union-find, hashed neighbor lookup).

    Args:
        coords: ``[N, 4]`` (i, x, y, z) integer voxels.
    Returns:
        ``n_components``, ``sizes`` (aligned with the root order of ``np.unique(comp_id)``),
        ``sizes_desc`` (descending), and the per-voxel component-id array ``comp_id[N]`` (aligned with
        input rows), for the later break-distance computation.
    """
    arr = np.asarray(coords, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 4 or arr.shape[0] == 0:
        return {"n_components": 0, "sizes": np.zeros(0, dtype=np.int64),
                "sizes_desc": np.zeros(0, dtype=np.int64),
                "comp_id": np.zeros(0, dtype=np.int64)}
    # +2 padding: hashes of forward neighbors (y+1 / z+1) must not overflow into the next dimension's bucket
    p1 = int(arr[:, 2].max()) + 2
    zr = int(arr[:, 3].max()) - z_lo + 2
    key = (arr[:, 1] * p1 + arr[:, 2]) * zr + (arr[:, 3] - z_lo)
    index_of = {int(k): i for i, k in enumerate(key)}
    dsu = _DSU(len(arr))
    x, y, z = arr[:, 1], arr[:, 2], arr[:, 3] - z_lo
    for i in range(len(arr)):
        for nk in (
            ((x[i] + 1) * p1 + y[i]) * zr + z[i],
            (x[i] * p1 + (y[i] + 1)) * zr + z[i],
            (x[i] * p1 + y[i]) * zr + z[i] + 1,
        ):
            j = index_of.get(int(nk))
            if j is not None:
                dsu.union(i, j)
    comp_id = np.fromiter((dsu.find(i) for i in range(len(arr))),
                          dtype=np.int64, count=len(arr))
    roots, sizes = np.unique(comp_id, return_counts=True)
    return {"n_components": len(roots),
            "sizes": sizes,                       # aligned with the root order of np.unique(comp_id)
            "sizes_desc": np.sort(sizes)[::-1],
            "comp_id": comp_id}


def component_gap_distances(
    coords: np.ndarray,
    comp_id: np.ndarray,
    sizes: np.ndarray,
    *,
    min_size: int = 8,
    max_pairs: int = 64,
) -> list:
    """Pairwise minimum Euclidean distance of large components (break scale). Returns ``[(dist, rootA, rootB)]``
    in ascending order, at most ``max_pairs`` pairs. ``sizes`` is the root-order-aligned component size
    returned by ``occupancy_components``."""
    from scipy.spatial import cKDTree

    arr = np.asarray(coords, dtype=np.float64)
    roots = np.unique(comp_id)
    big = [r for r, s in zip(roots, sizes) if s >= min_size]
    if len(big) < 2:
        return []
    big = big[: int(np.sqrt(max_pairs * 2)) + 1]
    trees, pts_of = {}, {}
    for r in big:
        p = arr[comp_id == r][:, 1:4]
        pts_of[r] = p
        trees[r] = cKDTree(p)
    out = []
    for ii in range(len(big)):
        for jj in range(ii + 1, len(big)):
            ra, rb = big[ii], big[jj]
            d, idx = trees[ra].query(pts_of[rb], k=1)
            k = int(d.argmin())
            pa = pts_of[ra][int(idx[k])]
            pb = pts_of[rb][k]
            out.append((float(d[k]), int(ra), int(rb),
                        (float(pa[0]), float(pa[1]), float(pa[2])),
                        (float(pb[0]), float(pb[1]), float(pb[2]))))
    out.sort(key=lambda t: t[0])
    return out[:max_pairs]
