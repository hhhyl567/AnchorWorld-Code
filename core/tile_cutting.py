"""Compute RGB and height thresholds for each side of a tile with NumPy. The cut dictionary follows the SynCity blend_gaussians convention."""

from __future__ import annotations

from typing import Any

import numpy as np


# First-order term of TRELLIS Gaussian SH coefficients → sRGB
SH_C0 = 0.28209479177387814


def _sh_to_rgb(f_dc: np.ndarray) -> np.ndarray:
    """SH0 coefficients → linear RGB without gamma correction, clipped to [0,1]."""
    return np.clip(f_dc * SH_C0 + 0.5, 0.0, 1.0)


def _color_distance(c1: np.ndarray, c2: np.ndarray) -> float:
    return float(np.linalg.norm(c1 - c2))


def _bin_edges(values: np.ndarray, num_bins: int) -> np.ndarray:
    return np.linspace(values.min(), values.max(), num_bins + 1, dtype=np.float32)


def _bin_avg_color(values: np.ndarray, rgb: np.ndarray, lo: float, hi: float) -> np.ndarray | None:
    """Return the mean RGB of points in the bin; None if the bin is empty."""
    m = (values >= lo) & (values <= hi)
    if not m.any():
        return None
    return rgb[m].mean(axis=0)


def find_boundary(
    xyz: np.ndarray,
    rgb: np.ndarray,
    axis: str = "x",
    side: str = "min",
    num_bins: int = 128,
    rgb_threshold: float = 0.5,
    z_threshold: float = 0.05,
    clean_tolerance: float = 3.5e-2,
) -> tuple[float | None, float | None, float]:
    """Scan inward along ``axis`` ('x' or 'y') from ``side`` ('min' or 'max') and return:

        (rgb_boundary, z_boundary, max_z_value_of_clean_edge)

    Behavior matches the SynCity original. Coordinate convention:
    - In a SynCity Gaussian, xyz's z is up (y is up in the TRELLIS convention,
      but SynCity is z-up after blender) — here the 3rd xyz component is used directly as height.
    - ``side == 'min'`` scans inward from the lower bound; ``side == 'max'`` scans inward from the upper bound.

    ``rgb_boundary`` / ``z_boundary`` may be None (no clear break on that side).
    The caller then usually falls back to the axis min / max itself (meaning "the whole edge is clean").
    """
    if axis == "x":
        col = 0
    elif axis == "y":
        col = 1
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")

    # Reuse SynCity's valid_mask: skip the bottom 2e-2 of ground points (avoid z jitter)
    z_col = xyz[:, 2]
    valid = z_col > z_col.min() + 2e-2
    xyz_v = xyz[valid]
    rgb_v = rgb[valid]
    if xyz_v.shape[0] == 0:
        return None, None, float(z_col.max())

    values = xyz_v[:, col]
    edges = _bin_edges(values, num_bins)

    # "Clean edge" reference zone: within clean_tolerance of min/max
    if side == "min":
        clean_mask = edges < values.min() + clean_tolerance
        order = range(num_bins)
    else:
        clean_mask = edges > values.max() - clean_tolerance
        order = range(num_bins - 1, -1, -1)

    # Clean-zone max_z reference (used for the z_boundary threshold)
    ref_max_z = -np.inf
    for i in range(num_bins):
        if clean_mask[i]:
            m = (values >= edges[i]) & (values < edges[i + 1])
            if m.any():
                ref_max_z = max(ref_max_z, float(xyz_v[m][:, 2].max()))
    if not np.isfinite(ref_max_z):
        ref_max_z = float(xyz_v[:, 2].max())

    # Clean-zone reference color (mean per bin, then the mean of the reference zone)
    ref_colors = []
    for i in order:
        if clean_mask[i]:
            c = _bin_avg_color(values, rgb_v, float(edges[i]), float(edges[i + 1]))
            if c is not None:
                ref_colors.append(c)
    if not ref_colors:
        # Extremely small tile — fall back to the global mean color
        ref_color = rgb_v.mean(axis=0)
    else:
        ref_color = np.stack(ref_colors).mean(axis=0)

    # First scan: the "max color-deviation distance" over the whole trace is the dynamic-threshold denominator
    all_dists = []
    for i in order:
        c = _bin_avg_color(values, rgb_v, float(edges[i]), float(edges[i + 1]))
        if c is not None:
            all_dists.append(_color_distance(c, ref_color))
    if not all_dists:
        return None, None, ref_max_z
    max_dist = max(all_dists)
    rgb_thresh_abs = max_dist * rgb_threshold

    # Main scan: inward from the edge; lock the boundary at the first rgb / z jump
    rgb_boundary: float | None = None
    z_boundary: float | None = None
    for i in order:
        if clean_mask[i]:
            continue
        lo = float(edges[i])
        hi = float(edges[i + 1])
        m = (values >= lo) & (values <= hi)
        if not m.any():
            continue
        c = _bin_avg_color(values, rgb_v, lo, hi)
        if c is None:
            continue
        # rgb jump
        if rgb_boundary is None and _color_distance(c, ref_color) > rgb_thresh_abs:
            rgb_boundary = lo if side == "min" else hi
            if z_boundary is None:
                z_boundary = rgb_boundary
        # z jump
        bin_max_z = float(xyz_v[m][:, 2].max())
        if z_boundary is None and (bin_max_z - ref_max_z) > z_threshold:
            z_boundary = lo if side == "min" else hi
        if rgb_boundary is not None and z_boundary is not None:
            break

    return rgb_boundary, z_boundary, ref_max_z


def ensure_squareness(min_rgb, max_rgb, min_z, max_z, mode: str = "aggressive"):
    """Square the xy crop windows — SynCity uses aggressive (mutual shrink),
    and falls back to conservative (mutual expand) when that is too small. We expose both modes through one interface.
    """
    min_x_rgb, min_y_rgb = min_rgb
    max_x_rgb, max_y_rgb = max_rgb
    min_x_z, min_y_z = min_z
    max_x_z, max_y_z = max_z

    if mode == "aggressive":
        min_x_rgb, max_x_rgb = max(min_x_rgb, min_y_rgb), min(max_x_rgb, max_y_rgb)
        min_x_z, max_x_z = max(min_x_z, min_y_z), min(max_x_z, max_y_z)
    elif mode == "conservative":
        min_x_rgb, max_x_rgb = min(min_x_rgb, min_y_rgb), max(max_x_rgb, max_y_rgb)
        min_x_z, max_x_z = min(min_x_z, min_y_z), max(max_x_z, max_y_z)
    else:
        raise ValueError(f"mode must be 'aggressive' or 'conservative', got {mode!r}")

    return (
        (min_x_rgb, min_x_rgb),  # both axes same in output (y = x after squaring)
        (max_x_rgb, max_x_rgb),
        (min_x_z, min_x_z),
        (max_x_z, max_x_z),
    )


def find_cuts_from_vertex(v: np.ndarray, num_bins: int = 128,
                          rgb_threshold: float = 0.5,
                          z_threshold: float = 0.05) -> dict[str, Any]:
    """Extract a SynCity-compatible cuts dict from a PLY vertex structured array.

    ``v`` must at least contain fields ``x, y, z, f_dc_0, f_dc_1, f_dc_2``.

    Returns
    ----
    ```
    {
      "rgb_cut":          {"min_x", "max_x", "min_y", "max_y"},
      "z_preserving_cut": {"min_x", "max_x", "min_y", "max_y"},
      "avg_z": float,
    }
    ```
    If any boundary is not detected, fall back to the axis min/max (meaning "that side needs no crop").
    Downstream apply_cuts then always receives a valid window.
    """
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)
    rgb = _sh_to_rgb(f_dc)

    ax_min = {"x": float(xyz[:, 0].min()), "y": float(xyz[:, 1].min())}
    ax_max = {"x": float(xyz[:, 0].max()), "y": float(xyz[:, 1].max())}

    def _default(side: str, axis: str) -> float:
        return ax_min[axis] if side == "min" else ax_max[axis]

    results: dict[str, dict[str, float]] = {"rgb": {}, "z": {}}
    z_refs = []
    for axis in ("x", "y"):
        for side in ("min", "max"):
            rb, zb, ref_max_z = find_boundary(
                xyz, rgb, axis=axis, side=side, num_bins=num_bins,
                rgb_threshold=rgb_threshold, z_threshold=z_threshold,
            )
            results["rgb"][f"{side}_{axis}"] = float(rb) if rb is not None else _default(side, axis)
            results["z"][f"{side}_{axis}"] = float(zb) if zb is not None else _default(side, axis)
            z_refs.append(ref_max_z)

    avg_z = float(np.mean(z_refs))

    return {
        "rgb_cut": {
            "min_x": results["rgb"]["min_x"],
            "max_x": results["rgb"]["max_x"],
            "min_y": results["rgb"]["min_y"],
            "max_y": results["rgb"]["max_y"],
        },
        "z_preserving_cut": {
            "min_x": results["z"]["min_x"],
            "max_x": results["z"]["max_x"],
            "min_y": results["z"]["min_y"],
            "max_y": results["z"]["max_y"],
        },
        "avg_z": avg_z,
    }


def apply_cuts(v: np.ndarray, cuts: dict[str, Any]) -> np.ndarray:
    """Apply the ``find_cuts_from_vertex`` result to the vertex array and return the filtered vertices.

    Equivalent to the combination inside SynCity ``load_gaussian_from_tile``:

        g = g.crop(x_range=(min_x_z, max_x_z), y_range=(min_y_z, max_y_z))
        g = z_preserving_crop(g, x_range=(min_x_rgb, max_x_rgb),
                               y_range=(min_y_rgb, max_y_rgb),
                               z_range=(avg_z, 0.5))

    That is: hard-crop xy by z_preserving_cut first, then keep points outside the rgb_cut window
    **but with z in [avg_z, 0.5]** (the top structure is not dropped).
    """
    zc = cuts["z_preserving_cut"]
    rc = cuts["rgb_cut"]
    avg_z = float(cuts["avg_z"])
    z_hi_keep = 0.5  # top-keep upper bound, matching SynCity

    x = v["x"]
    y = v["y"]
    z = v["z"]

    # Step 1: z_preserving_cut as a hard boundary (g.crop in SynCity)
    hard_mask = (
        (x >= zc["min_x"]) & (x <= zc["max_x"])
        & (y >= zc["min_y"]) & (y <= zc["max_y"])
    )
    # Step 2: rgb_cut tightens xy further, but top structure (z ∈ [avg_z, z_hi_keep]) is kept unconditionally
    rgb_mask = (
        (x >= rc["min_x"]) & (x <= rc["max_x"])
        & (y >= rc["min_y"]) & (y <= rc["max_y"])
    )
    top_keep = (z >= avg_z) & (z <= z_hi_keep)
    final_mask = hard_mask & (rgb_mask | top_keep)
    return v[final_mask].copy()
