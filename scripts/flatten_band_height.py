"""Level a low, continuous surface such as a flower bed along a cross-tile guide."""

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.ndimage import generic_filter


def surface_mask(height, opaque, weights, vx, vy, shape, radius=8, margin=0.006):
    """Keep the surrounding landscape and trim peaks relative to local surface height."""
    indices = np.flatnonzero((weights >= 0.6) & opaque)
    cols = np.ravel_multi_index((vx[indices], vy[indices]), shape)
    order = np.argsort(cols, kind="stable")
    unique, starts, counts = np.unique(cols[order], return_index=True, return_counts=True)
    levels = np.full(shape, np.nan)
    for col, start, count in zip(unique, starts, counts):
        if count >= 4:
            levels.flat[col] = np.percentile(height[indices[order[start:start + count]]], 85)
    if np.isnan(levels).all():
        return np.ones(len(height), dtype=bool)

    def local_level(values):
        valid = values[~np.isnan(values)]
        return np.median(valid) if len(valid) else np.nan

    smooth = generic_filter(levels, local_level, size=2 * radius + 1, mode="constant", cval=np.nan)
    smooth[np.isnan(smooth)] = np.nanmedian(levels)
    return (weights < 0.4) | (height <= smooth[vx, vy] + margin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--ply", default="gaussians_scene_harm.ply")
    parser.add_argument("--out", default="gaussians_scene_flat.ply")
    args = parser.parse_args()
    from scripts.render_tile_previews import resolve_world_y_up
    from scripts.repair_band_ring import derive_grid
    from scripts.solidify_band_surface import band_coordinates

    cfg = json.loads((args.run / "config.json").read_text())
    path = str(args.run / args.ply)
    vertices = PlyData.read(path)["vertex"].data
    xyz = np.column_stack([vertices[axis] for axis in "xyz"]).astype(np.float64)
    grid = derive_grid(args.run, cfg, xyz)
    vx, vy, weights = band_coordinates(xyz, grid, cfg["filaments"])
    height = xyz[:, 1] if resolve_world_y_up(path) else -xyz[:, 1]
    keep = surface_mask(height, vertices["opacity"] > 0, weights, vx, vy, (grid["W"], grid["H"]))
    PlyData([PlyElement.describe(vertices[keep], "vertex")], text=False).write(str(args.run / args.out))
    print(f"Saved {keep.sum()} of {len(keep)} points to {args.run / args.out}")


if __name__ == "__main__":
    main()
