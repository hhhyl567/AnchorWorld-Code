"""
Pipeline layer: run SynCity boundary cuts on the whole tile set and write ``cuts.json`` for
``blend_wrapper`` to consume.

Design
----
Each tile directory (``<out_dir>/<x>,<y>/mesh.ply``) gets one ``cuts.json``:
```
{
    "rgb_cut":          {"min_x", "max_x", "min_y", "max_y"},
    "z_preserving_cut": {"min_x", "max_x", "min_y", "max_y"},
    "avg_z":            float
}
```
Then ``<out_dir>/cuts_index.json`` indexes ``[(x,y) -> path]``.

This layer is **pure numpy** and does not depend on CUDA / trellis / Blender — synthetic PLYs from dry-run
and real gaussian mesh.ply files both work.

Alignment with upstream SynCity
--------------------
SynCity uses Blender to write ``tile_info.json``; ``rotation / scale_factor /
translation / plane_cos / plane_nos`` are extracted by the Blender script. We only care about
the **geometric cut** fields (rgb_cut / z_preserving_cut / avg_z). Those three fields
are consumed directly in ``blend_gaussians.load_gaussian_from_tile`` — after the port they
connect straight through.

CLI
---
```
python -m pipeline.tile_boundary --out outputs/3x3_images
```
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from plyfile import PlyData

from core import _env  # noqa: F401
from core.tile_cutting import apply_cuts, find_cuts_from_vertex


def compute_cuts_for_tile(
    ply_path: str,
    num_bins: int = 128,
    rgb_threshold: float = 0.5,
    z_threshold: float = 0.05,
) -> dict[str, Any]:
    """Read one tile ``mesh.ply`` and return a SynCity-compatible cuts dict."""
    ply = PlyData.read(ply_path)
    v = ply["vertex"].data
    return find_cuts_from_vertex(
        v, num_bins=num_bins,
        rgb_threshold=rgb_threshold, z_threshold=z_threshold,
    )


def write_cuts(cuts: dict[str, Any], out_path: str) -> None:
    """Write ``cuts`` to ``out_path`` (JSON, floats kept to 6 decimal places)."""
    def _rec(o):
        if isinstance(o, dict):
            return {k: _rec(v) for k, v in o.items()}
        if isinstance(o, (int, float, np.floating)):
            return round(float(o), 6)
        return o

    with open(out_path, "w") as f:
        json.dump(_rec(cuts), f, indent=2)


def run(
    out_dir: str,
    grid_shape: tuple[int, int],
    num_bins: int = 128,
    rgb_threshold: float = 0.5,
    z_threshold: float = 0.05,
    apply_inplace: bool = False,
) -> dict[str, Any]:
    """Run find_cuts on every tile in the grid and write ``<tile>/cuts.json``.

    Args:
        out_dir: directory containing ``<x>,<y>/mesh.ply``
        grid_shape: (W, H)
        num_bins: bin resolution
        rgb_threshold: bin mean-color distance / max_dist threshold
        z_threshold: how far a bin max_z may rise above the clean boundary
        apply_inplace: if True, besides writing cuts.json, also replace ``mesh.ply`` in place
            with the cropped ``apply_cuts(v, cuts)`` result and back up the original to
            ``mesh.uncut.ply``. Default False (write cuts only; blend_wrapper does the
            deferred crop).

    Returns:
        ``{"tiles": [{"x", "y", "cuts_path", "cuts", "elapsed_s"}, ...],
           "elapsed_s": float}``
    """
    W, H = grid_shape
    out_dir_p = Path(out_dir)
    tiles = []
    t0 = time.perf_counter()
    for y in range(H):
        for x in range(W):
            tile_dir = out_dir_p / f"{x},{y}"
            ply = tile_dir / "mesh.ply"
            if not ply.exists():
                raise FileNotFoundError(f"missing tile ply: {ply}")
            ts = time.perf_counter()
            cuts = compute_cuts_for_tile(
                str(ply), num_bins=num_bins,
                rgb_threshold=rgb_threshold, z_threshold=z_threshold,
            )
            cuts_path = tile_dir / "cuts.json"
            write_cuts(cuts, str(cuts_path))
            if apply_inplace:
                backup = tile_dir / "mesh.uncut.ply"
                if not backup.exists():
                    os.rename(str(ply), str(backup))
                data = PlyData.read(str(backup))
                v = data["vertex"].data
                v_cut = apply_cuts(v, cuts)
                from plyfile import PlyElement

                PlyData([PlyElement.describe(v_cut, "vertex")], text=False).write(str(ply))
            tiles.append({
                "x": x, "y": y,
                "cuts_path": str(cuts_path),
                "cuts": cuts,
                "elapsed_s": time.perf_counter() - ts,
                "in_count": int(PlyData.read(str(ply))["vertex"].data.shape[0]),
            })

    idx_path = out_dir_p / "cuts_index.json"
    with open(idx_path, "w") as f:
        json.dump({
            "grid": [W, H],
            "num_bins": num_bins,
            "rgb_threshold": rgb_threshold,
            "z_threshold": z_threshold,
            "apply_inplace": apply_inplace,
            "tiles": [{
                "x": t["x"], "y": t["y"],
                "cuts_path": t["cuts_path"],
                "elapsed_s": round(t["elapsed_s"], 3),
                "in_count": t["in_count"],
            } for t in tiles],
        }, f, indent=2)

    return {
        "tiles": tiles,
        "elapsed_s": time.perf_counter() - t0,
    }


def _detect_grid_shape(out_dir: str) -> tuple[int, int]:
    """Infer (W, H) from ``<x>,<y>`` directory names."""
    p = Path(out_dir)
    xs, ys = set(), set()
    for sub in p.iterdir():
        if sub.is_dir() and "," in sub.name:
            try:
                x, y = sub.name.split(",")
                xs.add(int(x))
                ys.add(int(y))
            except ValueError:
                continue
    if not xs or not ys:
        raise RuntimeError(f"no <x>,<y> tile directory found: {out_dir}")
    return (max(xs) + 1, max(ys) + 1)


def main(
    out: str,
    grid: str | None = None,
    num_bins: int = 128,
    rgb_threshold: float = 0.5,
    z_threshold: float = 0.05,
    apply_inplace: bool = False,
) -> None:
    if grid is None:
        W, H = _detect_grid_shape(out)
    else:
        parts = grid.replace("x", ",").split(",")
        W, H = int(parts[0]), int(parts[1])
    result = run(out, (W, H), num_bins=num_bins,
                 rgb_threshold=rgb_threshold, z_threshold=z_threshold,
                 apply_inplace=apply_inplace)
    print(f"[tile_boundary] processed {len(result['tiles'])} tiles in {result['elapsed_s']:.2f}s")
    for t in result["tiles"]:
        c = t["cuts"]
        print(f"  ({t['x']},{t['y']}) avg_z={c['avg_z']:.3f} "
              f"rgb_x=[{c['rgb_cut']['min_x']:.3f},{c['rgb_cut']['max_x']:.3f}] "
              f"z_x=[{c['z_preserving_cut']['min_x']:.3f},{c['z_preserving_cut']['max_x']:.3f}]")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
