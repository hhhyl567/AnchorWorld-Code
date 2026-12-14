"""Merge translated tiles, optionally cropping overlap with SynCity cuts or feathering shared edges. The external merger supports additional stitching modes."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from core import _env  # noqa: F401
from core.tile_cutting import apply_cuts, find_cuts_from_vertex


# World-space span of one tile (physical size of one grid cell). Matches SynCity = 1.0
TILE_SPAN_XZ = 1.0

# Default edge_fade strength. **If you change these two numbers, also update the fade_frac constant
# in tests/test_blend_wrapper_edge_fade.py** (the unit test picks boundary samples at 0.08). Since , override them in config
# via `blend.edge_fade_frac / blend.edge_fade_logit`; no code edit required.
DEFAULT_EDGE_FADE_FRAC = 0.08
DEFAULT_EDGE_FADE_LOGIT = 2.5


def _edge_fade_opacity(v: np.ndarray, tile_span: float,
                        fade_frac: float = DEFAULT_EDGE_FADE_FRAC,
                        fade_logit: float = DEFAULT_EDGE_FADE_LOGIT,
                        neighbors: tuple[bool, bool, bool, bool] = (True, True, True, True),
                       ) -> np.ndarray:
    """Feather opacity along tile edges that face a neighboring tile. Preserve the outer scene perimeter."""
    half = tile_span / 2.0
    fade_band = max(fade_frac * tile_span, 1e-6)
    pos_x, neg_x, pos_z, neg_z = neighbors
    # Projected distance from each side to that edge. No neighbor -> +inf, which means no feathering.
    inf = np.full_like(v["x"], np.inf, dtype=np.float32)
    dist_pos_x = (half - v["x"]).astype(np.float32) if pos_x else inf   # distance from the +x side to the +x edge
    dist_neg_x = (v["x"] + half).astype(np.float32) if neg_x else inf   # -x side
    dist_pos_z = (half - v["z"]).astype(np.float32) if pos_z else inf
    dist_neg_z = (v["z"] + half).astype(np.float32) if neg_z else inf
    # Distance to the nearest **neighbor edge**
    edge_dist = np.minimum(np.minimum(dist_pos_x, dist_neg_x),
                            np.minimum(dist_pos_z, dist_neg_z))
    w = np.clip(edge_dist / fade_band, 0.0, 1.0)
    v = v.copy()
    v["opacity"] = v["opacity"] - (1.0 - w).astype(v["opacity"].dtype) * fade_logit
    return v


def _translate_ply(ply_path: str, tx: float, tz: float,
                    edge_fade: bool = False, tile_span: float = TILE_SPAN_XZ,
                    neighbors: tuple[bool, bool, bool, bool] = (True, True, True, True),
                    fade_frac: float = DEFAULT_EDGE_FADE_FRAC,
                    fade_logit: float = DEFAULT_EDGE_FADE_LOGIT,
                    syncity_cuts: dict | None = None,
                    ):
    """Load a .ply and translate the x and z components of xyz(x,y,z). Return PlyElement data.

    Note: SynCity translates by (x-cx, y-cy, 0) — we translate to (tx, y_orig, tz).
    TRELLIS Gaussians are Y-up, so the horizontal plane is XZ; tx/tz are the x/z offsets.

    If edge_fade=True, feather opacity **before** translation (x/z are still tile-local).
    `neighbors` = (pos_x, neg_x, pos_z, neg_z); feather only neighbor-facing edges.
    `fade_frac`/`fade_logit`: see `_edge_fade_opacity`. Overridable from config .

    If ``syncity_cuts`` is given, **before translation and before edge_fade**,
    apply a SynCity-compatible z-preserving crop and drop redundant Gaussians on the tile edge.
    edge_fade then runs on the cropped points; the two paths can be combined.
    """
    from plyfile import PlyData

    ply = PlyData.read(ply_path)
    v = ply["vertex"].data.copy()  # structured array
    if syncity_cuts is not None:
        v = apply_cuts(v, syncity_cuts)
    if edge_fade:
        v = _edge_fade_opacity(v, tile_span=tile_span, neighbors=neighbors,
                                fade_frac=fade_frac, fade_logit=fade_logit)
    v["x"] = v["x"] + tx
    v["z"] = v["z"] + tz
    return ply, v


def _concat_ply(tile_paths: list[dict], out_path: str,
                 edge_fade: bool = False, tile_span: float = TILE_SPAN_XZ,
                 fade_frac: float = DEFAULT_EDGE_FADE_FRAC,
                 fade_logit: float = DEFAULT_EDGE_FADE_LOGIT,
                 syncity_cuts_map: dict | None = None,
                 ) -> None:
    """Translate several tile .ply files, then concat them.

    tile_paths: [{"ply": path, "tx": float, "tz": float,
                  "neighbors": (pos_x, neg_x, pos_z, neg_z)}, ...]

    If ``neighbors`` is omitted, all four edges are treated as having neighbors (backward compatible with old call sites, mostly old unit tests).
    Production `run()` fills the real per-tile neighbor mask.
    ``fade_frac`` / ``fade_logit`` are forwarded from `run()` so the config `blend` section can override them.
    If ``syncity_cuts_map`` is given, it looks like ``{"(x,y)": cuts_dict}``;
    each tile gets a z-preserving crop from cuts before translation.
    """
    from plyfile import PlyData, PlyElement

    arrays = []
    header_source = None
    for t in tile_paths:
        neighbors = t.get("neighbors", (True, True, True, True))
        key = t.get("key")
        cuts = syncity_cuts_map.get(key) if (syncity_cuts_map and key) else None
        ply, v = _translate_ply(t["ply"], t["tx"], t["tz"],
                                edge_fade=edge_fade, tile_span=tile_span,
                                neighbors=neighbors,
                                fade_frac=fade_frac, fade_logit=fade_logit,
                                syncity_cuts=cuts)
        arrays.append(v)
        if header_source is None:
            header_source = ply
    merged = np.concatenate(arrays)
    el = PlyElement.describe(merged, "vertex")
    PlyData([el], text=False).write(out_path)


def run(
    out_dir: str,
    grid_shape: tuple[int, int],
    compute_rescaled: bool = True,
    stitch_images: bool = False,
    stitch_slats: bool = False,
    gradio_url: str = "http://127.0.0.1:7860",
    prefix: str | None = None,
    tile_span: float = TILE_SPAN_XZ,
    edge_fade: bool = False,
    fade_frac: float = DEFAULT_EDGE_FADE_FRAC,
    fade_logit: float = DEFAULT_EDGE_FADE_LOGIT,
    use_syncity_cuts: bool = False,
    cuts_num_bins: int = 128,
    cuts_rgb_threshold: float = 0.5,
    cuts_z_threshold: float = 0.05,
) -> str:
    """Merge <out_dir>/<x>,<y>/mesh.ply into <out_dir>/gaussians_scene.ply.

    Args:
        out_dir: directory containing <x>,<y>/mesh.ply
        grid_shape: (W, H); must match config `grid: {w, h}`
        compute_rescaled: placeholder on the simple path (used only with SynCity)
        stitch_images: boundary FLUX inpainting (enabled with SynCity; downgraded when `SMW_SYNCITY_STUB=1`)
        stitch_slats: boundary SLAT stitching (enabled with SynCity; downgraded when `SMW_SYNCITY_STUB=1`)
        gradio_url: FLUX server URL
        prefix: SynCity-compatible `--prefix` argument
        tile_span: world scale of one tile (default 1.0)
        edge_fade: if True, feather each tile's boundary opacity before concat.
        fade_frac: feather band width as a fraction of tile_span (default 0.08). 0 -> no feathering.
            Override in config via `blend.edge_fade_frac`.
        fade_logit: opacity-logit reduction at the bottom of the feather band relative to unfeathered points (default 2.5,
            sigmoid(2.0) ≈ 0.88 -> sigmoid(-0.5) ≈ 0.38). Override via config `blend.edge_fade_logit`.
        use_syncity_cuts: If True, before concat run SynCity-compatible
            find_cuts -> apply_cuts (z-preserving crop) on every tile and drop
            redundant Gaussians on the tile edge. Cropped tiles keep a complete top; ground overlap
            disappears. **Recommended path**; no Blender / FLUX, pure numpy. On-disk products:
            ``<tile>/cuts.json`` + ``<out_dir>/cuts_index.json``。
        cuts_num_bins/cuts_rgb_threshold/cuts_z_threshold: forwarded to
            ``core.tile_cutting.find_cuts_from_vertex``。

    Returns:
        absolute path of <out_dir>/gaussians_scene.ply
    """
    out_dir = str(out_dir)
    W, H = grid_shape
    cx = (W - 1) / 2
    cy = (H - 1) / 2

    tile_paths = []
    grid_info = []
    for y in range(H):
        for x in range(W):
            ply = os.path.join(out_dir, f"{x},{y}", "mesh.ply")
            if not os.path.exists(ply):
                raise FileNotFoundError(f"missing tile ply: {ply}")
            tx = (x - cx) * tile_span
            tz = (y - cy) * tile_span
            # Feather only neighbor-facing edges; the scene perimeter stays fully opaque. Seam bug fixed in —
            # (pos_x, neg_x, pos_z, neg_z) = whether this tile has a neighbor on +x / -x / +z / -z.
            neighbors = (x < W - 1, x > 0, y < H - 1, y > 0)
            tile_paths.append({
                "ply": ply, "tx": tx, "tz": tz,
                "neighbors": neighbors, "key": f"{x},{y}",
            })
            grid_info.append({"x": x, "y": y, "tx": tx, "tz": tz,
                              "neighbors": list(neighbors)})

    # Write grid_info.json for debug and as input to the SynCity path
    with open(os.path.join(out_dir, "grid_info.json"), "w") as f:
        json.dump(grid_info, f, indent=2)

    # syncity_cuts path — compute cuts first, then apply them at concat
    syncity_cuts_map: dict[str, dict] | None = None
    if use_syncity_cuts:
        # Deferred import avoids a cycle (pipeline.tile_boundary also imports blend_wrapper constants)
        from pipeline.tile_boundary import run as tile_boundary_run
        tb = tile_boundary_run(
            out_dir=out_dir, grid_shape=(W, H),
            num_bins=cuts_num_bins, rgb_threshold=cuts_rgb_threshold,
            z_threshold=cuts_z_threshold, apply_inplace=False,
        )
        syncity_cuts_map = {f"{t['x']},{t['y']}": t["cuts"] for t in tb["tiles"]}

    if stitch_images or stitch_slats:
        if os.environ.get("SMW_SYNCITY_STUB"):
            # No Blender / no FLUX server: fall back to a pure geometric edge_fade concat.
            # Configs with stitch_images=true still finish, so the stub can test end to end.
            # If use_syncity_cuts=True as well, cuts are still applied (Blender is not required).
            print("[blend_wrapper] SMW_SYNCITY_STUB=1 -> downgrade to edge_fade concat"
                  f"{' + syncity_cuts' if syncity_cuts_map else ''}")
            out_ply = os.path.join(out_dir, "gaussians_scene.ply")
            _concat_ply(tile_paths, out_ply, edge_fade=True, tile_span=tile_span,
                         fade_frac=fade_frac, fade_logit=fade_logit,
                         syncity_cuts_map=syncity_cuts_map)
            return out_ply

        # Delegate to SynCity's full merge_gaussians
        _run_syncity_merge(out_dir, grid_info, compute_rescaled, stitch_images, stitch_slats, gradio_url, prefix)
        # SynCity output is usually <prefix>/gaussians.ply or similar
        out_ply = os.path.join(out_dir, "gaussians_scene.ply")
        return out_ply

    # plain translate + concat (optional edge_fade / syncity_cuts)
    out_ply = os.path.join(out_dir, "gaussians_scene.ply")
    _concat_ply(tile_paths, out_ply, edge_fade=edge_fade, tile_span=tile_span,
                 fade_frac=fade_frac, fade_logit=fade_logit,
                 syncity_cuts_map=syncity_cuts_map)
    return out_ply


def _run_syncity_merge(out_dir: str, grid_info: list[dict], compute_rescaled: bool,
                      stitch_images: bool, stitch_slats: bool, gradio_url: str, prefix: str | None):
    """Delegate to SynCity's full merge_gaussians (Blender tile-height extraction,
    FLUX inpainting, or SLAT stitching).

    Requires Blender 3.6.19 at Base_code/syncity/blender-3.6.19-linux-x64/blender.
    """
    from syncity import blend_gaussians  # type: ignore

    # SynCity expects grid.json (a list); the schema differs slightly
    syncity_grid = [{"x": g["x"], "y": g["y"]} for g in grid_info]
    grid_json = os.path.join(out_dir, "grid.json")
    with open(grid_json, "w") as f:
        json.dump(syncity_grid, f)

    blender_path = os.path.join(
        _env.BASE_CODE, "syncity", "blender-3.6.19-linux-x64", "blender"
    )

    blend_gaussians.merge_gaussians(
        prefix=out_dir,
        compute_rescaled=compute_rescaled,
        stitch_images=stitch_images,
        stitch_slats=stitch_slats,
        gradio_url=gradio_url,
        blender_path=blender_path,
    )
