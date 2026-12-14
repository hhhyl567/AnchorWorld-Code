#!/usr/bin/env python3
"""Repair gaps around a guided object using projected coverage and nearby surface colors. Save the repaired point cloud separately."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import render_tile_previews as rtp  # noqa: E402
from core.topo_field import skeleton_distance_weights  # noqa: E402
from diff_gaussian_rasterization import (  # noqa: E402
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from scipy.ndimage import (  # noqa: E402
    binary_dilation,
    distance_transform_edt,
    uniform_filter,
)
from scipy.spatial import cKDTree  # noqa: E402


def render_coverage(gs, cam, res):
    device = gs["xyz"].device
    H = W = res
    settings = GaussianRasterizationSettings(
        image_height=H, image_width=W,
        tanfovx=math.tan(cam["fov_x_rad"] * 0.5),
        tanfovy=math.tan(cam["fov_y_rad"] * 0.5),
        kernel_size=0.1,
        subpixel_offset=torch.zeros((H, W, 2), device=device),
        bg=torch.zeros(3, device=device), scale_modifier=1.0,
        viewmatrix=cam["world_view_transform"].to(device),
        projmatrix=cam["full_proj_transform"].to(device),
        sh_degree=0, campos=cam["camera_center"].to(device),
        prefiltered=False, debug=False)
    r = GaussianRasterizer(raster_settings=settings)
    n = gs["xyz"].shape[0]
    with torch.no_grad():
        img, _ = r(means3D=gs["xyz"], means2D=torch.zeros_like(gs["xyz"]),
                   shs=None, colors_precomp=torch.ones((n, 3), device=device),
                   opacities=torch.sigmoid(gs["opacity_logit"]).unsqueeze(-1),
                   scales=torch.exp(gs["scales"]),
                   rotations=torch.nn.functional.normalize(gs["rotations"], dim=-1),
                   cov3D_precomp=None)
    return img.clamp(0, 1).mean(0).cpu().numpy()


def derive_grid(run, cfg, xyz):
    """Derive the affine map between the voxel-column grid and world coordinates from the run itself.

    Returns a dict:
      W,H      column-grid resolution (first two dims of meta.world_voxel)
      vpu      voxels per world unit (window_size / tile_span)
      x0       world x origin (voxel grid snapped to the PLY bounds)
      flip     whether the z axis is mirrored (config filaments.flip_y)
      z1/z0    world z bounds (z1=z_max when flipped, otherwise z0=z_min)
      y_hi     top of the height grid (Hz/(2*vpu); the height grid is centered at 0)
    """
    meta_p = run / "gaussians_scene_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    W, H, Hz = (meta.get("world_voxel") or [192, 192, 64])[:3]
    aw = cfg.get("anchorworld", {})
    vpu = float(aw.get("window_size", 64)) / float(aw.get("tile_span", 1.0))
    flip = bool(cfg["filaments"].get("flip_y", True))
    x0 = float(np.round(xyz[:, 0].min() * vpu) / vpu)
    z1 = float(np.round(xyz[:, 2].max() * vpu) / vpu)
    z0 = float(np.round(xyz[:, 2].min() * vpu) / vpu)
    return dict(W=int(W), H=int(H), Hz=int(Hz), vpu=vpu, flip=flip,
                x0=x0, z1=z1, z0=z0, y_hi=Hz / (2.0 * vpu))


def column_pixels(cam, res, y_world, gm):
    """Voxel-column center -> top-view image pixel.

    ``y_world``: ``[W,H]`` world height per column. Under a perspective top view the pixel position moves with height —
    projecting an edge column at a fixed height is off by several pixels, so pass the column's real surface height.
    """
    gx, gy = np.meshgrid(np.arange(gm["W"]), np.arange(gm["H"]), indexing="ij")
    proj = cam["full_proj_transform"].numpy().T
    z = gm["z1"] - gy / gm["vpu"] if gm["flip"] else gm["z0"] + gy / gm["vpu"]
    w = np.stack([gx / gm["vpu"] + gm["x0"], np.asarray(y_world, dtype=np.float64),
                  z, np.ones_like(gx)], -1).reshape(-1, 4)
    clip = w @ proj.T
    u = (clip[:, 0] / clip[:, 3] * 0.5 + 0.5) * res
    v = (0.5 + clip[:, 1] / clip[:, 3] * 0.5) * res
    return np.stack([u, v], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ring", type=float, default=4.0, help="ring width grown out from the rendered band (voxels)")
    ap.add_argument("--vicin", type=float, default=12.0,
                    help="topo band-neighborhood cap (voxels, d_core<=vicin); do not patch env holes far from the band")
    ap.add_argument("--cov", type=float, default=0.15, help="target-column coverage threshold")
    ap.add_argument("--res", type=int, default=2048)
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    fil = cfg["filaments"]

    ply_path = run / "gaussians_scene.ply"
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data
    gs = rtp.load_ply_gs(str(ply_path))
    xyz = gs["xyz"].cpu().numpy()
    gm = derive_grid(run, cfg, xyz)
    W, H, vpu = gm["W"], gm["H"], gm["vpu"]
    print(f"grid {W}x{H}, vpu={vpu:.0f}, x0={gm['x0']:.3f}, "
          f"z{'1' if gm['flip'] else '0'}={gm['z1' if gm['flip'] else 'z0']:.3f}（flip={gm['flip']}）")

    gx, gy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    planar = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1).astype(np.float64) / vpu
    wmap = skeleton_distance_weights(
        fil["image"], fil["classes"][0].get("color", "black"), planar,
        extent=W / vpu,
        flip_y=gm["flip"], half_width=float(fil["half_width"]),
        shoulder=float(fil.get("shoulder", 2.0)),
        color_tol=float(fil.get("color_tol", 0.25)),
        width_from_ink=bool(fil.get("width_from_ink", False)),
        width_scale=float(fil.get("width_scale", 1.0)),
        min_half_width=float(fil.get("min_half_width", 0.0)),
    ).reshape(W, H) ** float(fil.get("w_power", 1.0))
    d_core = distance_transform_edt(~(wmap > 0.5))

    cam = rtp.make_views(xyz.min(0), xyz.max(0), args.res, args.res, ["top"],
                         world_y_up=True)["top"]
    covg = render_coverage(gs, cam, args.res)

    # per-column Gaussian index + the column's own Gaussian z stats (a column needs its "own" surface-layer Gaussians —
    # a pixel covered by a neighbor does not mean this column has usable material)
    vx = np.clip(np.rint((xyz[:, 0] - gm["x0"]) * vpu).astype(int), 0, W - 1)
    if gm["flip"]:
        vy = np.clip(np.rint((gm["z1"] - xyz[:, 2]) * vpu).astype(int), 0, H - 1)
    else:
        vy = np.clip(np.rint((xyz[:, 2] - gm["z0"]) * vpu).astype(int), 0, H - 1)
    cols_of = {}
    for gi, (cx, cy) in enumerate(zip(vx, vy)):
        cols_of.setdefault((int(cx), int(cy)), []).append(gi)
    own_n = np.zeros((W, H), dtype=np.int32)
    own_ztop = np.full((W, H), np.nan)   # p15 of voxel z ≈ the column's visible surface
    for (cx, cy), idxs in cols_of.items():
        own_n[cx, cy] = len(idxs)
        zw = xyz[idxs, 1]                    # world height -> voxel z (increases downward)
        zv = (gm["y_hi"] - zw) * vpu
        own_ztop[cx, cy] = float(np.percentile(zv, 15))
    has_own = own_n >= 5

    # Column surface-height map S (voxel z): statistics from the PLY itself. Do not use
    # estimate_ground_map from cache/world_coords.pt — its height frame does not match the output
    # PLY (measured offset ~15 voxels), which under a perspective top view is ~45px of projection error,
    # and both targeting and verification go wrong.
    # Fill empty columns with the nearest neighbor in the same domain, in-band and out-of-band separately, so water and ground heights do not contaminate each other.
    inband_map = wmap > 0.3

    def _fill(mask):
        valid = mask & has_own
        if not valid.any():
            fb = own_ztop[has_own]
            return np.full((W, H), float(np.nanmedian(fb)) if len(fb) else 32.0)
        inds = distance_transform_edt(~valid, return_indices=True,
                                      return_distances=False)
        return own_ztop[tuple(inds)]

    g = np.where(inband_map, _fill(inband_map), _fill(~inband_map))

    # Placement height: terrain is low frequency, tree/building tops are high frequency — a 9x9 mean pulls
    # the p15 of sparse tall objects back to the local ground, otherwise caps float at canopy height (in top view
    # perspective magnifies them into scattered color specks, ). Targeting still uses the unsmoothed g.
    g_place = uniform_filter(g, size=9)

    # Project column centers at the column's real surface height — under a perspective top view the pixel moves with height
    px = column_pixels(cam, args.res, gm["y_hi"] - g / vpu, gm)
    px_i = np.clip(np.rint(px).astype(int), 0, args.res - 1)
    col_cov = covg[px_i[:, 1].reshape(W, H), px_i[:, 0].reshape(W, H)]

    color = np.asarray(
        Image.open(run / "previews_hi" / "gaussians_scene_top.png").convert("RGB"),
        dtype=np.float32) / 255.0 if (run / "previews_hi").is_dir() else None
    if color is None:
        rtp.render_ply(str(ply_path), str(run / "previews_hi"), res=args.res,
                       views="top", world_y_up=True)
        color = np.asarray(Image.open(run / "previews_hi" / "gaussians_scene_top.png").convert("RGB"), dtype=np.float32) / 255.0
    col_rgb = color[px_i[:, 1].reshape(W, H), px_i[:, 0].reshape(W, H)]

    # Repair extent: the rendered band (columns actually covered inside the topo neighborhood), grown out by ring voxels, and clipped to
    # the vicin-voxel neighborhood of the topo band — rendered objects are often wider or shifted relative to the topo skeleton (generation does not
    # follow the band exactly), so d_core<=ring alone misses bank/lip holes on the rendered body's own edge

    vicin = d_core <= args.vicin
    band_cols = vicin & (col_cov >= 0.5)
    ring = (distance_transform_edt(~band_cols) <= args.ring) & vicin
    # Targets = uncovered hole columns in the ring, union near-white columns in the ring (covered but rendered near-white —
    # the patch color is the non-white/non-blue neighborhood median, so normal white objects are outside the ring and unaffected)
    # then dilate 1 voxel outward: caps overlap the water/bank edge slightly and eat the sub-pixel white seam at the boundary.
    near_white = ring & (col_rgb.min(2) > 0.85)
    targets = ring & (col_cov < args.cov) | near_white
    targets = binary_dilation(targets, structure=np.ones((3, 3))) & ring
    targets = np.argwhere(targets)

    # Local median color: each target uses the median of same-domain (in-band/out-of-band) covered columns
    # in its neighborhood (radius local_r voxels) — water edge gets water color, park ground gets pale green, city gets gray, no color bleed.
    good = ring & (col_cov >= 0.8) & has_own
    local_r = 10.0

    def _domain_tree(mask):
        cc = np.argwhere(mask)
        if not len(cc):
            return None, None
        return cKDTree(cc.astype(float)), col_rgb[cc[:, 0], cc[:, 1]]

    tree_in, rgb_in = _domain_tree(good & inband_map)
    tree_out, rgb_out = _domain_tree(good & ~inband_map)

    def local_median_color(x, y, inb):
        lt, lc = (tree_in, rgb_in) if inb else (tree_out, rgb_out)
        if lt is None:
            return np.array([0.3, 0.5, 0.25])
        idxs = lt.query_ball_point([x, y], local_r)
        if not idxs:
            _, jj = lt.query([x, y])
            idxs = [int(jj)]
        cols = lc[idxs]
        if not inb:
            # out-of-band: exclude white/blue (blue from water reflection is not ground material)
            iw = cols.min(1) > 0.85
            ib = (cols[:, 2] > cols[:, 1]) & (cols[:, 2] > cols[:, 0] * 1.1) & (cols[:, 2] > 0.35)
            keep = cols[~(iw | ib)]
            if len(keep) >= 3:
                cols = keep
        return np.median(cols, axis=0)

    # -- faded-seam recolor (no new geometry, color pull only) -------------------------
    # Covered columns in the ring that are "much brighter and grayer than the same-domain neighborhood" are faded cut-face seams.
    # Test against the neighborhood median: min channel higher by >0.12 and saturation < 0.7x the neighborhood.
    covered = ring & (col_cov >= 0.5) & has_own
    sat = col_rgb.max(2) - col_rgb.min(2)
    faded_cols = []
    for x, y in np.argwhere(covered):
        med = local_median_color(x, y, bool(inband_map[x, y]))
        if (col_rgb[x, y].min() - med.min() > 0.12) and (
                sat[x, y] < max((med.max() - med.min()) * 0.7, 0.05)):
            faded_cols.append((int(x), int(y), med))
    n_recolor = 0
    SH = rtp.SH_C0
    for x, y, med in faded_cols:
        idxs = cols_of.get((x, y))
        if not idxs:
            continue
        idxs = np.asarray(idxs)
        zw = (gm["y_hi"] - xyz[idxs, 1]) * vpu       # voxel z (increases downward)
        gate = (zw >= own_ztop[x, y] - 0.5) & (zw <= own_ztop[x, y] + 2.0)
        gi = idxs[gate]
        if not len(gi):
            continue
        oplog = gs["opacity_logit"].cpu().numpy()[gi]
        gi = gi[oplog > math.log(0.3 / 0.7)]
        if not len(gi):
            continue
        cur = 0.5 + SH * gs["f_dc"].cpu().numpy()[gi]
        new = np.clip(0.2 * cur + 0.8 * med[None, :], 0.0, 1.0)
        for ci in range(3):
            v[f"f_dc_{ci}"][gi] = ((new[:, ci] - 0.5) / SH).astype(v["f_dc_0"].dtype)
        n_recolor += len(gi)
    print(f"faded-seam columns {len(faded_cols)}, recolored Gaussians {n_recolor:,}")
    # refresh in-memory state after recolor (later renders use it)
    if n_recolor:
        fdc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1)
        gs["f_dc"] = torch.as_tensor(fdc, dtype=gs["f_dc"].dtype,
                                     device=gs["f_dc"].device)

    # Repair unit = horizontal cap (disk): target columns are mostly vertical thin Gaussians (needles/flakes),
    # with a sub-pixel top-view footprint, so scaling up does nothing (: the clone lands correctly but
    # cov stays ≈0; of the three axes at scale_max≈0.005-0.016 world units, the horizontal axes are tiny).
    # Emit flat disks directly: horizontal sigma=0.45 voxels, vertical sigma=0.12 voxels, identity rotation
    # (world y is the vertical axis), color = neighborhood median + small noise, K disks per column jittered across the column cross-section.
    K_DISK = 24
    S_XY = math.log(0.45 / vpu)
    S_Y = math.log(0.12 / vpu)
    ALPHA85 = math.log(0.85 / 0.15)
    new_rows = {k: [] for k in v.dtype.names}
    n_fix = {"in": 0, "out": 0}
    rng = np.random.default_rng(7)
    for x, y in targets:
        x, y = int(x), int(y)
        inb = bool(inband_map[x, y])
        base = local_median_color(x, y, inb)
        yw = gm["y_hi"] - (float(g_place[x, y]) - 0.3) / vpu  # slightly above the ground, avoid z-fighting
        tx = (x + 0.5) / vpu + gm["x0"]
        ty = (gm["z1"] - (y + 0.5) / vpu) if gm["flip"] else (gm["z0"] + (y + 0.5) / vpu)
        for _ in range(K_DISK):
            row = {k: 0.0 for k in v.dtype.names}
            row["x"] = tx + rng.uniform(-0.4, 0.4) / vpu
            row["z"] = ty + rng.uniform(-0.4, 0.4) / vpu
            row["y"] = yw + rng.uniform(-0.06, 0.06) / vpu
            for ci, kk in enumerate(("f_dc_0", "f_dc_1", "f_dc_2")):
                c = float(np.clip(base[ci] + rng.normal(0.0, 0.02), 0.0, 1.0))
                row[kk] = (c - 0.5) / rtp.SH_C0
            row["opacity"] = ALPHA85
            row["scale_0"] = S_XY
            row["scale_1"] = S_Y
            row["scale_2"] = S_XY
            row["rot_0"] = 1.0
            for k in v.dtype.names:
                new_rows[k].append(row[k])
        n_fix["in" if inb else "out"] += 1

    print(f"target columns {len(targets)}: in-band {n_fix['in']} out-of-band {n_fix['out']}, "
          f"new caps {len(new_rows['x']):,}")
    # write the repaired PLY (every original Gaussian is kept; caps are appended)
    out_path = run / "gaussians_scene_ringfix.ply"
    out = np.empty(len(v) + len(new_rows[v.dtype.names[0]]), dtype=v.dtype)
    out[: len(v)] = v
    off = len(v)
    for k in v.dtype.names:
        out[k][off:] = np.asarray(new_rows[k], dtype=out[k].dtype)
    import plyfile
    el = plyfile.PlyElement.describe(out, "vertex")
    plyfile.PlyData([el], text=False).write(str(out_path))
    print(f"repaired PLY -> {out_path} ({len(out):,} Gaussians)")
    rtp.render_ply(str(out_path), str(run / "previews_ringfix"), res=800,
                   views="top,oblique", world_y_up=True)


if __name__ == "__main__":
    main()
