"""Blend the band with colors sampled from its surroundings. The correction changes only spherical harmonic color coefficients."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.ndimage import distance_transform_edt, gaussian_filter

SH_C0 = 0.28209479177387814

import sys

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))


def rgb_to_lab(rgb):
    from skimage.color import rgb2lab

    return rgb2lab(np.clip(rgb, 0, 1).reshape(-1, 1, 3)).reshape(-1, 3)


def lab_to_rgb(lab):
    from skimage.color import lab2rgb

    return np.clip(lab2rgb(lab.reshape(-1, 1, 3)).reshape(-1, 3), 0, 1)


def _column_mean_rgb(rgb, weights, col_idx, ncols):
    """Opacity-weighted per-column mean color -> (mean[ncols,3], count[ncols])."""
    cnt = np.bincount(col_idx, weights=weights, minlength=ncols)
    mean = np.zeros((ncols, 3), dtype=np.float64)
    for ch in range(3):
        mean[:, ch] = np.bincount(col_idx, weights=weights * rgb[:, ch], minlength=ncols)
    valid = cnt > 1e-6
    mean[valid] /= cnt[valid, None]
    return mean, valid


def _fill_smooth(field3, valid_mask, sigma):
    """Nearest-neighbor fill of invalid columns, then Gaussian smooth. Returns the full field [W,H,3]."""
    W, H = valid_mask.shape
    fill_idx = distance_transform_edt(~valid_mask, return_distances=False, return_indices=True)
    out = field3.reshape(W, H, 3)[fill_idx[0], fill_idx[1]]
    if sigma > 0:
        out = np.stack([gaussian_filter(out[..., ch], sigma) for ch in range(3)], axis=-1)
    return out


def _poisson_delta(t_lab, band_col, lam, ring_iter, anchor_w=1.0):
    """Gradient-domain (screened Poisson) correction field delta [W,H,3].

    min_delta  anchor * sum_in-band |delta-t|^2 + lam * sum_{c~c'} |delta_c-delta_c'|^2.
    Solve on the band dilated by ring_iter+2 columns; the outer ring is Dirichlet delta=0 (the far field does not move).
    A smooth delta means adding delta per Gaussian strictly keeps the object's own gradient (texture) and only bends low-frequency tone;
    anchor/lam set in-band fit vs smoothness (smoothness scale ≈ sqrt(lam/anchor)).
    The three Lab channels share one sparse matrix: factor once, solve three times.
    """
    from scipy.ndimage import binary_dilation, binary_erosion
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import factorized

    W, H = band_col.shape
    region = binary_dilation(band_col, iterations=int(ring_iter) + 2)
    boundary = region & ~binary_erosion(region)
    interior = region & ~boundary
    pid = -np.ones((W, H), dtype=np.int64)
    pts = np.argwhere(region)
    pid[region] = np.arange(len(pts))

    rows, cols, vals = [], [], []
    b_mask = np.zeros(len(pts), dtype=bool)  # interior point? (otherwise Dirichlet 0)
    b0 = np.zeros(len(pts))
    for k, (x, y) in enumerate(pts):
        if not interior[x, y]:
            rows.append(k); cols.append(k); vals.append(1.0)
            continue
        anchor = float(anchor_w) if band_col[x, y] else 0.0
        diag = anchor
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            diag += lam
            if 0 <= nx < W and 0 <= ny < H and region[nx, ny]:
                rows.append(k); cols.append(pid[nx, ny]); vals.append(-lam)
        rows.append(k); cols.append(k); vals.append(diag)
        b_mask[k] = band_col[x, y]
    A = coo_matrix((vals, (rows, cols)), shape=(len(pts), len(pts))).tocsr()
    solve = factorized(A.tocsc())

    t_pts = t_lab[pts[:, 0], pts[:, 1]]            # [P,3] (out-of-band points are 0)
    rhs = np.where(b_mask[:, None], t_pts * float(anchor_w), 0.0)
    delta_pts = np.stack([solve(rhs[:, ch]) for ch in range(3)], axis=1)
    delta = np.zeros((W, H, 3))
    delta[pts[:, 0], pts[:, 1]] = delta_pts
    return delta


def _seam_contrast(B_lab, E_lab, band_col, chroma_w=1.0):
    """Band-edge seam contrast: mean |B(c)-E(c)| (Lab dE76) on band-side boundary columns.

    Only the outermost band-side columns (band columns adjacent to a non-band column); the deep core is excluded — a seam
    is a tone step across the boundary. B and E are both fill+smooth full fields, so no valid mask is required.
    When ``chroma_w < 1``, a*b* are discounted — the same space as the chroma-protected correction
    (a closed-loop measurement should be "the gap we intend to correct"; inherent object color difference is not counted).
    """
    from scipy.ndimage import binary_erosion

    edge = band_col & ~binary_erosion(band_col)
    if not edge.any():
        return 0.0
    d = B_lab[edge] - E_lab[edge]
    d = d * np.array([1.0, float(chroma_w), float(chroma_w)])
    return float(np.linalg.norm(d, axis=-1).mean())


def _adapt_factor(delta_e, tau, lo, hi):
    """Adaptive strength factor: seam contrast relative to target tau, clipped to [lo, hi].

    A seam that is already small -> pull less (keep the object's own tone); a large seam -> pull more (capped, to avoid overshoot).
    Independent of object class and prompt; it only looks at measured geometry and appearance.
    """
    if tau <= 0:
        return 1.0
    return float(np.clip(delta_e / tau, lo, hi))


def main():
    import render_tile_previews as rtp
    import repair_band_ring as rbr
    from core.topo_field import skeleton_distance_weights

    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ply", default="gaussians_scene_ringfix.ply")
    ap.add_argument("--method", choices=["poisson", "ramp"], default="poisson",
                    help="poisson=gradient-domain correction field (keeps texture); ramp=old pointwise linear mix")
    ap.add_argument("--lam", type=float, default=4.0,
                    help="poisson smoothness weight lambda; blend transition scale ≈ sqrt(lambda/anchor) voxels")
    ap.add_argument("--anchor", type=float, default=4.0,
                    help="poisson in-band anchor weight alpha; larger means the correction hugs E(c) more tightly")
    ap.add_argument("--tau", type=float, default=12.0,
                    help="adaptive target seam contrast (Lab dE76); strength factor is 1 when the measured seam equals tau")
    ap.add_argument("--adapt-min", type=float, default=0.25, help="adaptive-factor lower bound")
    ap.add_argument("--adapt-max", type=float, default=1.0,
                    help="Adaptive-factor cap. A high seam contrast "
                    "can be a defect or an inherent object color difference (blue river vs green bank); amplifying the chroma"
                    "pull turns water green. Adaptive only decreases, never increases")
    ap.add_argument("--no-adaptive", action="store_true",
                    help="disable seam-contrast adaptation (anchor/env-strength are taken literally)")
    ap.add_argument("--chroma-factor", type=float, default=0.35,
                    help="correction discount on the a*b* chroma channels (keep inherent hue; blend only lightness / low-frequency tone)")
    ap.add_argument("--strength", type=float, default=1.0,
                    help="overall strength of the poisson correction field (1 = fully correct low-frequency tone toward E(c))")
    ap.add_argument("--core", type=float, default=0.2, help="[ramp] pull strength at the band core (w->1)")
    ap.add_argument("--edge", type=float, default=0.55, help="[ramp] pull strength at the band edge (w≈0.15)")
    ap.add_argument("--w-lo", type=float, default=0.15)
    ap.add_argument("--w-hi", type=float, default=0.6)
    ap.add_argument("--luma-factor", type=float, default=0.5,
                    help="discount on L-channel pull strength (keep the object's own shading)")
    ap.add_argument("--env-ring", type=float, default=3.0,
                    help="out-of-band buffer ring width (voxels); 0 = do not touch the env side")
    ap.add_argument("--env-strength", type=float, default=0.3,
                    help="how hard env columns inside the buffer ring pull toward the band-edge color (fades to 0 at the ring edge)")
    ap.add_argument("--radius", type=float, default=8.0,
                    help="spatial smooth radius of the env reference (voxels); larger is more global")
    ap.add_argument("--dump-ref", default="", help="export the env sample cloud as a PNG reference image")
    ap.add_argument("--out", default="", help="output ply name (default gaussians_scene_harm.ply)")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    fil = cfg["filaments"]

    ply_path = run / args.ply
    ply = PlyData.read(str(ply_path))
    gs = rtp.load_ply_gs(str(ply_path))
    xyz = gs["xyz"].cpu().numpy()
    n = len(xyz)
    gm = rbr.derive_grid(run, cfg, xyz)
    W, H, vpu = gm["W"], gm["H"], gm["vpu"]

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

    vx = np.clip(np.rint((xyz[:, 0] - gm["x0"]) * vpu).astype(int), 0, W - 1)
    if gm["flip"]:
        vy = np.clip(np.rint((gm["z1"] - xyz[:, 2]) * vpu).astype(int), 0, H - 1)
    else:
        vy = np.clip(np.rint((xyz[:, 2] - gm["z0"]) * vpu).astype(int), 0, H - 1)
    col_idx = vx * H + vy  # axis order matches wmap[vx,vy] / reshape(W,H)

    dc = np.stack([ply["vertex"].data[f"f_dc_{i}"] for i in range(3)], axis=1)
    rgb = 0.5 + SH_C0 * dc
    opa = 1.0 / (1.0 + np.exp(-ply["vertex"].data["opacity"].astype(np.float64)))

    # ---- per-column surface color (opacity-weighted) ----
    mean_rgb, has_mass = _column_mean_rgb(rgb, opa, col_idx, W * H)
    opaque_cnt = np.bincount(col_idx, weights=(opa > 0.5).astype(np.float64), minlength=W * H)
    valid = (has_mass & (opaque_cnt >= 8)).reshape(W, H)
    mean2d = mean_rgb.reshape(W, H, 3)

    band_col = wmap >= 0.05
    env_valid = valid & ~band_col
    band_valid = valid & band_col
    print(f"columns {W}x{H}: valid {int(valid.sum())}, env {int(env_valid.sum())}, band {int(band_valid.sum())}")

    if not env_valid.any() or not band_valid.any():
        raise SystemExit("no valid env or band column; cannot sample")

    # ---- local env reference field E(c) and band color field B(c) ----
    E = _fill_smooth(mean2d, env_valid, sigma=args.radius / 2.0)
    B = _fill_smooth(mean2d, band_valid, sigma=1.0)
    E_map_lab = rgb_to_lab(E.reshape(-1, 3)).reshape(W, H, 3)
    B_map_lab = rgb_to_lab(B.reshape(-1, 3)).reshape(W, H, 3)

    # ---- seam-contrast measurement + adaptive strength (universal: measured stats only, independent of class) ----
    # Closed-loop measurement uses the same space as the correction: a*b* discounted by chroma_factor — inherent object
    # color difference (blue river vs green bank) is not a seam defect, so it is not counted and does not amplify the correction.
    cf = float(args.chroma_factor)
    seam0 = _seam_contrast(B_map_lab, E_map_lab, band_col, chroma_w=cf)
    adapt = 1.0 if args.no_adaptive else _adapt_factor(
        seam0, args.tau, args.adapt_min, args.adapt_max)
    anchor_eff = args.anchor * adapt
    env_strength_eff = args.env_strength * adapt
    print(f"seam contrast dE0={seam0:.1f} (tau={args.tau}) -> factor {adapt:.2f}: "
          f"anchor {args.anchor}→{anchor_eff:.2f}，env_strength {args.env_strength}→{env_strength_eff:.2f}")

    if args.dump_ref:
        # Export the environment sample cloud as a reference image.
        from PIL import Image

        samples = mean2d[env_valid]
        take = samples[np.random.default_rng(0).choice(len(samples), 256 * 256, replace=True)]
        Image.fromarray((np.clip(take.reshape(256, 256, 3), 0, 1) * 255).astype(np.uint8)).save(args.dump_ref)
        print(f"env sample reference image -> {args.dump_ref}")

    # ---- per-Gaussian strength ----
    w_col = wmap.reshape(-1)[col_idx]
    d_out = distance_transform_edt(~band_col)                 # distance from env columns to the band (voxels)
    s_env = np.zeros(n)
    if args.env_ring > 0 and env_strength_eff > 0:
        d_flat = d_out.reshape(-1)[col_idx]
        ring = (w_col < 0.05) & (d_flat <= args.env_ring) & (d_flat > 0)
        s_env = np.where(ring, env_strength_eff * (1.0 - d_flat / args.env_ring), 0.0)

    seam1 = None
    if args.method == "poisson":
        # target correction t = E - u0 (in-band, Lab); solve a smooth correction field delta, outer ring Dirichlet 0.
        # chroma protection: discount delta's a*b* by chroma_factor — keep inherent hue,
        # and blend only lightness / low-frequency tone into the environment (full-amplitude chroma pull drifts a blue river green).
        t_lab = np.where(band_col[..., None], E_map_lab - B_map_lab, 0.0)
        delta = _poisson_delta(t_lab, band_col, args.lam, int(args.env_ring), anchor_eff)
        delta[..., 1:] *= cf
        B2 = B_map_lab + delta * args.strength
        B2[..., 0] = B_map_lab[..., 0] + (delta[..., 0] * args.strength) * args.luma_factor
        seam1 = _seam_contrast(B2, E_map_lab, band_col, chroma_w=cf)
        sel = (w_col >= 0.05) | (s_env > 1e-3)
        idx = np.where(sel)[0]
        print(f"[poisson] λ={args.lam} α={anchor_eff:.2f} strength={args.strength}；"
              f"seam after correction dE1={seam1:.1f}; recolored Gaussians {len(idx)}/{n}"
              f"(band side {int((w_col >= 0.05).sum())}, env-ring side {int((s_env > 1e-3).sum())})")
        src_lab = rgb_to_lab(rgb[idx])
        d_g = delta.reshape(-1, 3)[col_idx[idx]] * args.strength
        d_g[:, 0] *= args.luma_factor                       # discount L to keep shading
        B_lab = rgb_to_lab(B.reshape(-1, 3)[col_idx[idx]])
        s_e = s_env[idx][:, None]
        d_env = s_e * (B_lab - src_lab)
        d_env[:, 1:] *= cf                                  # same chroma protection on the env ring
        tgt_lab = src_lab + d_g + d_env
        # discount L on the env ring too: undo the full L pull and replace it with the discounted value
        tgt_lab[:, 0] -= s_e[:, 0] * (1.0 - args.luma_factor) * (B_lab[:, 0] - src_lab[:, 0])
        out_rgb = lab_to_rgb(tgt_lab)
    else:
        t = np.clip((w_col - args.w_lo) / max(args.w_hi - args.w_lo, 1e-6), 0, 1)
        s_obj = args.edge + (args.core - args.edge) * t          # large at the edge, small at the core
        s_obj = np.where(w_col >= 0.05, s_obj, 0.0)

        sel = (s_obj > 1e-3) | (s_env > 1e-3)
        idx = np.where(sel)[0]
        print(f"[ramp] recolored Gaussians {len(idx)}/{n} (band side {int((s_obj > 1e-3).sum())}, "
              f"env-ring side {int((s_env > 1e-3).sum())})")

        src_lab = rgb_to_lab(rgb[idx])
        E_lab = rgb_to_lab(E.reshape(-1, 3)[col_idx[idx]])
        B_lab = rgb_to_lab(B.reshape(-1, 3)[col_idx[idx]])

        s_o = s_obj[idx][:, None]
        s_e = s_env[idx][:, None]
        d_pull = s_o * (E_lab - src_lab) + s_e * (B_lab - src_lab)
        d_pull[:, 1:] *= cf                                 # chroma protection
        tgt_lab = src_lab + d_pull
        # discount the L channel: scale the L component of the total offset s_o+s_e
        l_scale = (s_o * args.luma_factor + s_e * args.luma_factor)[:, 0]
        tgt_lab[:, 0] = src_lab[:, 0] + l_scale * (
            (s_o[:, 0] * E_lab[:, 0] + s_e[:, 0] * B_lab[:, 0])
            / np.maximum(s_o[:, 0] + s_e[:, 0], 1e-6) - src_lab[:, 0]
        )
        out_rgb = lab_to_rgb(tgt_lab)

    new_vertex = ply["vertex"].data.copy()
    new_dc = (out_rgb - 0.5) / SH_C0
    for i in range(3):
        col = new_vertex[f"f_dc_{i}"].copy()
        col[idx] = new_dc[:, i].astype(col.dtype)
        new_vertex[f"f_dc_{i}"] = col

    out_path = run / (args.out or "gaussians_scene_harm.ply")
    PlyData([PlyElement.describe(new_vertex, "vertex")], text=False).write(str(out_path))
    report = {
        "ply_in": args.ply, "out": out_path.name,
        "method": args.method, "lam": args.lam, "strength": args.strength,
        "anchor": args.anchor, "anchor_eff": float(anchor_eff),
        "env_strength": args.env_strength, "env_strength_eff": float(env_strength_eff),
        "adapt_factor": float(adapt), "adaptive": not args.no_adaptive,
        "tau": args.tau, "seam_before": seam0, "seam_after": seam1,
        "core": args.core, "edge": args.edge, "env_ring": args.env_ring,
        "luma_factor": args.luma_factor,
        "radius": args.radius, "n_touched": int(len(idx)),
    }
    (run / "harmonize_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
