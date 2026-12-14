"""Increase opacity in weakly covered guide columns according to their projected Gaussian footprints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

import sys

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))


def footprint_areas(quats, scales_log):
    """Top-view projected footprint area A_fp = pi*sqrt(det Sigma_xz), Sigma=R diag(sigma^2) R^T.

    quats: [N,4] (w,x,y,z, no need to normalize); scales_log: [N,3] (log sigma).
    A vertical needle's horizontal footprint is set by the two smallest sigma; a flat flake by the two largest —
    use the horizontal marginal of the full rotated covariance, not a "two largest sigma" approximation.
    """
    q = np.asarray(quats, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w_, x_, y_, z_ = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R00 = 1 - 2 * (y_ * y_ + z_ * z_)
    R01 = 2 * (x_ * y_ - w_ * z_)
    R02 = 2 * (x_ * z_ + w_ * y_)
    R20 = 2 * (x_ * z_ - w_ * y_)
    R21 = 2 * (y_ * z_ + w_ * x_)
    R22 = 1 - 2 * (x_ * x_ + y_ * y_)
    s2 = np.exp(2.0 * np.asarray(scales_log, dtype=np.float64))
    S00 = R00**2 * s2[:, 0] + R01**2 * s2[:, 1] + R02**2 * s2[:, 2]
    S22 = R20**2 * s2[:, 0] + R21**2 * s2[:, 1] + R22**2 * s2[:, 2]
    S02 = R00 * R20 * s2[:, 0] + R01 * R21 * s2[:, 1] + R02 * R22 * s2[:, 2]
    det2 = np.maximum(S00 * S22 - S02**2, 1e-18)
    return np.pi * np.sqrt(det2)


def coverage_gain(lam, target, max_gain):
    """Per-column gain that equalizes Poisson-Boolean coverage (closed form).

    C(Lambda) = 1-exp(-Lambda); solve g so C(g*Lambda) = target => g = -ln(1-target)/Lambda,
    clipped to [1, max_gain] (columns already at or above the baseline are not boosted).
    """
    if 1.0 - np.exp(-lam) >= target:
        return 1.0
    return float(min(-np.log(1.0 - target) / max(lam, 1e-9), max_gain))


def band_coordinates(xyz, gm, fil):
    """Project world points onto the guide grid and sample their band weights."""
    from core.topo_field import skeleton_distance_weights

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
    return vx, vy, wmap[vx, vy]


def main():
    import render_tile_previews as rtp
    import repair_band_ring as rbr

    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ply", default="gaussians_scene_ringfix.ply")
    ap.add_argument("--core-w", type=float, default=0.6)
    ap.add_argument("--ratio", type=float, default=1.0,
                    help="weak-column test: column surface quality < band-core baseline * ratio")
    ap.add_argument("--max-gain", type=float, default=3.0, help="per-column gain cap")
    ap.add_argument("--cap", type=float, default=0.9, help="opacity boost cap")
    ap.add_argument("--out", default="", help="default gaussians_scene_solid.ply")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    fil = cfg["filaments"]

    ply_path = run / args.ply
    ply = PlyData.read(str(ply_path))
    gs = rtp.load_ply_gs(str(ply_path))
    xyz = gs["xyz"].cpu().numpy()
    gm = rbr.derive_grid(run, cfg, xyz)
    H, vpu = gm["H"], gm["vpu"]

    vx, vy, weights = band_coordinates(xyz, gm, fil)
    v = ply["vertex"].data
    opa_logit = v["opacity"].astype(np.float64)
    opa = 1.0 / (1.0 + np.exp(-opa_logit))
    y = xyz[:, 1]
    core = weights >= args.core_w
    a_col = 1.0 / (vpu * vpu)                               # column cross-section area

    idx = np.where(core)[0]
    ci = vx[idx] * H + vy[idx]
    order = np.argsort(ci, kind="stable")
    sel = idx[order]
    ci_s, ys_s, op_s = ci[order], y[sel], opa[sel]

    # top-view projected footprint area (horizontal marginal of the rotated covariance)
    q = np.stack([v[f"rot_{i}"].astype(np.float64)[sel] for i in range(4)], axis=1)
    s_log = np.stack([v[f"scale_{i}"].astype(np.float64)[sel] for i in range(3)], axis=1)
    a_fp = footprint_areas(q, s_log)
    p_hit = np.clip(a_fp / a_col, 0.0, 1.0)

    uniq, start = np.unique(ci_s, return_index=True)
    col_lam = {}    # column -> Lambda = sum p*alpha (inside the layer)
    col_idx_layer = {}
    for u, s in zip(uniq, start):
        e = int(np.searchsorted(ci_s, u + 1))
        yy, oo = ys_s[s:e], op_s[s:e]
        solid = oo > 0.5
        if solid.sum() < 4:
            continue
        lev = np.percentile(yy[solid], 60)
        layer = yy >= lev
        if layer.sum() < 4:
            continue
        lam = float((p_hit[s:e][layer] * oo[layer]).sum())
        col_lam[u] = lam
        col_idx_layer[u] = sel[s:e][layer]

    if not col_lam:
        raise SystemExit("no valid band-core columns")
    cov = np.array([1.0 - np.exp(-l) for l in col_lam.values()])
    baseline = float(np.percentile(cov, 50))
    print(f"band-core columns {len(col_lam)}, ray-coverage baseline p50={baseline:.3f}")

    # ---- per-column gain on weak columns: g = -ln(1-baseline)/Lambda (closed form) ----
    new_opa = opa.copy()
    n_boost = n_col = 0
    target = min(baseline * args.ratio, 1.0 - 1e-3)
    for u, lam in col_lam.items():
        g = coverage_gain(lam, target, args.max_gain)
        if g <= 1.0:
            continue
        gi = col_idx_layer[u]
        a = new_opa[gi]
        boosted = np.minimum(a * g, args.cap)
        n_boost += int((boosted > a).sum())
        new_opa[gi] = boosted
        n_col += 1
    print(f"weak-coverage columns {n_col}/{len(col_lam)}, gain boosted {n_boost} surface Gaussians"
          f"(max_gain={args.max_gain}, cap={args.cap}, target coverage {target:.3f})")

    new_vertex = v.copy()
    boosted = np.clip(new_opa, 1e-4, 1 - 1e-4)
    new_vertex["opacity"] = np.log(boosted / (1 - boosted)).astype(v["opacity"].dtype)

    out_path = run / (args.out or "gaussians_scene_solid.ply")
    PlyData([PlyElement.describe(new_vertex, "vertex")], text=False).write(str(out_path))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
