"""
build_world —— AnchorWorld main CLI entry.

Usage:
    python -m pipeline.build_world --config configs/3x3_four_corners.json \\
                                   --out outputs/mvp_run [--seed 42] [--view]
"""

from __future__ import annotations

import json
import os
import shutil
import time

from core import _env  # noqa: F401
from demo_ui import launch_viewer
from pipeline.run_output import prepare_output


def _load_config(config_path: str) -> dict:
    with open(config_path) as f:
        cfg = json.load(f)
    if "grid" not in cfg or "w" not in cfg["grid"] or "h" not in cfg["grid"]:
        raise ValueError("config missing grid.w / grid.h")
    if "anchors" not in cfg or len(cfg["anchors"]) < 1:
        raise ValueError("config needs at least 1 anchor")
    ids = [a["id"] for a in cfg["anchors"]]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate anchor id")
    W, H = cfg["grid"]["w"], cfg["grid"]["h"]
    for a in cfg["anchors"]:
        if "image" not in a and "prompt" not in a:
            raise ValueError(f"anchor {a['id']} missing image or prompt")
        x, y = a["position"]
        if not (0 <= x < W and 0 <= y < H):
            raise ValueError(f"anchor {a['id']} position {a['position']} out of range (W={W},H={H})")
    return cfg


def _resolve_anchor_images(cfg: dict, out_dir: str, seed: int, config_dir: str) -> list[dict]:
    """Ensure every anchor has an image field (prompt-type anchors go through anchor_generator). Return the completed anchor list."""
    from PIL import Image

    anchors_out_dir = os.path.join(out_dir, "anchors")
    os.makedirs(anchors_out_dir, exist_ok=True)

    # Project root: allow config `assets/...` to refer to AnchorWorld/assets/
    proj_root = os.path.abspath(os.path.dirname(config_dir))

    def _resolve_rel(p: str) -> str:
        # Absolute paths are returned as-is
        if os.path.isabs(p):
            return p
        # Prefer a path relative to the config directory; if missing, fall back to the project root (AnchorWorld/)
        cand_cfg = os.path.join(config_dir, p)
        if os.path.exists(cand_cfg):
            return cand_cfg
        return os.path.join(proj_root, p)

    # If any anchor is prompt-type, extract the control map first (when specified)
    control_ref_map = None
    if cfg.get("control_reference"):
        ctrl_ref_path = _resolve_rel(cfg["control_reference"])
        if any("prompt" in a for a in cfg["anchors"]):
            from core.anchor_generator import extract_control_map
            control_ref_map = extract_control_map(ctrl_ref_path, control_type=cfg.get("control_type", "depth"))
            control_ref_map.save(os.path.join(out_dir, "debug", "depth_map.png"))

    resolved = []
    for a in cfg["anchors"]:
        entry = dict(a)
        if "image" in a:
            img_path = _resolve_rel(a["image"])
            entry["image"] = img_path
        elif "prompt" in a:
            from core.anchor_generator import generate_anchor_image
            img = generate_anchor_image(
                prompt=a["prompt"],
                style_label=a.get("label", "photo"),
                control_reference=control_ref_map,
                control_type=cfg.get("control_type", "depth"),
                seed=seed + hash(a["id"]) % 10000,
            )
            saved = os.path.join(anchors_out_dir, f"{a['id']}.png")
            img.save(saved)
            entry["image"] = saved
        resolved.append(entry)
    return resolved


def main(
    config: str,
    out: str,
    seed: int | None = None,
    view: bool = False,
    gradio_url: str = "http://127.0.0.1:7860",
    encode_solo: bool = True,
    dry_run: bool = False,
) -> str:
    """Main entry.

    Args:
        config: path to the config JSON
        out: output directory
        seed: overrides morphing.seed in the config
        view: launch the viewer when finished
        gradio_url: FLUX server URL (only prompt-based anchors on the SynCity path)
        encode_solo: whether to run one single-cond full pass per anchor (anchor tiles reuse it directly)
        dry_run: if True, skip TRELLIS / FLUX / all GPU dependencies and finish the
            later orchestration with a synthetic PLY (blend + splat + viewer mount). For CI smoke tests or demos without a GPU.

    Returns:
        absolute path of gaussians_scene.ply
    """
    from core.tile_grid import compute_tile_weights, tile_layout
    from pipeline.blend_wrapper import run as blend_run

    t_start = time.perf_counter()
    config_dir = os.path.dirname(os.path.abspath(config))
    cfg = _load_config(config)
    out_dir = prepare_output(out, cfg, seed, dry_run)

    morph_cfg = cfg.get("morphing", {})
    run_seed = int(seed if seed is not None else morph_cfg.get("seed", 42))
    single_cond_threshold = float(morph_cfg.get("single_cond_threshold", 0.85))

    W, H = cfg["grid"]["w"], cfg["grid"]["h"]

    if dry_run:
        return _main_dry_run(
            cfg=cfg,
            out_dir=out_dir,
            config_dir=config_dir,
            grid_shape=(W, H),
            run_seed=run_seed,
            view=view,
            t_start=t_start,
        )

    # Real path (TRELLIS + CUDA): the imports below pull heavy dependencies
    from core.anchor_encoder import encode_anchors_to_cache
    from pipeline.per_tile_morph import morph_one_tile

    # Step 1: fill in anchor images (prompt-type anchors go through anchor_generator)
    anchor_entries = _resolve_anchor_images(cfg, out_dir, run_seed, config_dir)

    # Step 2: initialize the pipeline
    from trellis.pipelines import TrellisImageTo3DPipeline  # type: ignore

    print("[build_world] loading TRELLIS pipeline ...")
    repo_arg = _env.resolve_trellis_repo()
    print(f"[build_world]   repo: {repo_arg}")
    pipeline = TrellisImageTo3DPipeline.from_pretrained(repo_arg)
    pipeline.cuda()

    # Step 3: encode anchors
    print(f"[build_world] encoding {len(anchor_entries)} anchors (run_solo={encode_solo}) ...")
    anchor_caches = encode_anchors_to_cache(
        pipeline=pipeline,
        anchor_configs=anchor_entries,
        cache_dir=os.path.join(out_dir, "cache"),
        seed=run_seed,
        run_solo=encode_solo,
        solo_sampler_params={
            "sparse_structure": {"steps": morph_cfg.get("sparse_structure_steps", 25),
                                  "cfg_strength": morph_cfg.get("cfg_strength", 3.5)},
            "slat": {"steps": morph_cfg.get("slat_steps", 25),
                     "cfg_strength": morph_cfg.get("cfg_strength", 3.5)},
        },
    )

    # Step 4: compute tile weights
    anchor_positions = {a["id"]: tuple(a["position"]) for a in anchor_entries}
    weights = compute_tile_weights((W, H), anchor_positions, mode=cfg.get("weight_mode", "barycentric"), temperature=cfg.get("softmax_temperature", 1.0))
    tiles = tile_layout((W, H), anchor_positions, weights=weights)

    # Save weight visualization data (for later debug)
    with open(os.path.join(out_dir, "debug", "weights.json"), "w") as f:
        json.dump({"grid": [W, H], "tiles": [{"x": t["x"], "y": t["y"], "weights": t["weights"]} for t in tiles]}, f, indent=2)

    # Step 5: per-tile morphing
    per_tile_log = []
    for t in tiles:
        tag = f"({t['x']},{t['y']})"
        t0 = time.perf_counter()
        info = morph_one_tile(
            pipeline=pipeline,
            tile_info=t,
            anchor_caches=anchor_caches,
            morphing_params=morph_cfg,
            out_dir=out_dir,
            seed=run_seed,
            single_cond_threshold=single_cond_threshold,
        )
        elapsed = time.perf_counter() - t0
        per_tile_log.append({"tile": tag, "elapsed_s": elapsed, "weights_active": info["weights_active"], "reused_solo": info["reused_solo"]})
        print(f"[build_world] tile {tag} done in {elapsed:.1f}s (reused_solo={info['reused_solo']})")

    with open(os.path.join(out_dir, "debug", "per_tile_log.json"), "w") as f:
        json.dump(per_tile_log, f, indent=2)

    # Step 6: blend
    blend_cfg = cfg.get("blend", {})
    from pipeline.blend_wrapper import DEFAULT_EDGE_FADE_FRAC, DEFAULT_EDGE_FADE_LOGIT
    scene_ply = blend_run(
        out_dir=out_dir,
        grid_shape=(W, H),
        compute_rescaled=blend_cfg.get("compute_rescaled", True),
        stitch_images=blend_cfg.get("stitch_images", False),
        stitch_slats=blend_cfg.get("stitch_slats", False),
        gradio_url=gradio_url,
        edge_fade=blend_cfg.get("edge_fade", False),
        fade_frac=blend_cfg.get("edge_fade_frac", DEFAULT_EDGE_FADE_FRAC),
        fade_logit=blend_cfg.get("edge_fade_logit", DEFAULT_EDGE_FADE_LOGIT),
        use_syncity_cuts=blend_cfg.get("use_syncity_cuts", False),
        cuts_num_bins=blend_cfg.get("cuts_num_bins", 128),
        cuts_rgb_threshold=blend_cfg.get("cuts_rgb_threshold", 0.5),
        cuts_z_threshold=blend_cfg.get("cuts_z_threshold", 0.05),
    )

    # Step 7: convert to .splat
    splat_path = scene_ply.replace(".ply", ".splat")
    try:
        from core.slat_utils import ply_to_splat
        ply_to_splat(scene_ply, splat_path)
    except Exception as e:
        print(f"[build_world] .splat conversion failed (does not affect .ply): {e}")
        splat_path = None

    total_elapsed = time.perf_counter() - t_start
    print(f"[build_world] scene .ply: {scene_ply}")
    if splat_path:
        print(f"[build_world] scene .splat: {splat_path}")
    print(f"[build_world] total elapsed: {total_elapsed:.1f}s")

    # Step 8: viewer
    if view:
        vcfg = cfg.get("viewer", {})
        port = vcfg.get("port", 8000)
        launch_viewer(scene_ply, port=port, auto_open=vcfg.get("auto_open", True))

    return scene_ply


def _main_dry_run(
    cfg: dict,
    out_dir: str,
    config_dir: str,
    grid_shape: tuple[int, int],
    run_seed: int,
    view: bool,
    t_start: float,
) -> str:
    """Dry-run branch of `main`. Does not import TRELLIS / CUDA / FLUX."""
    from core.tile_grid import compute_tile_weights, tile_layout
    from pipeline.blend_wrapper import run as blend_run
    from pipeline.dry_run import resolve_anchor_entries_dry, synthesize_tiles

    W, H = grid_shape
    anchor_entries = resolve_anchor_entries_dry(cfg, config_dir)
    print(f"[build_world:dry] {len(anchor_entries)} anchors resolved (no FLUX / no TRELLIS)")

    anchor_positions = {a["id"]: tuple(a["position"]) for a in anchor_entries}
    weights = compute_tile_weights(
        (W, H), anchor_positions, mode=cfg.get("weight_mode", "barycentric"),
        temperature=cfg.get("softmax_temperature", 1.0),
    )
    tiles = tile_layout((W, H), anchor_positions, weights=weights)

    with open(os.path.join(out_dir, "debug", "weights.json"), "w") as f:
        json.dump(
            {"grid": [W, H],
             "tiles": [{"x": t["x"], "y": t["y"], "weights": t["weights"]} for t in tiles]},
            f, indent=2,
        )

    per_tile_log = synthesize_tiles(
        anchor_entries=anchor_entries,
        tiles=tiles,
        out_dir=out_dir,
        seed=run_seed,
    )
    with open(os.path.join(out_dir, "debug", "per_tile_log.json"), "w") as f:
        json.dump(per_tile_log, f, indent=2)

    blend_cfg = cfg.get("blend", {})
    from pipeline.blend_wrapper import DEFAULT_EDGE_FADE_FRAC, DEFAULT_EDGE_FADE_LOGIT
    scene_ply = blend_run(
        out_dir=out_dir,
        grid_shape=(W, H),
        compute_rescaled=True,
        stitch_images=False,
        stitch_slats=False,
        edge_fade=blend_cfg.get("edge_fade", False),
        fade_frac=blend_cfg.get("edge_fade_frac", DEFAULT_EDGE_FADE_FRAC),
        fade_logit=blend_cfg.get("edge_fade_logit", DEFAULT_EDGE_FADE_LOGIT),
        use_syncity_cuts=blend_cfg.get("use_syncity_cuts", False),
        cuts_num_bins=blend_cfg.get("cuts_num_bins", 128),
        cuts_rgb_threshold=blend_cfg.get("cuts_rgb_threshold", 0.5),
        cuts_z_threshold=blend_cfg.get("cuts_z_threshold", 0.05),
    )

    splat_path = scene_ply.replace(".ply", ".splat")
    try:
        from core.slat_utils import ply_to_splat
        ply_to_splat(scene_ply, splat_path)
    except Exception as e:
        print(f"[build_world:dry] .splat conversion failed: {e}")
        splat_path = None

    total_elapsed = time.perf_counter() - t_start
    print(f"[build_world:dry] scene .ply: {scene_ply}")
    if splat_path:
        print(f"[build_world:dry] scene .splat: {splat_path}")
    print(f"[build_world:dry] total elapsed: {total_elapsed:.2f}s")

    if view:
        vcfg = cfg.get("viewer", {})
        launch_viewer(scene_ply,
                      port=vcfg.get("port", 8000),
                      auto_open=vcfg.get("auto_open", False))
    return scene_ply


if __name__ == "__main__":
    import fire

    fire.Fire(main)
