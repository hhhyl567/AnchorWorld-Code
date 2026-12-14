"""
Anchor Encoder — encode each anchor scene (PIL image, or prompt→FLUX image) into
a reusable DINOv2 cond tensor plus an optional SLAT init cache.

Role in the full pipeline:
    (image/prompt) → anchor_encoder → {cond, coords, slat_init} written to disk → per-tile morph

Key invariants:
- Each anchor is encoded once; the result is written to disk (`cache_dir/<id>/`) and reused across runs
- cond tensor shape: (1, 1370, 1024) for DINOv2-L on 518x518 input
- slat_init / coords are optional: if `run_solo=True`, run one single-cond full pass
  and save the intermediate products, so later anchor tiles can reuse them without resampling

Reuse points:
- pipeline.preprocess_image, pipeline.get_cond (TRELLIS)
- pipeline.sample_sparse_structure / sample_slat for one single-cond baseline
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PIL import Image

from . import _env  # noqa: F401
from . import slat_utils


def _load_image(item: dict) -> Image.Image:
    """Take a PIL.Image from the anchor config. Accepts an in-memory PIL image or a path string.

    Force RGBA: TRELLIS `preprocess_image` inspects alpha to decide whether to run rembg. If a
    real alpha channel can be built (P/RGBA), rembg is skipped — we convert anything that is not
    RGBA via convert('RGBA'), and if alpha is all 255 we add a coarse bbox white-background cutout (PIL only).
    """
    if "image" in item and item["image"] is not None:
        img = item["image"]
        if isinstance(img, str):
            img = Image.open(img)
        # P → RGBA: PIL keeps palette transparency as alpha
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        return img
    raise ValueError(f"anchor {item.get('id')} has no image field (prompt-type anchors must be imaged by anchor_generator first)")


def encode_anchors_to_cache(
    pipeline: Any,
    anchor_configs: list[dict],
    cache_dir: str,
    seed: int = 42,
    run_solo: bool = False,
    solo_formats: tuple[str, ...] = ("gaussian",),
    solo_sampler_params: dict | None = None,
) -> dict[str, dict]:
    """Encode every anchor in anchor_configs into the cache.

    Args:
        pipeline: TRELLIS/MorphAny3D TrellisImageTo3DPipeline instance (already on cuda)
        anchor_configs: each item looks like
            {"id": "nw", "position": [0, 0],
             "image": PIL.Image | "path/to/img.png",
             "label": "anime"}
            (prompt-type anchors should already have been turned into an image field by anchor_generator)
        cache_dir: cache directory; each anchor is stored at `cache_dir/<id>/`
        seed: sampling seed
        run_solo: whether to run one single-cond full pipeline per anchor, producing slat_init + coords + gaussian_ply
        solo_formats: output formats when run_solo=True
        solo_sampler_params: overrides for sparse_structure / slat sampler params

    Returns:
        {anchor_id: {"cache_dir": str, "cond": dict, "coords": Tensor|None,
                     "slat_init": Tensor|None, "image": PIL.Image, "meta": dict}}
    """
    import torch

    cache_dir = str(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    results: dict[str, dict] = {}

    for cfg in anchor_configs:
        aid = cfg["id"]
        anchor_cache = slat_utils.cache_dir_for(cache_dir, aid)
        cond_file = Path(anchor_cache) / "cond.pt"

        img = _load_image(cfg)
        # TRELLIS preprocess: RGBA → white-bg RGB, resize to 518
        img_pre = pipeline.preprocess_image(img)

        # If the cache already exists and run_solo was not requested, skip re-encoding
        if cond_file.exists() and not run_solo:
            loaded = slat_utils.load_anchor_cache(anchor_cache, device=pipeline.device if hasattr(pipeline, "device") else "cuda")
            results[aid] = {
                "cache_dir": anchor_cache,
                "cond": loaded["cond"],
                "coords": loaded["coords"],
                "slat_init": loaded["slat_init"],
                "image": img_pre,
                "meta": loaded["meta"] or {},
            }
            continue

        with torch.no_grad():
            cond = pipeline.get_cond([img_pre])
            cond["neg_cond"] = cond["neg_cond"][:1]

        coords_tensor = None
        slat_init_feats = None

        if run_solo:
            torch.manual_seed(seed)
            ss_params = (solo_sampler_params or {}).get("sparse_structure", {})
            slat_params = (solo_sampler_params or {}).get("slat", {})
            with torch.no_grad():
                coords_tensor = pipeline.sample_sparse_structure(cond, 1, ss_params)
                slat = pipeline.sample_slat(cond, coords_tensor, slat_params)
                # Save the anchor's final Gaussian so the anchor tile can reuse it directly
                outputs = pipeline.decode_slat(slat, list(solo_formats))
                if "gaussian" in outputs:
                    g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
                    g.save_ply(os.path.join(anchor_cache, "solo.ply"))

        meta = {
            "id": aid,
            "position": cfg.get("position"),
            "label": cfg.get("label"),
            "seed": seed,
            "run_solo": run_solo,
        }
        slat_utils.save_anchor_cache(
            anchor_cache,
            cond_dict=cond,
            slat_init=slat_init_feats,
            coords=coords_tensor,
            meta=meta,
            preview=img_pre,
        )

        results[aid] = {
            "cache_dir": anchor_cache,
            "cond": {k: v for k, v in cond.items()},
            "coords": coords_tensor,
            "slat_init": slat_init_feats,
            "image": img_pre,
            "meta": meta,
        }

    return results


def _prompt_preview_image(prompt: str, label: str, width: int = 512, height: int = 512):
    """Simple text card for Lab / debug (text anchors have no reference photo)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (width, height), (24, 28, 36, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((8, 8, width - 8, height - 8), outline=(94, 177, 255, 255), width=2)
    title = f"[text] {label}"
    body = prompt.strip()
    if len(body) > 220:
        body = body[:217] + "..."
    y = 36
    draw.text((20, y), title, fill=(94, 177, 255, 255))
    y += 28
    words = body.split()
    line, lines = [], []
    for w in words:
        trial = " ".join(line + [w])
        if len(trial) > 42:
            lines.append(" ".join(line))
            line = [w]
        else:
            line.append(w)
    if line:
        lines.append(" ".join(line))
    for ln in lines[:10]:
        draw.text((20, y), ln, fill=(232, 236, 244, 255))
        y += 22
    return img


def encode_text_anchors_to_cache(
    pipeline: Any,
    anchor_configs: list[dict],
    cache_dir: str,
    seed: int = 42,
    run_solo: bool = False,
    solo_formats: tuple[str, ...] = ("gaussian",),
    solo_sampler_params: dict | None = None,
) -> dict[str, dict]:
    """Encode anchors from text prompts via TrellisTextTo3DPipeline.get_cond."""
    import torch

    cache_dir = str(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    results: dict[str, dict] = {}

    for cfg in anchor_configs:
        aid = cfg["id"]
        prompt = cfg.get("prompt") or cfg.get("text")
        if not prompt:
            raise ValueError(f"anchor {aid} requires prompt/text (text mode)")
        anchor_cache = slat_utils.cache_dir_for(cache_dir, aid)
        cond_file = Path(anchor_cache) / "cond.pt"

        if cond_file.exists() and not run_solo:
            loaded = slat_utils.load_anchor_cache(
                anchor_cache, device=pipeline.device if hasattr(pipeline, "device") else "cuda"
            )
            results[aid] = {
                "cache_dir": anchor_cache,
                "cond": loaded["cond"],
                "coords": loaded["coords"],
                "slat_init": loaded["slat_init"],
                "prompt": prompt,
                "meta": loaded["meta"] or {},
            }
            continue

        with torch.no_grad():
            cond = pipeline.get_cond([prompt])
            cond["neg_cond"] = cond["neg_cond"][:1]

        coords_tensor = None
        slat_init_feats = None
        if run_solo:
            torch.manual_seed(seed)
            ss_params = (solo_sampler_params or {}).get("sparse_structure", {})
            slat_params = (solo_sampler_params or {}).get("slat", {})
            with torch.no_grad():
                coords_tensor = pipeline.sample_sparse_structure(cond, 1, ss_params)
                slat = pipeline.sample_slat(cond, coords_tensor, slat_params)
                outputs = pipeline.decode_slat(slat, list(solo_formats))
                if "gaussian" in outputs:
                    g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
                    g.save_ply(os.path.join(anchor_cache, "solo.ply"))

        preview = _prompt_preview_image(prompt, cfg.get("label", aid))
        meta = {
            "id": aid,
            "position": cfg.get("position"),
            "label": cfg.get("label"),
            "prompt": prompt,
            "cond_mode": "text",
            "seed": seed,
            "run_solo": run_solo,
        }
        slat_utils.save_anchor_cache(
            anchor_cache,
            cond_dict=cond,
            slat_init=slat_init_feats,
            coords=coords_tensor,
            meta=meta,
            preview=preview,
        )
        results[aid] = {
            "cache_dir": anchor_cache,
            "cond": {k: v for k, v in cond.items()},
            "coords": coords_tensor,
            "slat_init": slat_init_feats,
            "prompt": prompt,
            "meta": meta,
        }
    return results
