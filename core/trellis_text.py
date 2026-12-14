"""Load TRELLIS text-to-3D pipeline (CLIP cond, txt flow models).

MorphAny3D only ships TrellisImageTo3DPipeline; text weights live in
``microsoft/TRELLIS-text-large`` with decoders borrowed from image-large.
"""

from __future__ import annotations

import json
import os
from tempfile import TemporaryDirectory
from typing import Any

from . import _env  # noqa: F401

TRELLIS_TEXT_LOCAL_DIR = os.path.join(_env.MODEL_DIR, "TRELLIS-text-large")
TRELLIS_IMAGE_LOCAL_DIR = _env.TRELLIS_LOCAL_DIR
CLIP_LOCAL_DIR = os.path.join(_env.MODEL_DIR, "clip-vit-large-patch14")

_TEXT_CKPTS = (
    "ss_flow_txt_dit_L_16l8_fp16.safetensors",
    "slat_flow_txt_dit_L_64l8p2_fp16.safetensors",
)

_IMAGE_DECODER_STEMS = (
    "ss_dec_conv3d_16l8_fp16",
    "slat_dec_gs_swin8_B_64l8gs32_fp16",
    "slat_dec_rf_swin8_B_64l8r16_fp16",
    "slat_dec_mesh_swin8_B_64l8m256c_fp16",
)

_TEXT_FLOW_STEMS = (
    "ss_flow_txt_dit_L_16l8_fp16",
    "slat_flow_txt_dit_L_64l8p2_fp16",
)


def text_weights_ready() -> bool:
    ck = os.path.join(TRELLIS_TEXT_LOCAL_DIR, "ckpts")
    for stem in ("ss_flow_txt_dit_L_16l8_fp16", "slat_flow_txt_dit_L_64l8p2_fp16"):
        if not os.path.isfile(os.path.join(ck, f"{stem}.safetensors")):
            return False
        if not os.path.isfile(os.path.join(ck, f"{stem}.json")):
            return False
    return True


def _local_text_pipeline_config() -> dict:
    """Build a hybrid manifest without modifying either checkpoint directory."""
    img_ck = os.path.abspath(os.path.join(TRELLIS_IMAGE_LOCAL_DIR, "ckpts"))
    txt_ck = os.path.abspath(os.path.join(TRELLIS_TEXT_LOCAL_DIR, "ckpts"))
    for folder, stems in ((img_ck, _IMAGE_DECODER_STEMS), (txt_ck, _TEXT_FLOW_STEMS)):
        for stem in stems:
            for ext in (".safetensors", ".json"):
                path = os.path.join(folder, stem + ext)
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"Missing TRELLIS checkpoint file: {path}")

    src = os.path.join(TRELLIS_TEXT_LOCAL_DIR, "pipeline.json")
    if os.path.isfile(src):
        with open(src) as f:
            base = json.load(f)
    else:
        raise FileNotFoundError(f"missing {src}")

    args = base["args"]
    clip_model = args.get("text_cond_model", "openai/clip-vit-large-patch14")
    if os.path.isfile(os.path.join(CLIP_LOCAL_DIR, "model.safetensors")):
        clip_model = os.path.abspath(CLIP_LOCAL_DIR)
    args["text_cond_model"] = clip_model
    args["models"] = {
        "sparse_structure_decoder": os.path.join(img_ck, "ss_dec_conv3d_16l8_fp16"),
        "sparse_structure_flow_model": os.path.join(txt_ck, "ss_flow_txt_dit_L_16l8_fp16"),
        "slat_decoder_gs": os.path.join(img_ck, "slat_dec_gs_swin8_B_64l8gs32_fp16"),
        "slat_decoder_rf": os.path.join(img_ck, "slat_dec_rf_swin8_B_64l8r16_fp16"),
        "slat_decoder_mesh": os.path.join(img_ck, "slat_dec_mesh_swin8_B_64l8m256c_fp16"),
        "slat_flow_model": os.path.join(txt_ck, "slat_flow_txt_dit_L_64l8p2_fp16"),
    }
    return {"name": "TrellisTextTo3DPipeline", "args": args}


def resolve_trellis_text_repo() -> str:
    if not text_weights_ready():
        raise RuntimeError(
            f"TRELLIS-text-large weights incomplete under {TRELLIS_TEXT_LOCAL_DIR}/ckpts. "
            f"Need: {_TEXT_CKPTS}"
        )
    return TRELLIS_TEXT_LOCAL_DIR


def _import_text_pipeline_class():
    from trellis.pipelines.trellis_text_to_3d import TrellisTextTo3DPipeline

    return TrellisTextTo3DPipeline


def load_trellis_text_pipeline() -> Any:
    """Load TrellisTextTo3DPipeline from local hybrid checkpoint layout."""
    resolve_trellis_text_repo()
    manifest = _local_text_pipeline_config()
    cls = _import_text_pipeline_class()
    # TRELLIS reads pipeline.json at load time. Keep each invocation private,
    # even when multiple runs share a read-only model cache.
    with TemporaryDirectory(prefix="anchorworld-") as pipe_dir:
        for name, path in manifest["args"]["models"].items():
            manifest["args"]["models"][name] = os.path.relpath(
                os.path.realpath(path), os.path.realpath(pipe_dir)
            )
        with open(os.path.join(pipe_dir, "pipeline.json"), "w") as f:
            json.dump(manifest, f)
        pipeline = cls.from_pretrained(pipe_dir)
    pipeline.cuda()
    return pipeline
