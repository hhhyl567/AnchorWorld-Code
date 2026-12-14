"""
Anchor Generator — generate anchor images from a prompt plus a structure reference with FLUX + ControlNet.
Several anchors share structure (camera view, scene layout) and differ only in style.

Role in the full pipeline:
    prompt + control_ref → anchor_generator → PIL.Image → anchor_encoder

Key invariants:
- 4 anchors use the same depth/canny map plus their own style prompt, so the output structure matches
- With no control_ref, fall back to a pure FLUX prompt (structure then disagrees, and morphing quality drops)
- If anchor_config already provides an image, skip this module

Dependency policy (soft deps; import failure falls back):
- Prefer `FluxControlNetPipeline` in `diffusers` + `Shakker-Labs/FLUX.1-dev-ControlNet-Depth`
- Fallback: Base_code/ControlNet + SD1.5 (weaker style fidelity, simpler deps)
- If neither is available: raise RuntimeError and let the user supply an image

Reuse points:
- Base_code/ControlNet/annotator/midas extracts depth
- Base_code/ControlNet/annotator/canny extracts canny
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from . import _env  # noqa: F401

# label→RGB palette shared with pipeline/dry_run.py. The stub branch and dry-run use the same one,
# so prompt-anchor stub images and dry-run composite tiles match in color and are easier to compare.
LABEL_COLORS: dict[str, tuple[float, float, float]] = {
    "electronic":     (0.15, 0.85, 1.00),  # cyan neon
    "anime":          (1.00, 0.55, 0.75),  # pink
    "remote-sensing": (0.30, 0.55, 0.25),  # olive
    "medieval":       (0.75, 0.55, 0.35),  # tan
}


def _label_color(label: str | None) -> tuple[float, float, float]:
    if label and label in LABEL_COLORS:
        return LABEL_COLORS[label]
    if not label:
        return (0.6, 0.6, 0.6)
    h = hashlib.md5(label.encode()).digest()
    return (h[0] / 255.0, h[1] / 255.0, h[2] / 255.0)


def _load_image(ref) -> Image.Image:
    if isinstance(ref, str):
        return Image.open(ref).convert("RGB")
    return ref.convert("RGB")


def _stub_anchor_image(
    prompt: str,
    style_label: str,
    width: int = 512,
    height: int = 512,
    seed: int = 42,
    control_reference: Optional[Image.Image | str] = None,
) -> Image.Image:
    """Generate a synthetic anchor using the control image as a depth proxy, or a radial alpha mask when no image is supplied."""
    rgb = np.array(_label_color(style_label), dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cy, cx = height / 2, width / 2
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (min(width, height) / 2)

    depth = None
    if control_reference is not None:
        try:
            ref_img = _load_image(control_reference).convert("L").resize(
                (width, height), Image.BILINEAR
            )
            depth = np.asarray(ref_img, dtype=np.float32) / 255.0  # [H,W] in [0,1]
        except Exception:
            depth = None

    if depth is not None:
        # Brighter depth = closer, more saturated color; darker = farther, faded toward light gray
        # A small per-anchor jitter so the four images are not identical (otherwise morph has nothing to do)
        jitter = 0.05 * rng.standard_normal((height, width)).astype(np.float32)
        d = np.clip(depth + jitter, 0.0, 1.0)[..., None]
        base = d * rgb[None, None, :] + (1.0 - d) * np.array([0.85, 0.85, 0.85])
        # Alpha follows depth too: foreground opaque, background transparent — the four anchor silhouettes match
        alpha_mask = np.clip(1.15 * depth - 0.05, 0.0, 1.0)
    else:
        # No control_reference: fall back to the radial gradient
        alpha_color = np.clip(1.0 - 0.6 * r, 0.0, 1.0)[..., None]
        base = alpha_color * rgb[None, None, :] + (1 - alpha_color) * np.array([0.85, 0.85, 0.85])
        alpha_mask = np.clip(1.4 - 1.4 * r, 0.0, 1.0)  # r=0→1, r=1→0

    # Diagonal stripes: give the encoder a little texture
    stripes = 0.08 * np.sin(4 * np.pi * (yy + xx) / max(width, height))[..., None]
    # noise
    noise = 0.05 * rng.standard_normal((height, width, 1)).astype(np.float32)
    arr = np.clip(base + stripes + noise, 0.0, 1.0)
    rgb_u8 = (arr * 255).astype(np.uint8)

    alpha_u8 = (alpha_mask * 255).astype(np.uint8)
    rgba = np.concatenate([rgb_u8, alpha_u8[..., None]], axis=-1)
    img = Image.fromarray(rgba, mode="RGBA")
    # Stamp the label text at the center so a person can check it
    draw = ImageDraw.Draw(img)
    text = f"{style_label}\n[stub]"
    try:
        draw.text((width // 2 - 40, height // 2 - 8), text, fill=(0, 0, 0, 255))
    except Exception:
        pass
    return img


def extract_control_map(reference_rgb, control_type: str = "depth") -> Image.Image:
    """Extract a control map (depth / canny / hed) from an RGB reference.

    Args:
        reference_rgb: PIL image or path
        control_type: "depth" | "canny" | "hed"

    Returns:
        control map PIL.Image (grayscale false color)
    """
    if os.environ.get("SMW_ANCHOR_STUB"):
        # Stand-in when midas / depth-anything weights are missing: use the grayscale image as depth.
        # TRELLIS only cares about structure; luminance already approximates the depth ordering.
        return _load_image(reference_rgb).convert("L").convert("RGB")

    img = _load_image(reference_rgb)
    arr = np.asarray(img)

    if control_type == "depth":
        try:
            from annotator.midas import MidasDetector  # type: ignore
            detector = MidasDetector()
            depth, _ = detector(arr)
            return Image.fromarray(depth)
        except Exception:
            # Fallback: diffusers Depth-Anything
            try:
                from transformers import pipeline as hf_pipeline  # type: ignore
                pipe = hf_pipeline("depth-estimation", model="LiheYoung/depth-anything-small-hf")
                out = pipe(img)
                depth = out["depth"]
                return depth.convert("RGB")
            except Exception as e:
                raise RuntimeError(f"depth extraction failed: neither the ControlNet annotator nor depth-anything is available: {e}")
    elif control_type == "canny":
        try:
            from annotator.canny import CannyDetector  # type: ignore
            detector = CannyDetector()
            canny = detector(arr, 100, 200)
            return Image.fromarray(canny).convert("RGB")
        except Exception:
            import cv2

            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            canny = cv2.Canny(gray, 100, 200)
            return Image.fromarray(canny).convert("RGB")
    elif control_type == "hed":
        try:
            from annotator.hed import HEDdetector  # type: ignore
            detector = HEDdetector()
            hed = detector(arr)
            return Image.fromarray(hed).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"HED annotator unavailable: {e}")
    else:
        raise ValueError(f"unknown control_type: {control_type}")


def _build_prompt(prompt: str, style_label: str, *, raw: bool = False) -> str:
    # The caller supplies the whole scene text. This module does not append a prompt template.
    _ = (style_label, raw)
    return prompt.strip()


def _load_flux_pipeline(cls, model_id: str, **kwargs):
    """Load a FLUX pipeline; try local_files_only=True first (HF cache), then fall back to the network.
    If the network is down (huggingface.co unreachable), raise a clear error instead of hanging.
    """
    try:
        return cls.from_pretrained(model_id, local_files_only=True, **kwargs)
    except (OSError, FileNotFoundError) as e_local:
        try:
            return cls.from_pretrained(model_id, **kwargs)
        except Exception as e_net:
            hf_home = os.environ.get("HF_HOME", "~/.cache/huggingface")
            raise RuntimeError(
                f"FLUX pipeline '{model_id}' not cached locally and network fetch failed.\n"
                f"  local_files_only error: {e_local}\n"
                f"  network fetch error: {e_net}\n"
                f"Options: (a) SMW_ANCHOR_STUB=1 to use fallback stub, "
                f"(b) hf auth login && huggingface-cli download {model_id} --cache-dir {hf_home}."
            ) from e_net


def _load_flux_ctrl_model(cls, model_id: str, **kwargs):
    """Same as _load_flux_pipeline, for FluxControlNetModel."""
    return _load_flux_pipeline(cls, model_id, **kwargs)


def generate_anchor_image(
    prompt: str,
    style_label: str,
    control_reference: Optional[Image.Image | str] = None,
    control_type: str = "depth",
    seed: int = 42,
    width: int = 512,
    height: int = 512,
    num_steps: int = 25,
    guidance_scale: float = 3.5,
    controlnet_conditioning_scale: float = 0.6,
    model_id: str = "black-forest-labs/FLUX.1-dev",
    controlnet_id: str = "Shakker-Labs/FLUX.1-dev-ControlNet-Depth",
    raw_prompt: bool = False,
) -> Image.Image:
    """Call FLUX + ControlNet to generate a structurally consistent, style-specific anchor image.

    Args:
        prompt: content description
        style_label: style tag ("electronic" | "anime" | "remote-sensing" | "medieval")
        control_reference: RGB reference or an already-extracted control map; None falls back to pure FLUX
        control_type: extraction type (when control_reference is RGB)
        seed, width, height, num_steps, guidance_scale: FLUX sampling parameters
        controlnet_conditioning_scale: ControlNet guidance strength
        model_id, controlnet_id: HuggingFace model IDs

    Returns:
        PIL.Image of size (width, height)
    """
    if os.environ.get("SMW_ANCHOR_STUB"):
        # Do not import FLUX / diffusers, and do not download weights.
        # if control_reference is given, the stub uses it as a depth proxy so anchors that share
        # a control_reference share structure (silhouettes coincide; only the palette differs).
        return _stub_anchor_image(prompt, style_label, width, height, seed,
                                   control_reference=control_reference)

    import torch

    full_prompt = _build_prompt(prompt, style_label, raw=raw_prompt)
    generator = torch.Generator("cuda").manual_seed(int(seed))

    # With a control_reference: use FluxControlNetPipeline
    if control_reference is not None:
        try:
            from diffusers import FluxControlNetPipeline  # type: ignore
            from diffusers.models import FluxControlNetModel  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "diffusers>=0.30 is required for FluxControlNetPipeline; pip install -U diffusers"
            ) from e

        # Preprocess the control image
        if isinstance(control_reference, str) and os.path.exists(control_reference):
            ctrl_img = Image.open(control_reference).convert("RGB")
        elif isinstance(control_reference, Image.Image):
            ctrl_img = control_reference.convert("RGB")
        else:
            raise ValueError("unsupported control_reference type")

        # If ctrl_img looks like an RGB photo (not depth/canny), extract the control map first
        # Simple heuristic: if the control type is not "depth"/"canny", assume it is already a map
        if control_type in ("depth", "canny", "hed"):
            # heuristic: 3 channels with a large std spread → it is a photo and needs extraction
            arr = np.asarray(ctrl_img)
            if arr.ndim == 3 and arr.shape[-1] == 3:
                # If the 3 channels are identical (grayscale false color), skip extraction
                if not (arr[..., 0] == arr[..., 1]).all() or not (arr[..., 1] == arr[..., 2]).all():
                    ctrl_img = extract_control_map(ctrl_img, control_type)
        ctrl_img = ctrl_img.resize((width, height), Image.BILINEAR)

        cn = _load_flux_ctrl_model(FluxControlNetModel, controlnet_id, torch_dtype=torch.bfloat16)
        pipe = _load_flux_pipeline(
            FluxControlNetPipeline, model_id, controlnet=cn, torch_dtype=torch.bfloat16
        )
        pipe.to("cuda")

        out = pipe(
            prompt=full_prompt,
            control_image=ctrl_img,
            controlnet_conditioning_scale=controlnet_conditioning_scale,
            width=width,
            height=height,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
        return out

    # No control_reference: pure FLUX
    try:
        from diffusers import FluxPipeline  # type: ignore
    except ImportError as e:
        raise RuntimeError("diffusers>=0.30 is required for FluxPipeline") from e

    pipe = _load_flux_pipeline(FluxPipeline, model_id, torch_dtype=torch.bfloat16)
    try:
        pipe.enable_model_cpu_offload()
    except Exception:
        pipe.to("cuda")
    out = pipe(
        prompt=full_prompt,
        width=width,
        height=height,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    ).images[0]
    try:
        del pipe
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return out
