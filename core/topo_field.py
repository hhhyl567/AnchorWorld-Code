"""TopoField (L1): a deterministic conditioning field for global continuous elements, plus tubular feathering (training-free).

Difference from ``core/topology_cond.py`` (per-window CLIP-vision encoding):
    This module does not rely on a window's "visual understanding" of the map. It parses the class map
    into a filament-network band mask and builds a soft weight field ``w_f(x) ∈ [0,1]`` in **world coordinates**
    (band center = 1, feathered to 0 outside the band).
    Each class of continuous element is given one text prompt, encoded into a cond of the same shape as an anchor,
    as a "continuous-element channel" alongside anchor conditioning. Sampling velocity is a deterministic convex mix inside the band:

        v(x) = (1 − w_f(x)) · v_world(x) + w_f(x) · v_f(x)

The same world point gets mathematically identical weights and conditions in every window, which removes the
§0.21 "per-window mode pick". The shared latent therefore grows into a continuous band along the whole filament
network. Multiple classes (road / river / …) match the map by color; white is background.

Map → world: the square map covers the planar world ``[0, S] × [0, S]``; with ``flip_y``
world y is reversed so the top of the image matches the top of the ``top`` preview (large grid iy).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import torch

import numpy as np
from PIL import Image

# Common color names → RGB (0–1)
_NAMED_COLORS = {
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
    "blue": (0.0, 0.0, 1.0),
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 0.6, 0.0),
}


def _resolve_color(spec: Any) -> np.ndarray:
    """Color spec (name or RGB list) → float RGB array in [0,1]."""
    if isinstance(spec, str):
        key = spec.lower()
        if key not in _NAMED_COLORS:
            raise ValueError(f"unknown color name {spec!r}; use one of {sorted(_NAMED_COLORS)}")
        return np.asarray(_NAMED_COLORS[key], dtype=np.float64)
    rgb = np.asarray(spec, dtype=np.float64).reshape(3)
    if rgb.max() > 1.5:  # 0–255 input
        rgb = rgb / 255.0
    return rgb.clip(0.0, 1.0)


def parse_filament_map(
    image_path: str,
    classes: Sequence[dict],
    *,
    feather_frac: float = 0.012,
    color_tol: float = 0.25,
) -> dict:
    """Parse a labeled filament map into per-class soft weight images.

    Args:
        image_path: map image; background is white.
        classes: per-class dicts ``{"name", "color", "prompt"}``. ``color`` may
            be a name or RGB (0–255 or 0–1). Overlapping classes are allowed.
        feather_frac: outside-band feather width as a fraction of the map edge.
        color_tol: mean-channel distance threshold for color membership.

    Returns:
        ``{"size": (W,H), "weights": [H,W float], "classes": [resolved dict]}``.
        Weight is 1 inside the band and fades linearly to 0 across the feather.
    """
    from scipy.ndimage import distance_transform_edt

    if not classes:
        raise ValueError("topo_field requires at least one class")
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float64) / 255.0  # [H,W,3]
    h, w = arr.shape[:2]
    feather_px = max(1.0, float(feather_frac) * max(h, w))

    weights = []
    resolved = []
    for cls in classes:
        target = _resolve_color(cls.get("color", "black"))
        dist_c = np.mean(np.abs(arr - target[None, None, :]), axis=-1)
        band = dist_c <= float(color_tol)
        if not bool(band.any()):
            print(f"[topo_field] warning: class {cls.get('name')!r} matched no pixels")
        # Distance (px) from each outside pixel to the band.
        out_dist = distance_transform_edt(~band)
        soft = np.where(band, 1.0, np.clip(1.0 - out_dist / feather_px, 0.0, 1.0))
        weights.append(soft.astype(np.float32))
        resolved.append(
            {
                "name": str(cls.get("name", "filament")),
                "color": target.tolist(),
                "appearance": cls.get("appearance", target.tolist()),
                "prompt": cls.get("prompt"),
                "image": cls.get("image"),
                "image_mode": cls.get("image_mode"),
                "image_stage": cls.get("image_stage"),
                "by_anchor": cls.get("by_anchor"),
            }
        )

    return {"size": (w, h), "weights": weights, "classes": resolved, "image": image_path}


class FilamentField:
    """Sample per-class filament weights at world planar points.

    The square map covers the planar world ``[0, extent] × [0, extent]``.
    """

    def __init__(self, parsed: dict, *, extent: float, flip_y: bool = True):
        self.extent = float(extent)
        self.flip_y = bool(flip_y)
        self.size = parsed["size"]  # (W,H)
        self.weights = parsed["weights"]
        self.classes = parsed["classes"]
        if self.extent <= 0:
            raise ValueError("extent must be > 0")

    def _world_to_pixel(self, planar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(planar, dtype=np.float64)
        frac = np.clip(p / self.extent, 0.0, 1.0)
        u = frac[..., 0] * (self.size[0] - 1)
        if self.flip_y:
            v = (1.0 - frac[..., 1]) * (self.size[1] - 1)
        else:
            v = frac[..., 1] * (self.size[1] - 1)
        return u, v

    def at_points(self, planar: np.ndarray) -> np.ndarray:
        """Weights ``[N, F]`` at world planar points (bilinear)."""
        from scipy.ndimage import map_coordinates

        u, v = self._world_to_pixel(planar)
        out = np.stack(
            [
                map_coordinates(w, [v, u], order=1, mode="nearest")
                for w in self.weights
            ],
            axis=-1,
        )
        return out.astype(np.float32)

    def on_grid(self, grid0: np.ndarray, grid1: np.ndarray) -> np.ndarray:
        """Weights ``[G0, G1, F]`` at meshgrid coordinate arrays."""
        planar = np.stack(np.broadcast_arrays(grid0, grid1), axis=-1)
        return self.at_points(planar.reshape(-1, 2)).reshape(*grid0.shape, -1)

    def save_debug_overlay(self, out_path: str) -> None:
        """Draw the parsed soft bands on white, for cache/debug inspection."""
        vis = np.ones((self.size[1], self.size[0], 3), dtype=np.float32)
        for soft, cls in zip(self.weights, self.classes):
            col = np.asarray(cls["color"], dtype=np.float32)
            vis = vis * (1.0 - soft[..., None]) + col[None, None] * soft[..., None]
        Image.fromarray((vis.clip(0, 1) * 255).astype(np.uint8)).save(out_path)


def skeleton_distance_weights(
    image_path: str,
    target_color: Any,
    planar: np.ndarray,
    *,
    extent: float,
    flip_y: bool = True,
    half_width: float,
    shoulder: float,
    color_tol: float = 0.25,
    width_from_ink: bool = False,
    width_scale: float = 1.0,
    min_half_width: float = 0.0,
) -> np.ndarray:
    """Filament weight from distance to the band skeleton, independent of ink.

    The band is skeletonized and the soft weight is 1 within ``half_width``
    world VOXELS of the skeleton, then ramps linearly to 0 across
    ``shoulder`` voxels. ``planar`` is given in world units over the square
    map ``[0, extent] × [0, extent]``.

    When ``width_from_ink=True``, replace the global ``half_width`` with the **local ink half-width**:
    the band-mask distance transform evaluated on the skeleton (nearest skeleton pixel, propagated per pixel) × ``width_scale``.
    How thick the ink is drawn is how thick the 3D band is, including bands whose width varies. Class-agnostic.
    ``min_half_width`` (voxels) floors the ink half-width: a sub-voxel thin line's band core is
    unresolvable on the 64 voxels/cell compose grid, so geometry compose comes out empty while appearance
    still paints; recommend ≥2.5. 0 = no floor.

    Returns:
        ``[N]`` float32 weights in [0,1].
    """
    from scipy.ndimage import distance_transform_edt, map_coordinates
    from skimage.morphology import skeletonize

    arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float64) / 255.0
    h, w = arr.shape[:2]
    target = _resolve_color(target_color)
    band = np.mean(np.abs(arr - target[None, None, :]), axis=-1) <= float(color_tol)
    skel = skeletonize(band)
    d_px, skel_idx = distance_transform_edt(~skel, return_indices=True)
    # Map pixels per world voxel: the map edge covers `extent` world units,
    # each world unit spans 64 voxels. The /64 is the voxel resolution.
    px_per_wvox = (max(h, w) / float(extent)) / 64.0
    d_wvox = d_px / px_per_wvox
    if width_from_ink:
        # Local ink half-width (pixels): band-mask distance transform at the nearest skeleton pixel
        ink_hw_px = distance_transform_edt(band)
        hw_wvox = ink_hw_px[skel_idx[0], skel_idx[1]] / px_per_wvox * float(width_scale)
        if min_half_width > 0.0:
            hw_wvox = np.maximum(hw_wvox, float(min_half_width))
    else:
        hw_wvox = float(half_width)
    w_img = np.clip(
        1.0 - (d_wvox - hw_wvox) / float(shoulder), 0.0, 1.0
    )

    p = np.asarray(planar, dtype=np.float64)
    frac = np.clip(p / float(extent), 0.0, 1.0)
    u = frac[..., 0] * (w - 1)
    if flip_y:
        v = (1.0 - frac[..., 1]) * (h - 1)
    else:
        v = frac[..., 1] * (h - 1)
    w0 = map_coordinates(w_img, [v, u], order=1, mode="nearest")
    return np.clip(w0, 0.0, 1.0).astype(np.float32)


_CLIP_VISION_CACHE: dict = {}


def encode_image_cond(
    image_path: str,
    *,
    device,
    mode: str = "patch",
    ref: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Encode a reference image into a cond token sequence with the CLIP vision tower.

    The SLAT/SS DiT conditioning channel of text-xlarge is the CLIP ViT-L/14 text tower
    (cond_channels=768, text cond = [1,77,768] last_hidden_state).
    The vision tower's last_hidden_state is 1024-d and must pass through **visual_projection**
    (CLIP joint-space projection) down to 768-d before it enters the same cond slot.

    mode:
    - ``patch``: project every patch token [1,257,768] (original behavior).
    - ``cls``: take only the CLS token [1,1,768] (one global semantic vector).
    - ``norm``: z-score the patch tokens to the global mean/variance of ``ref`` (a text cond).
      Measured image-token L2 norms are ~9 while text is ~28-37, so a raw inject is OOD;
      after normalization the distribution matches the text-cond manifold. ``ref`` is usually the
      null-text cond (generic, no extra prompt).
    """
    import torch
    from transformers import CLIPModel, CLIPImageProcessor

    from .trellis_text import CLIP_LOCAL_DIR

    if mode not in ("patch", "cls", "norm"):
        raise ValueError(f"unknown image cond mode: {mode}")
    if mode == "norm" and ref is None:
        raise ValueError("image cond mode 'norm' requires a text cond ref")

    if "model" not in _CLIP_VISION_CACHE:
        src = CLIP_LOCAL_DIR
        if not os.path.isfile(os.path.join(src, "model.safetensors")):
            raise FileNotFoundError(f"CLIP weights missing: {src}")
        _CLIP_VISION_CACHE["processor"] = CLIPImageProcessor.from_pretrained(src)
        _CLIP_VISION_CACHE["model"] = CLIPModel.from_pretrained(src).cuda().eval()
    proc = _CLIP_VISION_CACHE["processor"]
    model = _CLIP_VISION_CACHE["model"]
    img = Image.open(image_path).convert("RGB")
    with torch.no_grad():
        out = model.vision_model(**proc(img, return_tensors="pt").to("cuda"))
        feats = model.visual_projection(out.last_hidden_state)  # [1,257,1024]→[1,257,768]
    feats = feats.to(device)
    if mode == "cls":
        return feats[:, :1]
    if mode == "norm":
        return (feats - feats.mean()) / feats.std() * ref.std() + ref.mean()
    return feats


def build_class_cond_dict(pipeline, cls: dict, *, device) -> dict:
    """One class's ``{"cond","neg_cond"}`` — image cond when the class supplies ``image``, otherwise text.

    The neg side of an image cond reuses the text tower's null cond (the CFG negative side depends only on the unconditional prior).
    geo_compose / dual_blend class_conds and build_filament_conds share this entry point,
    so image cond is not wired through only one path.

    A class may pick the image-token injection shape with ``image_mode`` (``patch`` default /
    ``cls`` / ``norm`` distribution alignment / ``mix`` concatenated with the prompt's text tokens;
    ``mix`` requires the class to also supply ``prompt``).

    A class may also decouple stages with ``image_stage`` (an image condition for SS
    collapses the donor geometry/polarity band; only the appearance stage should absorb the reference image's tone):
    - ``both`` (default): SS donor and SLAT appearance both use the image cond;
    - ``slat``: this function (the SS side) falls back to the text prompt, and the image cond enters only SLAT —
      the class must also supply ``prompt``;
    - ``ss``: only SS uses the image cond, SLAT uses text (the symmetric setting, reserved for completeness).
    """
    image_stage = str(cls.get("image_stage") or "both")
    if image_stage not in ("both", "slat", "ss"):
        raise ValueError(f"unknown image_stage: {image_stage}")
    if cls.get("image") and image_stage != "slat":
        mode = str(cls.get("image_mode") or "patch")
        null = pipeline.get_cond([""])
        ref = null["cond"].to(device)
        if mode == "mix":
            prompt = cls.get("prompt")
            if not prompt:
                raise ValueError(
                    f"filament class {cls.get('name')!r}: image_mode 'mix' requires a prompt"
                )
            rc = pipeline.get_cond([prompt])
            img = encode_image_cond(cls["image"], device=device, mode="norm", ref=ref)
            import torch

            cond = torch.cat([rc["cond"].to(device), img], dim=1)
        else:
            cond = encode_image_cond(cls["image"], device=device, mode=mode, ref=ref)
        neg = null["neg_cond"].to(device)
        return {"cond": cond, "neg_cond": neg}
    if cls.get("image") and not cls.get("prompt"):
        raise ValueError(
            f"filament class {cls.get('name')!r}: image_stage 'slat' requires a prompt"
            " (SS geometry stays text-driven; image only feeds SLAT appearance)"
        )
    rc = pipeline.get_cond([cls.get("prompt")])
    return {"cond": rc["cond"].to(device), "neg_cond": rc["neg_cond"].to(device)}


def build_filament_conds(pipeline, parsed: dict, *, device) -> list:
    """Encode each filament class cond ``[1,T,D]`` — a text prompt or a reference image.

    When the class config supplies ``image``, encode the reference image with the CLIP vision tower (768-d, same slot as text cond);
    otherwise ``prompt`` goes through the text tower. The two may be mixed (each class chooses). ``image_mode``
    has the same meaning as in ``build_class_cond_dict`` (patch/cls/norm/mix);
    when ``image_stage="ss"`` this function (the SLAT appearance side) falls back to the text prompt.
    """
    conds = []
    for cls in parsed["classes"]:
        image = cls.get("image")
        prompt = cls.get("prompt")
        image_stage = str(cls.get("image_stage") or "both")
        if image and image_stage == "ss":
            image = None
        if image:
            mode = str(cls.get("image_mode") or "patch")
            ref = None
            if mode in ("norm", "mix"):
                ref = pipeline.get_cond([""])["cond"].to(device)
            if mode == "mix":
                if not prompt:
                    raise ValueError(
                        f"filament class {cls.get('name')!r}: image_mode 'mix' requires a prompt"
                    )
                text_cond = pipeline.get_cond([prompt])["cond"].to(device)
                img = encode_image_cond(image, device=device, mode="norm", ref=ref)
                import torch

                conds.append(torch.cat([text_cond, img], dim=1))
                continue
            conds.append(encode_image_cond(image, device=device, mode=mode, ref=ref))
            continue
        if not prompt:
            # Modes such as "joint" supply only per-anchor prompts, no generic one.
            conds.append(None)
            continue
        cond = pipeline.get_cond([prompt])
        conds.append(cond["cond"].to(device))
    return conds


def save_filament_cache(out_dir: str, parsed: dict, field: FilamentField, conds: list) -> None:
    import torch

    cache_dir = os.path.join(out_dir, "cache", "filament")
    os.makedirs(cache_dir, exist_ok=True)
    for i, (cls, c) in enumerate(zip(parsed["classes"], conds)):
        if c is None:
            continue
        torch.save(c.detach().cpu(), os.path.join(cache_dir, f"cond_{i}_{cls['name']}.pt"))
    overlay = os.path.join(out_dir, "debug", "filament_field.png")
    os.makedirs(os.path.dirname(overlay), exist_ok=True)
    field.save_debug_overlay(overlay)


class OffsetField:
    """Sample a planar weight field inside a bounded subregion of the world. Coordinates outside the valid extent get zero weight."""

    def __init__(self, base, *, offset: float, extent: float):
        self.base = base
        self.offset = float(offset)
        self.extent = float(extent)

    def at_points(self, planar):
        p = np.asarray(planar, dtype=np.float64).reshape(-1, 2)
        q = p - self.offset
        inside = (q >= 0.0).all(axis=1) & (q < self.extent).all(axis=1)
        out = np.asarray(
            self.base.at_points(np.clip(q, 0.0, self.extent)), dtype=np.float32
        ).reshape(len(p), -1)
        out[~inside] = 0.0
        return out


class DenseWeightField:
    """Dense voxel-grid adapter of the ``FilamentField`` interface (for v9 geo_compose concept SS).

    ``w_grid`` is the soft weight defined on world voxel grid points ``(x, y)`` (planar unit = voxel×1/64, the
    **same field** compose / SMC score with — the compose side evaluates ``skeleton_distance_weights``
    on integer grid points). ``at_points(planar)`` takes planar coordinates in world units
    (planar = voxel × voxel_to_world), samples bilinearly, and returns ``[N,1]``,
    so the SS-side mix field matches the compose/score field pointwise (no second resampling).
    """

    def __init__(self, w_grid, *, voxel_to_world: float, w_power: float = 1.0):
        self.w_grid = np.asarray(w_grid, dtype=np.float64)
        if self.w_grid.ndim != 2:
            raise ValueError(f"w_grid must be [X,Y], got {self.w_grid.shape}")
        if voxel_to_world <= 0:
            raise ValueError("voxel_to_world must be > 0")
        self.voxel_to_world = float(voxel_to_world)
        self.w_power = float(w_power)

    def at_points(self, planar) -> np.ndarray:
        """``[N,2]`` world planar coordinates → ``[N,1]`` float32 weights."""
        from scipy.ndimage import map_coordinates

        p = np.asarray(planar, dtype=np.float64).reshape(-1, 2) / self.voxel_to_world
        w0 = map_coordinates(
            self.w_grid, [p[:, 0], p[:, 1]], order=1, mode="nearest"
        )
        w = np.clip(w0, 0.0, 1.0)
        if self.w_power != 1.0:
            w = w ** self.w_power
        return w.reshape(-1, 1).astype(np.float32)
