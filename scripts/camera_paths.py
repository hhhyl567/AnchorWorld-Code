"""Camera trajectories shared by the orbit renderer and preview tools."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np


@dataclass
class Frame:
    """One-frame camera pose; the renderer only needs these three vectors."""

    eye: np.ndarray       # (3,) float32
    target: np.ndarray    # (3,) float32
    up: np.ndarray        # (3,) float32


def _y_up(world_y_up: bool = False) -> np.ndarray:
    # an unflipped TRELLIS scene peaks toward -y, so camera up is also -y.
    # After AnchorWorld ``flip_y=True`` the peak faces +y (same as render_tile_previews);
    # pass ``world_y_up=True`` in that case.
    s = 1.0 if world_y_up else -1.0
    return np.array([0.0, s, 0.0], dtype=np.float32)


def _eye_y(center_y: float, radius: float, elev_rad: float, world_y_up: bool = False) -> float:
    """Elevation offset along world vertical; + toward ``up``."""
    sign = 1.0 if world_y_up else -1.0
    return float(center_y + sign * radius * math.sin(elev_rad))


# ---------------------------------------------------------------------------
# path generators
# ---------------------------------------------------------------------------


def orbit(center: np.ndarray, size: float, frames: int,
          radius_scale: float = 1.8,
          elevation_deg: float = 45.0,
          direction: str = "cw",
          start_deg: float = 0.0,
          world_y_up: bool = False) -> List[Frame]:
    """Generate orbit camera poses. Positive elevation places the camera above the target using the configured up axis."""
    radius = max(size * radius_scale, 0.5)
    elev = math.radians(elevation_deg)
    sign = -1.0 if direction.lower() == "ccw" else 1.0
    up = _y_up(world_y_up)
    out: List[Frame] = []
    for i in range(frames):
        az = math.radians(start_deg) + sign * (2.0 * math.pi) * (i / frames)
        y = _eye_y(center[1], radius, elev, world_y_up)
        r_xz = radius * math.cos(elev)
        eye = np.array([
            center[0] + r_xz * math.cos(az),
            y,
            center[2] + r_xz * math.sin(az),
        ], dtype=np.float32)
        out.append(Frame(eye=eye, target=center.astype(np.float32), up=up))
    return out


def dolly_in(center: np.ndarray, size: float, frames: int,
             start_scale: float = 3.0,
             end_scale: float = 1.1,
             elevation_deg: float = 40.0,
             azimuth_deg: float = 30.0,
             swing_deg: float = 20.0,
             world_y_up: bool = False) -> List[Frame]:
    """Dolly in from far away, with a slight left-right swing so the path is not a stiff line.

    - distance eases (cosine ease-in-out) from start_scale*size to end_scale*size
    - azimuth swings once within azimuth_deg ± swing_deg of the center
    """
    elev = math.radians(elevation_deg)
    az_center = math.radians(azimuth_deg)
    swing = math.radians(swing_deg)
    up = _y_up(world_y_up)
    out: List[Frame] = []
    if frames <= 0:
        return out
    for i in range(frames):
        t = i / max(1, frames - 1)                   # 0..1
        ease = 0.5 - 0.5 * math.cos(t * math.pi)     # smoothstep-ish
        radius = max((start_scale + (end_scale - start_scale) * ease) * size, 0.3)
        az = az_center + swing * math.sin(2.0 * math.pi * t)
        y = _eye_y(center[1], radius, elev, world_y_up)
        r_xz = radius * math.cos(elev)
        eye = np.array([
            center[0] + r_xz * math.cos(az),
            y,
            center[2] + r_xz * math.sin(az),
        ], dtype=np.float32)
        out.append(Frame(eye=eye, target=center.astype(np.float32), up=up))
    return out


def dual_ring(center: np.ndarray, size: float, frames: int,
              radius_scale: float = 1.8,
              elev_low_deg: float = 25.0,
              elev_high_deg: float = 65.0,
              revolutions: float = 1.0,
              direction: str = "cw",
              world_y_up: bool = False) -> List[Frame]:
    """Helical orbit between two elevations: low loop, then high loop, with a smooth cross-fade."""
    radius = max(size * radius_scale, 0.5)
    sign = -1.0 if direction.lower() == "ccw" else 1.0
    up = _y_up(world_y_up)
    out: List[Frame] = []
    for i in range(frames):
        t = i / max(1, frames - 1)
        # cosine elevation: low, then high, then back — three beats
        elev_deg = elev_low_deg + (elev_high_deg - elev_low_deg) * (
            0.5 - 0.5 * math.cos(2.0 * math.pi * t)
        )
        elev = math.radians(elev_deg)
        az = sign * (2.0 * math.pi * revolutions) * t
        y = _eye_y(center[1], radius, elev, world_y_up)
        r_xz = radius * math.cos(elev)
        eye = np.array([
            center[0] + r_xz * math.cos(az),
            y,
            center[2] + r_xz * math.sin(az),
        ], dtype=np.float32)
        out.append(Frame(eye=eye, target=center.astype(np.float32), up=up))
    return out


def arc(center: np.ndarray, size: float, frames: int,
        radius_scale: float = 1.8,
        start_az_deg: float = -60.0,
        end_az_deg: float = 60.0,
        elevation_deg: float = 45.0,
        target_drift: float = 0.0,
        world_y_up: bool = False) -> List[Frame]:
    """Half-moon arc: azimuth eases from start to end and does not close.

    target_drift in [0,1]: the end target rises along world-up by drift * size.
    """
    elev = math.radians(elevation_deg)
    a0 = math.radians(start_az_deg)
    a1 = math.radians(end_az_deg)
    radius = max(size * radius_scale, 0.5)
    up = _y_up(world_y_up)
    out: List[Frame] = []
    drift_sign = 1.0 if world_y_up else -1.0
    for i in range(frames):
        t = i / max(1, frames - 1)
        ease = 0.5 - 0.5 * math.cos(t * math.pi)
        az = a0 + (a1 - a0) * ease
        y = _eye_y(center[1], radius, elev, world_y_up)
        r_xz = radius * math.cos(elev)
        eye = np.array([
            center[0] + r_xz * math.cos(az),
            y,
            center[2] + r_xz * math.sin(az),
        ], dtype=np.float32)
        tgt = center.astype(np.float32).copy()
        tgt[1] += drift_sign * target_drift * size * ease
        out.append(Frame(eye=eye, target=tgt, up=up))
    return out


def spline(center: np.ndarray, size: float, frames: int,
           control_points: List[tuple] | None = None,
           closed: bool = True,
           world_y_up: bool = False) -> List[Frame]:
    """Catmull-Rom spline through (az_deg, elev_deg, radius_scale) control points.

    Default control_points follow a three-part curve: "low-far -> high-near -> level side flight";
    closed=True joins the ends so the video loops seamlessly.
    """
    if control_points is None:
        # default camera language: low-wide establishing -> top overview -> level side flight -> opposite side -> back to origin
        control_points = [
            (0.0,    5.0,  2.8),
            (90.0,   45.0, 1.6),
            (180.0,  15.0, 2.0),
            (270.0,  35.0, 1.6),
        ]
    cps = [(math.radians(a), math.radians(e), r) for (a, e, r) in control_points]
    n = len(cps)
    if n < 2:
        raise ValueError("spline needs at least 2 control points")
    up = _y_up(world_y_up)
    out: List[Frame] = []

    def sample(seg_t: float, p0, p1, p2, p3):
        # Catmull-Rom (tension 0.5)
        t = seg_t
        t2 = t * t
        t3 = t2 * t
        vals = []
        for k in range(3):  # interpolate az / elev / radius separately
            a, b, c, d = p0[k], p1[k], p2[k], p3[k]
            v = 0.5 * ((2 * b) + (-a + c) * t
                      + (2 * a - 5 * b + 4 * c - d) * t2
                      + (-a + 3 * b - 3 * c + d) * t3)
            vals.append(v)
        return vals

    total_segs = n if closed else (n - 1)
    for i in range(frames):
        u = (i / frames) * total_segs if closed else (i / max(1, frames - 1)) * total_segs
        seg = int(math.floor(u)) % total_segs
        seg_t = u - math.floor(u)
        if closed:
            p0 = cps[(seg - 1) % n]
            p1 = cps[seg % n]
            p2 = cps[(seg + 1) % n]
            p3 = cps[(seg + 2) % n]
        else:
            p0 = cps[max(0, seg - 1)]
            p1 = cps[seg]
            p2 = cps[min(n - 1, seg + 1)]
            p3 = cps[min(n - 1, seg + 2)]
        az, elev, rscale = sample(seg_t, p0, p1, p2, p3)
        radius = max(rscale * size, 0.3)
        y = _eye_y(center[1], radius, elev, world_y_up)
        r_xz = radius * math.cos(elev)
        eye = np.array([
            center[0] + r_xz * math.cos(az),
            y,
            center[2] + r_xz * math.sin(az),
        ], dtype=np.float32)
        out.append(Frame(eye=eye, target=center.astype(np.float32), up=up))
    return out


def top_down(center: np.ndarray, size: float, frames: int,
             radius_scale: float = 1.4,
             elevation_deg: float = 70.0,
             direction: str = "cw",
             start_deg: float = 0.0,
             world_y_up: bool = False) -> List[Frame]:
    """Top-down ring: a high-elevation specialization of `orbit`.

    The default 70 deg is almost "looking down from above", with enough tilt to keep a 3D
    read (a pure 90 deg top-down collapses to a 2D plan). Radius is pulled in to 1.4x, because
    a top view can frame a wider scene from closer in.
    """
    return orbit(center, size, frames,
                 radius_scale=radius_scale,
                 elevation_deg=elevation_deg,
                 direction=direction,
                 start_deg=start_deg,
                 world_y_up=world_y_up)


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


PathFn = Callable[..., List[Frame]]

PATHS: Dict[str, PathFn] = {
    "orbit": orbit,
    "dolly_in": dolly_in,
    "dual_ring": dual_ring,
    "arc": arc,
    "spline": spline,
    "top_down": top_down,
}


def make_path(name: str, center: np.ndarray, size: float, frames: int, **kw) -> List[Frame]:
    """Dispatch by name to a path generator. Unknown name raises ValueError."""
    if name not in PATHS:
        raise ValueError(f"unknown camera path: {name!r}. available: {list(PATHS)}")
    fn = PATHS[name]
    # Forward only kwargs the function accepts; ignore the rest so a pile of CLI Nones does not crash it
    import inspect
    sig = inspect.signature(fn)
    accepted = {k: v for k, v in kw.items()
                if k in sig.parameters and v is not None}
    return fn(center, size, frames, **accepted)
