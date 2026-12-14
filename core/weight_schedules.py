"""
Weight Schedules — alpha time schedules, barycentric kernels, and weight-preprocessing utilities.

Uses:
- tile_grid builds spatial weights for the different interpolation modes
- multi_target_morphing applies a non-uniform alpha schedule over timesteps (optional)
"""

from __future__ import annotations

import math
from typing import Sequence


def bilinear_4corners(pos: tuple[float, float], corners: Sequence[tuple[float, float]]) -> list[float]:
    """Rectangular bilinear weights for 4 anchors.

    Corner order: [TL, TR, BL, BR] (top-left, top-right, bottom-left, bottom-right).
    Coordinate convention: pos = (x, y); x increases to the right, y increases downward.
    """
    if len(corners) != 4:
        raise ValueError("bilinear_4corners requires 4 corners")
    (x0, y0), (x1, _), (_, y1), _ = corners
    px, py = pos
    if x1 == x0 or y1 == y0:
        raise ValueError("corners degenerate to a line")
    u = (px - x0) / (x1 - x0)
    v = (py - y0) / (y1 - y0)
    u = min(max(u, 0.0), 1.0)
    v = min(max(v, 0.0), 1.0)
    w_tl = (1 - u) * (1 - v)
    w_tr = u * (1 - v)
    w_bl = (1 - u) * v
    w_br = u * v
    return [w_tl, w_tr, w_bl, w_br]


def softmax_rbf(pos: tuple[float, float], anchors: Sequence[tuple[float, float]], temperature: float = 1.0) -> list[float]:
    """exp(-d^2/T) softmax for an arbitrary number of anchors.

    Args:
        pos: (x, y)
        anchors: [(x_i, y_i), ...]
        temperature: RBF temperature. Smaller is more local; larger is smoother.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    logits = [-((pos[0] - ax) ** 2 + (pos[1] - ay) ** 2) / temperature for ax, ay in anchors]
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def normalize_and_prune(weights: Sequence[float], threshold: float = 1e-3) -> tuple[list[int], list[float]]:
    """Drop anchors below threshold and renormalize. Returns (active_indices, active_weights).

    If every weight is below threshold, fall back to argmax.
    """
    active = [(i, w) for i, w in enumerate(weights) if w >= threshold]
    if not active:
        i_max = max(range(len(weights)), key=lambda i: weights[i])
        return [i_max], [1.0]
    idx = [i for i, _ in active]
    ws = [w for _, w in active]
    s = sum(ws)
    return idx, [w / s for w in ws]
