"""Twisted SMC (Feynman–Kac sequential Monte Carlo) for concept SS sampling (training-free).

Replaces concept_screen's blind rejection sampling: K particles run rectified-flow
Euler in parallel on the batch axis. At intermediate times the predicted x̂0 = x_t − t·v̂ is taken from the flow state,
densified and decoded to occupancy, then particle weights are twisted by a
**soft in-band growth-coverage score** s∈[0,1]
``w_i ∝ exp(β·(s_i − max s))``. When the effective sample size is too small, systematic resampling copies high-score particles.
Mathematically this converges to the tilted distribution ``p(x)·exp(β·s(x))``.

Hard generality constraint: the score depends only on the map band field (the same criterion and the same parameters as
``core.topo_compose.band_growth_coverage``), with no per-concept-class special case; no gradients anywhere.

This module is a set of pure functions, for unit tests; the sampling-loop hook lives in the
``smc`` argument of
``core/anchorworld/world_multidiffusion.sample_ss_world_multidiffusion``.
"""

from __future__ import annotations

import numpy as np


def smc_weights(scores, beta: float) -> np.ndarray:
    """``w_i ∝ exp(β·(s_i − max s))``, normalized. ``beta=0`` falls back to uniform."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if s.size == 0:
        raise ValueError("scores must be non-empty")
    beta = float(beta)
    if beta < 0:
        raise ValueError("beta must be >= 0")
    s = np.where(np.isfinite(s), s, -np.inf)
    m = s.max()
    if not np.isfinite(m):  # all -inf (empty occupancy) → uniform
        return np.full(s.size, 1.0 / s.size)
    w = np.exp(beta * (s - m))
    w = np.where(np.isfinite(w), w, 0.0)
    tot = w.sum()
    if tot <= 0:
        return np.full(s.size, 1.0 / s.size)
    return w / tot


def effective_sample_size(weights) -> float:
    """ESS = 1 / Σ w_i². Equals N when uniform, 1 when degenerated to a single point."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    tot = w.sum()
    if tot <= 0:
        raise ValueError("weights must have positive sum")
    w = w / tot
    return float(1.0 / np.square(w).sum())


def systematic_resample(weights, *, rng: np.random.Generator | None = None, n: int | None = None) -> np.ndarray:
    """Systematic resampling (low variance).

    Returns an index array of length ``n`` (default = particle count); every particle with weight ≥ 1/N
    is copied at least once, and a particle with weight 0 is always eliminated.
    """
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    tot = w.sum()
    if tot <= 0:
        raise ValueError("weights must have positive sum")
    w = w / tot
    N = w.size
    if n is None:
        n = N
    if rng is None:
        rng = np.random.default_rng()
    u0 = rng.uniform(0.0, 1.0 / n)
    points = u0 + np.arange(n) / n
    cum = np.cumsum(w)
    idx = np.searchsorted(cum, points, side="right")
    return np.clip(idx, 0, N - 1).astype(np.int64)


def dense_band_scores(
    occ,
    planar_w,
    *,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    band_thresh: float = 0.5,
    min_growth: float = 4.0,
    cont_weight: float = 0.0,
) -> np.ndarray:
    """Per-particle in-band composite score, ``[K]`` ∈ [0,1].

    ``s = (1−λ)·s_growth + λ·s_cont``, ``λ = cont_weight``:
    - ``s_growth`` = ``core.topo_compose.band_growth_coverage`` (fraction of in-band columns with concept
      growth; matches the metric used by the final compose, value for value);
    - ``s_cont`` = ``cont_ratio`` from ``core.topo_compose.band_continuity_ratio``
      (largest 8-connected component of occupied in-band columns / total band columns) — 20 isolated columns
      and a run of 20 connected columns score the same on the growth term; the continuity term separates them
      and tilts the model toward "continuous". ``λ=0`` falls back to the pure growth score (current behavior).

    Lookahead rollout, resample weights, and the final argmax particle pick must share this function
    (same parameters), so there is a single scoring definition. Depends only on the map band field and occupancy; no class special case, no gradients.

    Args:
        occ: ``[K, X, Y, Z]`` bool (or bool-castable) dense occupancy.
        planar_w: ``[X, Y]`` float ∈ [0,1] soft map-band weights (the same skeleton
            distance field as the compose stage, constant per column).
    """
    from core.topo_compose import band_continuity_ratio, band_growth_coverage

    occ = np.asarray(occ)
    if occ.ndim != 4:
        raise ValueError(f"occ shape {occ.shape} expected [K,X,Y,Z]")
    pw = np.asarray(planar_w, dtype=np.float64)
    X, Y = pw.shape
    if occ.shape[1:3] != (X, Y):
        raise ValueError(f"occ planar {occ.shape[1:3]} != planar_w {(X, Y)}")
    lam = float(cont_weight)
    if not (0.0 <= lam <= 1.0):
        raise ValueError("cont_weight must be in [0, 1]")
    out = np.zeros(occ.shape[0], dtype=np.float64)
    for k in range(occ.shape[0]):
        xyz = np.argwhere(occ[k])
        if xyz.shape[0] == 0:
            continue
        coords = np.concatenate(
            [np.zeros((xyz.shape[0], 1), dtype=np.int64), xyz.astype(np.int64)],
            axis=1,
        )
        m = band_growth_coverage(
            coords,
            pw[xyz[:, 0], xyz[:, 1]],
            grid_shape=(X, Y),
            ground_pct=ground_pct,
            smooth_k=smooth_k,
            band_thresh=band_thresh,
            min_growth=min_growth,
        )
        s = m["coverage"]
        if lam > 0.0:
            from core.topo_compose import grown_column_grid

            # Continuity acts on "grown columns" (h_max ≥ min_growth): under a full-occupancy definition the concept
            # world's ground slab covers almost every in-band column and has no discriminative power; the broken visual object = the grown structure.
            grown = grown_column_grid(
                coords, (X, Y),
                ground_pct=ground_pct, smooth_k=smooth_k, min_growth=min_growth,
            )
            c = band_continuity_ratio(grown, pw, band_thresh=band_thresh)
            s = (1.0 - lam) * s + lam * c["cont_ratio"]
        out[k] = s
    return out


def coarse_schedule(t_pairs, start_idx: int, divisor: int) -> list[tuple[float, float]]:
    """Merge ``t_pairs[start_idx:]`` by ``divisor`` into a coarsened Euler schedule.

    Each segment merges ``divisor`` original steps: ``(pairs[i][0], pairs[j-1][1])``; the last segment
    is closed out even if it has fewer than ``divisor`` steps (the endpoint is always 0). ``divisor=1`` is the identity.
    """
    rem = list(t_pairs[int(start_idx):])
    divisor = max(1, int(divisor))
    coarse: list[tuple[float, float]] = []
    i = 0
    while i < len(rem):
        j = min(i + divisor, len(rem))
        coarse.append((rem[i][0], rem[j - 1][1]))
        i = j
    return coarse


def lookahead_scores(
    z,
    coarse,
    *,
    roll_step,
    score_fn,
    samples: int = 1,
    jitter: float = 0.1,
    seed: int = 0,
) -> np.ndarray:
    """Value-function estimate V(x_t) ≈ E[s(terminal) | x_t]: mean terminal score of cheap rollouts.

    Args:
        z: current particle state ``[K, ...]`` (torch.Tensor).
        coarse: coarsened schedule from :func:`coarse_schedule`; an empty list means already at the terminal,
            so score ``z`` directly.
        roll_step: ``(zr, t, t_prev) -> zr'`` one coarsened Euler step (no resampling).
        score_fn: ``zr -> [K]`` terminal occupancy score (dense_band_scores semantics).
        samples: number of independent rollouts M. M=1 is a pure trajectory continuation (no perturbation);
            M>1 adds fresh noise ``jitter · t · ε`` at the start of each rollout
            (rollout noise is drawn independently of the main trajectory, for variance reduction).
        jitter: strength of the start perturbation relative to t when M>1.
        seed: base seed for rollout noise.

    Returns:
        ``[K]`` float64, the mean terminal score over M rollouts.
    """
    import torch as _torch

    z0 = z
    K = int(z0.shape[0])
    coarse = list(coarse)
    if not coarse:
        return np.asarray(score_fn(z0), dtype=np.float64).reshape(-1)
    samples = max(1, int(samples))
    acc = np.zeros(K, dtype=np.float64)
    for m in range(samples):
        if samples > 1 and float(jitter) > 0.0:
            g = _torch.Generator(device="cpu")
            g.manual_seed(int(seed) * 1009 + m)
            eps = _torch.randn(tuple(z0.shape), generator=g).to(
                device=z0.device, dtype=z0.dtype
            )
            zr = z0 + float(jitter) * float(coarse[0][0]) * eps
        else:
            zr = z0.clone()
        for t, t_prev in coarse:
            zr = roll_step(zr, t, t_prev)
        acc += np.asarray(score_fn(zr), dtype=np.float64).reshape(-1)
    return acc / float(samples)
