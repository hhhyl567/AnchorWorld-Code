"""Interpolate sparse latent features and align active voxels using MorphAny3D conventions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class SparseLike(Protocol):
    """Duck-type of ``trellis.modules.sparse.basic.SparseTensor``.

    A real SparseTensor also has `spatial_shape` / `batch_size`
    and other fields, but **offline interpolation** only needs feats/coords.
    """

    feats: Any
    coords: Any


@dataclass
class SparseView:
    """Lightweight numpy / torch compatible SparseTensor view, for unit tests."""

    feats: Any
    coords: Any


def _to_module(x):
    """Dispatch numpy vs torch so the interface works on both backends."""
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return torch, x
    except ImportError:
        pass
    import numpy as np

    return np, x


def _align_indices(slat1: SparseLike, slat2: SparseLike, mode: str):
    """Return ``indices`` so ``slat2[indices]`` lines up one-to-one with ``slat1``.

    ``mode`` has the same meaning as in MorphAny3D; see the module header.
    """
    if mode == "order":
        mod, _ = _to_module(slat1.feats)
        n1 = slat1.feats.shape[0]
        n2 = slat2.feats.shape[0]
        if n1 <= n2:
            return mod.arange(n1)
        # Cycle the long one to fill the short one
        reps = n1 // n2
        tail = n1 % n2
        chunks = [mod.arange(n2)] * reps + [mod.arange(tail)]
        return mod.concatenate(chunks) if mod.__name__ == "numpy" else __import__("torch").cat(chunks)

    if mode == "cossim":
        import torch
        import torch.nn.functional as F

        a = slat1.feats.reshape(slat1.feats.shape[0], -1)
        b = slat2.feats.reshape(slat2.feats.shape[0], -1)
        a = F.normalize(a, dim=-1)
        b = F.normalize(b, dim=-1)
        cs = torch.matmul(a, b.T)
        return torch.argmax(cs, dim=1)

    if mode == "eucdist":
        import torch

        c1 = slat1.coords[:, 1:].float() / slat1.coords.max().float()
        c2 = slat2.coords[:, 1:].float() / slat2.coords.max().float()
        XX = (c1 * c1).sum(dim=1, keepdim=True)
        YY = (c2 * c2).sum(dim=1, keepdim=True).T
        D2 = XX + YY - 2.0 * (c1 @ c2.T)
        D2.clamp_(min=0)
        return torch.argmin(D2, dim=1)

    raise ValueError(f"unknown mapping_mode: {mode}")


def _unique_rows_mask(coords):
    """Per-row dedup mask — same semantics as MorphAny3D `unique_rows_with_mask`."""
    mod, _ = _to_module(coords)
    if mod.__name__ == "numpy":
        _, idx = mod.unique(coords, axis=0, return_index=True)
        mask = mod.zeros(coords.shape[0], dtype=bool)
        mask[idx] = True
        return mask
    # torch: fall back to a python set (same as MorphAny3D)
    seen = set()
    mask = []
    for row in coords.tolist():
        t = tuple(row)
        if t not in seen:
            seen.add(t)
            mask.append(True)
        else:
            mask.append(False)
    import torch

    return torch.tensor(mask, dtype=torch.bool, device=coords.device)


def slat_interp(
    slat1: SparseLike,
    slat2: SparseLike,
    alpha: float,
    mapping_mode: str = "order",
    interp_mode: str = "linear",
    unique: bool = True,
):
    """K=2 pairwise linear SLAT interpolation.

    ``result = alpha * slat1 + (1 - alpha) * slat2[indices]``

    coords are **rounded to int** (kept consistent with MorphAny3D) so sparse conv
    lookup does not receive a float index. If ``unique=True``, overlapping coords after the merge keep only the first
    occurrence of each row.

    Returns
    -------
    ``SparseView`` (lightweight duck-type). If the caller wants to feed a trellis pipeline,
    wrap it as ``SparseTensor(feats=..., coords=...)``.
    """
    indices = _align_indices(slat1, slat2, mapping_mode)

    if interp_mode == "linear":
        f2 = slat2.feats[indices]
        c2 = slat2.coords[indices]
        feats = alpha * slat1.feats + (1 - alpha) * f2
        # round to int — sparse conv needs integer coords
        mod, _ = _to_module(slat1.coords)
        raw = alpha * slat1.coords + (1 - alpha) * c2
        if mod.__name__ == "numpy":
            coords = mod.round(raw).astype("int32")
        else:
            coords = raw.round().int()
    elif interp_mode == "slerp":
        feats = feature_interp(slat1.feats, slat2.feats[indices], alpha, mapping_mode="order", interp_mode="slerp")
        mod, _ = _to_module(slat1.coords)
        raw = alpha * slat1.coords + (1 - alpha) * slat2.coords[indices]
        coords = (mod.round(raw).astype("int32") if mod.__name__ == "numpy" else raw.round().int())
    else:
        raise ValueError(f"interp_mode must be 'linear' or 'slerp', got {interp_mode!r}")

    if unique:
        mask = _unique_rows_mask(coords)
        feats = feats[mask]
        coords = coords[mask]

    return SparseView(feats=feats, coords=coords)


def slat_conc(slat1: SparseLike, slat2: SparseLike, dim: int = 0, unique: bool = False) -> SparseView:
    """Concatenate slat1 and slat2 along ``dim``. Same semantics as MorphAny3D's ``slat_conc``."""
    mod, _ = _to_module(slat1.feats)
    if mod.__name__ == "numpy":
        feats = mod.concatenate([slat1.feats, slat2.feats], axis=dim)
        coords = mod.concatenate([slat1.coords, slat2.coords], axis=dim)
    else:
        import torch

        feats = torch.cat([slat1.feats, slat2.feats], dim=dim)
        coords = torch.cat([slat1.coords, slat2.coords], dim=dim)

    if unique:
        mask = _unique_rows_mask(coords)
        feats = feats[mask]
        coords = coords[mask]
    return SparseView(feats=feats, coords=coords)


def feature_interp(
    tensor1,
    tensor2,
    alpha: float,
    mapping_mode: str = "order",
    interp_mode: str = "linear",
    indices=None,
):
    """Port of MorphAny3D `feature_interp`. Supports linear and slerp.

    ``mapping_mode='cossim'`` / ``'hungarian'`` need ``indices`` supplied from outside, taken
    by the caller from `_align_indices` (this stays a thin interface, matching upstream).
    """
    if mapping_mode in ("cossim", "hungarian") and indices is not None:
        tensor2 = tensor2[indices]

    if interp_mode == "linear":
        return alpha * tensor1 + (1 - alpha) * tensor2

    if interp_mode == "slerp":
        # Numerically stable spherical linear interpolation — see the MorphAny3D original
        import torch

        a = tensor1
        b = tensor2
        an = a / a.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        bn = b / b.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        dot = (an * bn).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        close = (dot.abs() > 0.9999).squeeze(-1)
        theta = torch.acos(dot) * (1 - alpha)
        rel = bn - dot * an
        rel = rel / rel.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        slerp_dir = an * torch.cos(theta) + rel * torch.sin(theta)
        lin = alpha * an + (1 - alpha) * bn
        lin = lin / lin.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        slerp_dir = torch.where(close.unsqueeze(-1), lin, slerp_dir)
        ra = a.norm(dim=-1, keepdim=True)
        rb = b.norm(dim=-1, keepdim=True)
        r = alpha * ra + (1 - alpha) * rb
        return slerp_dir * r

    raise ValueError(f"interp_mode must be 'linear' or 'slerp', got {interp_mode!r}")


def k_weighted_features(
    feats_list: list,
    weights: list[float],
    interp_mode: str = "linear",
) -> Any:
    """Generic utility for a K-target weighted average.

    ``linear``: ``sum(w_i * feats_i)``, an ordinary convex combination when the weights sum to 1.
    ``slerp``: a Fréchet mean on the sphere via log-map / exp-map (approximate, one step only).

    This function is an **offline** fallback — the main K-blending path is
    ``k_cond_sampler.inject_sampler_k_target`` (pred-level). This is mostly for
    dry-run / unit tests / numerical matching.

    Precond: ``len(feats_list) == len(weights) > 0``, weights non-negative, sum ≈ 1
    (not enforced; normalized internally).
    """
    assert len(feats_list) == len(weights) > 0
    mod, _ = _to_module(feats_list[0])
    ws = list(weights)
    s = float(sum(ws))
    ws = [w / s for w in ws] if s > 0 else [1.0 / len(ws)] * len(ws)

    if interp_mode == "linear":
        out = ws[0] * feats_list[0]
        for w, f in zip(ws[1:], feats_list[1:]):
            out = out + w * f
        return out

    if interp_mode == "slerp":
        # K-way slerp approximation: fold pairwise slerp (order matters, but for our 4-anchor
        # small K it is enough; a strict Fréchet mean is outside the fallback's scope).
        import torch

        assert isinstance(feats_list[0], torch.Tensor), "slerp supports torch tensors only"
        acc = feats_list[0]
        wsum = ws[0]
        for w, f in zip(ws[1:], feats_list[1:]):
            new_wsum = wsum + w
            if new_wsum <= 0:
                continue
            alpha = wsum / new_wsum  # relative weight of the current acc
            acc = feature_interp(acc, f, alpha=alpha, interp_mode="slerp")
            wsum = new_wsum
        return acc

    raise ValueError(f"interp_mode must be 'linear' or 'slerp', got {interp_mode!r}")
