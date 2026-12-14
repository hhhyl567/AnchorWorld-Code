"""Unit tests for the pinning semantics of one-way appearance fusion (oneway SLAT).

Checks the core invariant: each Pass B step pins env voxels back to a re-noised
copy of Pass A's clean features at the current noise level, so at the end (t=0)
env voxels match Pass A **voxel-for-voxel** (zero contamination); concept voxels
denoise freely and are unaffected.
"""

from __future__ import annotations

import torch

from core.topo_compose import repaint_known


def test_oneway_pin_final_equals_pass_a():
    rng = torch.Generator().manual_seed(0)
    N, C = 12, 8
    ref = torch.randn(N, C)          # Pass A clean features (normalized space)
    eps = torch.randn(N, C)          # Pass B initial noise (fixed)
    mask = torch.zeros(N, dtype=torch.bool)
    mask[:7] = True                  # first 7 = env (pinned)
    feats = eps.clone()
    for t_prev in (0.9, 0.7, 0.5, 0.3, 0.1, 0.0):
        feats = feats + torch.randn(N, C, generator=rng) * 0.2  # free-denoising perturbation
        feats = repaint_known(feats, ref, eps, mask, t_prev)
    assert torch.equal(feats[mask], ref[mask])          # env has zero contamination (voxel-for-voxel)
    assert not torch.allclose(feats[~mask], ref[~mask]) # concept voxels evolve freely


def test_oneway_pin_broadcast_and_intermediate():
    """An [N] mask broadcasts onto [N,C] features; an intermediate time is linear re-noising."""
    ref = torch.full((5, 3), 2.0)
    eps = torch.full((5, 3), -1.0)
    z = torch.full((5, 3), 99.0)
    mask = torch.tensor([True, False, True, False, True])
    out = repaint_known(z, ref, eps, mask, 0.5)
    assert torch.allclose(out[mask], 0.5 * ref[mask] + 0.5 * eps[mask])
    assert torch.allclose(out[~mask], z[~mask])


def test_slat_renorm_roundtrip():
    """Math of re-normalizing a Pass A output (after denormalization): x_norm = (x − mean)/std."""
    mean = torch.randn(1, 8)
    std = torch.rand(1, 8) + 0.5
    x_norm = torch.randn(20, 8)
    x_denorm = x_norm * std + mean
    back = (x_denorm - mean) / std
    assert torch.allclose(back, x_norm, atol=1e-5)


def test_concept_pin_mask_shell_unpins():
    """pin_thresh semantics: default 0.5 (0/1 weights match the old convention); the shell (dilate weight 0.5)
    unpins at thresh=0, and core concept voxels unpin under both thresholds."""
    from core.anchorworld.world_multidiffusion import _concept_pin_mask

    # Rows: core concept (1.0) / shell (0.5) / pure environment (0.0)
    pw = torch.tensor([[1.0], [0.5], [0.0]])
    m05 = _concept_pin_mask(pw, 0.5)
    assert m05.tolist() == [True, False, False]
    m00 = _concept_pin_mask(pw, 0.0)
    assert m00.tolist() == [True, True, False]
    # Under 0/1 weights the two thresholds are equivalent (assemble/dilate=0 behavior is unchanged)
    pw01 = torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    assert (_concept_pin_mask(pw01, 0.5) == _concept_pin_mask(pw01, 0.0)).all()
