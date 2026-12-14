"""Fuse velocities across overlapping windows with continuous planar anchor weights."""

from .anchor_weights import anchor_gaussian_weights, planar_anchor_weight_field
from .latent_fusion import fuse_window_velocities, gaussian_window_kernel_3d
from .spatial_sampler import inject_sampler_spatial_k_target, make_window_weight_provider
from .window_grid import WindowSpec, build_overlapping_windows
from .window_morph import build_window_plan, run_window_morphing


def __getattr__(name):
    # The layout planner and dry-run path do not require PyTorch.
    if name == "run_strict_anchorworld":
        from .world_multidiffusion import run_strict_anchorworld

        return run_strict_anchorworld
    raise AttributeError(name)


__all__ = [
    "WindowSpec",
    "build_overlapping_windows",
    "build_window_plan",
    "gaussian_window_kernel_3d",
    "fuse_window_velocities",
    "anchor_gaussian_weights",
    "planar_anchor_weight_field",
    "inject_sampler_spatial_k_target",
    "make_window_weight_provider",
    "run_window_morphing",
    "run_strict_anchorworld",
]
