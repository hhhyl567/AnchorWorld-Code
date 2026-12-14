"""
Code_base sys.path injection — lets AnchorWorld `import trellis` and
`from syncity import blend_gaussians` directly, without modifying Code_base/.

Usage:
    from core import _env  # must be imported first, before the modules below
    import trellis
    from trellis.pipelines import TrellisImageTo3DPipeline

Invariants:
- Prefer a text-capable MorphAny3D fork or the original TRELLIS package
- SynCity's blend_gaussians is imported from the syncity package
- Upstream repo directory names accept `Code_base/` (current) and `Base_code/` (historical docs)
- No circular import; runs once on first package load
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
# Candidate names for the upstream repos dir. The repo is called `Code_base`
# on disk right now; keep the historical `Base_code` name as a fallback so
# older setup docs still work.
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_CANDIDATES = ["Code_base", "Base_code"]
BASE_CODE = next(
    (os.path.join(_ROOT, c) for c in _CANDIDATES if os.path.isdir(os.path.join(_ROOT, c))),
    os.path.join(_ROOT, _CANDIDATES[0]),  # default even if missing (for error msgs)
)

# A stock MorphAny3D checkout has no text pipeline. Do not let its image-only
# trellis package (or SynCity's) shadow a full TRELLIS checkout.
_INJECT_PATHS = [
    os.path.join(BASE_CODE, "MorphAny3D"),
    os.path.join(BASE_CODE, "TRELLIS"),
    os.path.join(BASE_CODE, "syncity"),
    os.path.join(BASE_CODE, "ControlNet"),
    BASE_CODE,  # also expose syncity as a namespace package for the optional merger
]
_INJECT_PATHS.sort(key=lambda p: not os.path.isfile(
    os.path.join(p, "trellis", "pipelines", "trellis_text_to_3d.py")
))

# Idempotent: if a path is already in sys.path (e.g. inserted by a caller
# script before `from core import _env`), remove it first so we can re-insert
# at the front in the intended order. Skipping duplicates would leave those
# paths *behind* the ones we insert here, breaking `import trellis` when
# MorphAny3D happens to have been inserted by the caller (syncity/trellis
# lacks `utils.morphing_utils`; MorphAny3D's has it).
for _p in reversed(_INJECT_PATHS):
    if not os.path.isdir(_p):
        continue
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

# Environment: SPCONV native is more stable (MorphAny3D examples all set it)
os.environ.setdefault("SPCONV_ALGO", "native")
# xformers backend (cu118 has no flash-attn; MorphAny3D's default flash-attn path crashes)
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")

# ---- Stub CUDA-extension renderer modules ---------------------------------
# If nvdiffrast / diff_gaussian_rasterization / kaolin(cu118) /
# pytorch3d are not installed, import trellis hangs. Stub **one module at a time** by presence: installed ones stay real,
# missing ones get a stub. Avoid the "stub everything" case where an installed nvdiffrast is still shadowed by an empty module.
# SMW_DISABLE_RENDERER=1 forces a full stub.
import importlib as _importlib
import types as _types

_STUB_SPECS = [
    ("nvdiffrast", None),
    ("nvdiffrast.torch", None),
    ("diff_gaussian_rasterization", None),
    ("kaolin", None),
    ("kaolin.utils", None),
    ("kaolin.utils.testing", {"check_tensor": lambda *a, **k: True}),
    ("pytorch3d", None),
    ("pytorch3d.loss", {"chamfer_distance": lambda *a, **k: (None, None)}),
]

_force_stub = bool(os.environ.get("SMW_DISABLE_RENDERER"))

for _name, _attrs in _STUB_SPECS:
    if _name in sys.modules:
        continue
    _use_stub = _force_stub
    if not _force_stub:
        try:
            _importlib.import_module(_name)
        except Exception:
            _use_stub = True
    if _use_stub:
        _mod = _types.ModuleType(_name)
        if _attrs:
            for _k, _v in _attrs.items():
                setattr(_mod, _k, _v)
        sys.modules[_name] = _mod

# Local model directory holding TRELLIS-image-large/, TRELLIS-text-large/ and
# clip-vit-large-patch14/. Defaults to <repo>/models; override with ANCHORWORLD_MODEL_DIR.
MODEL_DIR = os.environ.get(
    "ANCHORWORLD_MODEL_DIR", os.path.join(os.path.dirname(_HERE), "models")
)
TRELLIS_LOCAL_DIR = os.path.join(MODEL_DIR, "TRELLIS-image-large")
_TRELLIS_CKPTS = [
    "ss_dec_conv3d_16l8_fp16.safetensors",
    "ss_flow_img_dit_L_16l8_fp16.safetensors",
    "slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors",
    "slat_dec_rf_swin8_B_64l8r16_fp16.safetensors",
    "slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors",
    "slat_flow_img_dit_L_64l8p2_fp16.safetensors",
]


def resolve_trellis_repo(env_default: str = "microsoft/TRELLIS-image-large") -> str:
    """If the local mirror is complete, return its absolute path; otherwise return the HF repo id."""
    _p = TRELLIS_LOCAL_DIR
    if os.path.isfile(os.path.join(_p, "pipeline.json")) and all(
        os.path.isfile(os.path.join(_p, "ckpts", f)) for f in _TRELLIS_CKPTS
    ):
        return _p
    return env_default


# ---- Local torch.hub load for dinov2 (avoid github ratelimit / disconnect) --
# `_init_image_cond_model` hardcodes `torch.hub.load('facebookresearch/dinov2', ...)`.
# On first load torch.hub checks the ref on github -> connections often drop from inside China. Since the local
# `~/.cache/torch/hub/facebookresearch_dinov2_main` already exists, patch it to local.
def _patch_torch_hub_local_dinov2() -> None:
    # torch.hub uses $TORCH_HOME/hub (default ~/.cache/torch/hub). Try both.
    _candidates = []
    _th = os.environ.get("TORCH_HOME")
    if _th:
        _candidates.append(os.path.join(_th, "hub", "facebookresearch_dinov2_main"))
    _candidates.append(os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main"))
    _hub_dir = next((p for p in _candidates if os.path.isdir(p)), None)
    if _hub_dir is None:
        return
    try:
        import torch.hub as _hub  # type: ignore
    except Exception:
        return
    _orig_load = _hub.load

    def _local_load(repo_or_dir, model, *args, **kwargs):
        if isinstance(repo_or_dir, str) and repo_or_dir == "facebookresearch/dinov2":
            kwargs.setdefault("source", "local")
            return _orig_load(_hub_dir, model, *args, **kwargs)
        return _orig_load(repo_or_dir, model, *args, **kwargs)

    if getattr(_hub.load, "__smw_patched__", False):
        return
    _local_load.__smw_patched__ = True  # type: ignore[attr-defined]
    _hub.load = _local_load  # type: ignore[assignment]


_patch_torch_hub_local_dinov2()


def _patch_transformers_diffusers_shim() -> None:
    """diffusers>=0.30 does `from transformers.utils import FLAX_WEIGHTS_NAME` internally — that constant
    was removed in transformers 5.x. Add a shim so diffusers can import (we do not use flax).
    Only add it when it is actually missing, so older transformers stay compatible.
    """
    try:
        import transformers.utils as _tu  # type: ignore
    except Exception:
        return
    for _name, _fallback in (
        ("FLAX_WEIGHTS_NAME", "flax_model.msgpack"),
        ("SAFE_WEIGHTS_NAME", "model.safetensors"),
        ("WEIGHTS_NAME", "pytorch_model.bin"),
    ):
        if not hasattr(_tu, _name):
            setattr(_tu, _name, _fallback)


_patch_transformers_diffusers_shim()


# Explicit export so other modules can reference the paths
__all__ = ["BASE_CODE", "MODEL_DIR", "TRELLIS_LOCAL_DIR", "resolve_trellis_repo"]
