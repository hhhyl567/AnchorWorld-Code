"""Check the local text generation environment without sampling a world."""

from pathlib import Path


def check_models():
    from core import trellis_text as text

    manifest = text._local_text_pipeline_config()
    clip = Path(text.CLIP_LOCAL_DIR).resolve()
    files = [clip / name for name in ("config.json", "model.safetensors", "tokenizer_config.json")]
    if not (clip / "tokenizer.json").is_file():
        files.extend([clip / "vocab.json", clip / "merges.txt"])
    encoder = Path(text.TRELLIS_IMAGE_LOCAL_DIR) / "ckpts/ss_enc_conv3d_16l8_fp16"
    files.extend(encoder.with_suffix(ext) for ext in (".json", ".safetensors"))
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing model files\n" + "\n".join(missing))
    return [Path(path).with_suffix(".safetensors") for path in manifest["args"]["models"].values()] + [
        encoder.with_suffix(".safetensors"), clip / "model.safetensors"
    ]


def main():
    from core import _env
    from core.k_cond_sampler import predict_velocity

    print(f"Model directory  {_env.MODEL_DIR}")
    files = check_models()
    import torch
    from safetensors import safe_open
    from trellis.pipelines.samplers import FlowEulerSampler
    from trellis.pipelines.trellis_text_to_3d import TrellisTextTo3DPipeline
    from transformers import AutoTokenizer

    for path in files:
        with safe_open(path, framework="pt", device="cpu") as tensors:
            if not tensors.keys():
                raise ValueError(f"Empty checkpoint {path}")
    AutoTokenizer.from_pretrained(str(files[-1].parent), local_files_only=True)
    print(f"Read {len(files)} checkpoint headers and the CLIP tokenizer")
    # Exercise the actual upstream sampler interface without loading model weights.
    x = torch.zeros(1, 1)
    y = predict_velocity(FlowEulerSampler(sigma_min=0.0), lambda x, t, c, *args: x + c,
                         x, 0.5, torch.ones_like(x), 0)
    torch.testing.assert_close(y, torch.ones_like(x))
    print(f"{TrellisTextTo3DPipeline.__name__} and flow sampler ready")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use Studio in Dry run mode or attach a GPU.")
    import spconv.pytorch  # noqa: F401
    import xformers.ops  # noqa: F401
    print(f"CUDA {torch.version.cuda}  {torch.cuda.get_device_name()}")
    import diff_gaussian_rasterization as rasterizer
    settings = getattr(rasterizer, "GaussianRasterizationSettings", None)
    if "kernel_size" not in getattr(settings, "_fields", ()):
        raise SystemExit("Install the mip-splatting rasterizer for guided postprocessing.")
    print("Gaussian rasterizer ready")


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
