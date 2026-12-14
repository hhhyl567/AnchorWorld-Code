# AnchorWorld results and reproduction

[Project page](https://hhhyl567.github.io/AnchorWorld-website/) · [Video](https://hhhyl567.github.io/AnchorWorld-website/#video) · [Paper](https://arxiv.org/abs/2612.18458) · [PDF](https://arxiv.org/pdf/2612.18458) · [Studio](../README.md#anchorworld-studio)

[![A selection of generated worlds](../assets/readme/teaser.jpg)](https://hhhyl567.github.io/AnchorWorld-website/)

## Recorded results

| Data | Contents |
| --- | --- |
| [Worlds](results/worlds.csv) | 12 layouts with 3 seeds each. Each row points to its [input configuration](cases/) and records the seed, AC, RS and generation time. |
| [Method comparison](results/comparison.csv) | Mean scores, standard deviations, runtime and failures by method |
| [Cross-tile guides](results/cross_tile.csv) | Results for road, river and wall generation |
| [Scaling](results/scaling.csv) | Runtime, peak GPU memory and scene size across grid and anchor counts |

For the 36 recorded worlds, AC averages the CLIP cosine similarity between each anchor view and its own prompt. RS averages the matching prompt's probability after a softmax over prompts with temperature 0.01. The tables contain recorded measurements. The commands below regenerate the scenes. Hardware, CUDA kernels and model versions can affect the output and timing.

## Run a case

Clone the code release and run commands from its root.

```bash
git clone https://github.com/hhhyl567/AnchorWorld-Code.git
cd AnchorWorld-Code
```

For a CPU check, use a Python 3.10 or 3.11 environment.

```bash
python -m pip install -r requirements-ui.txt
python experiments/reproduce.py --row 1 --dry-run
python -m demo_ui --result outputs/checks/world_01_seed2202
```

Open the local URL printed by Studio. A dry run uses synthetic points to check the layout and viewer. To generate a scene, complete the [GPU setup](#gpu-setup) and run

```bash
python experiments/reproduce.py --row 1
python -m demo_ui --result outputs/worlds/world_01_seed2202
```

The row number starts at 1 below the header in [worlds.csv](results/worlds.csv). Pass `--all` to run all 36 scenes sequentially. Each scene has its own folder. Use `--out` to choose another output parent when repeating a run. The script leaves existing folders untouched.

For interactive generation, run `python -m demo_ui` and choose one of the 53 presets, or import a JSON file from [cases](cases/). Set the seed from the selected row in **Properties**.

| Cross-tile guide | Generated world |
| --- | --- |
| ![River mask](../assets/readme/cross-tile.jpg) | ![River Delta in Studio](../assets/readme/river-result.png) |

## GPU setup

Use Linux x86-64 with an NVIDIA GPU, a compatible driver, the CUDA 11.8 toolkit including `nvcc`, a C++ compiler, Git and Conda. The reference environment uses Python 3.10, PyTorch 2.4 and xFormers. Keep [TRELLIS](https://github.com/microsoft/TRELLIS) in `../Code_base/TRELLIS` so the loader can find its text pipeline and FlexiCubes submodule.

```bash
conda create -n anchorworld python=3.10 pip -y
conda activate anchorworld
mkdir -p ../Code_base
git clone https://github.com/microsoft/TRELLIS.git ../Code_base/TRELLIS
git -C ../Code_base/TRELLIS checkout 442aa1e1afb9014e80681d3bf604e8d728a86ee7
git -C ../Code_base/TRELLIS submodule update --init --recursive

python -m pip install torch==2.4.0 torchvision==0.19.0 xformers==0.0.27.post2 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-cu118.txt
python -m pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
```

For guided postprocessing and rendering, build the [mip-splatting rasterizer](https://github.com/autonomousvision/mip-splatting). Run this step on the GPU machine.

```bash
git clone https://github.com/autonomousvision/mip-splatting.git ../Code_base/mip-splatting
git -C ../Code_base/mip-splatting checkout dda02ab5ecf45d6edb8c540d9bb65c7e451345a9
git -C ../Code_base/mip-splatting submodule update --init --recursive
python -m pip install --no-build-isolation ../Code_base/mip-splatting/submodules/diff-gaussian-rasterization
```

If you already have a complete TRELLIS installation, activate it and install `python -m pip install -r requirements.txt`. The [CUDA 11.8 package list](../requirements-cu118.txt) records the package versions for the setup above.

### Model weights

Download [TRELLIS text](https://huggingface.co/microsoft/TRELLIS-text-large), [TRELLIS image](https://huggingface.co/microsoft/TRELLIS-image-large) and [CLIP](https://huggingface.co/openai/clip-vit-large-patch14). The image model supplies shared decoders and the sparse encoder used by guided scenes. Set `ANCHORWORLD_MODEL_DIR` to the parent directory of these three folders in every shell that runs the generator. It defaults to `models/` in the repository.

```bash
export ANCHORWORLD_MODEL_DIR="$PWD/models"
hf download microsoft/TRELLIS-text-large --local-dir "$ANCHORWORLD_MODEL_DIR/TRELLIS-text-large" \
  --include pipeline.json 'ckpts/*.json' 'ckpts/*.safetensors'
hf download microsoft/TRELLIS-image-large --local-dir "$ANCHORWORLD_MODEL_DIR/TRELLIS-image-large" \
  --include pipeline.json 'ckpts/*.json' 'ckpts/*.safetensors'
hf download openai/clip-vit-large-patch14 --local-dir "$ANCHORWORLD_MODEL_DIR/clip-vit-large-patch14" \
  --include '*.json' merges.txt model.safetensors
python -m scripts.check_setup
python -m demo_ui
```

The setup check reads checkpoint headers and the tokenizer, probes the TRELLIS sampler, and checks CUDA and the rasterizer. It does not generate a scene. In Studio, turn off **Dry run**, click **Generate world** and follow **Activity**. Open **Results** to reload runs and **Export** to download the full files. The browser displays up to 600,000 sampled points.

To use a separate generation environment, start Studio with `python -m demo_ui --python /path/to/generator/bin/python`. For a remote GPU, start Studio on the server and run the following on your local machine, replacing `my-gpu-host` with the SSH host.

```bash
ssh -N -L 7860:127.0.0.1:7860 my-gpu-host
```

Keep the tunnel open and visit [localhost:7860](http://127.0.0.1:7860). Use `--port` to select another Studio port.

## Studio examples

These commands use the bundled layouts and their original seeds. Run each in a fresh output directory. Add `--dry_run` to either command for a CPU check.

```bash
python -m pipeline.build_anchorworld \
  --config configs/site59_3x3_city_lavender_fields_village.json \
  --out outputs/lavender_valley --seed 3403

python -m pipeline.build_anchorworld \
  --config configs/site53_fork_river.json \
  --out outputs/river_delta --seed 42
```

A run writes `config.json` and `gaussians_scene.ply`. Full generation also exports `gaussians_scene.splat` when conversion succeeds. Use `python -m demo_ui --result outputs/river_delta` to open a saved run. For other Studio presets, use the corresponding file in [configs](../configs/) and its `morphing.seed`. Guided presets rebuild the environment from their anchors so they work without prior output caches. GPU kernels, model revisions and numerical precision can affect the final points.

### Finish guided scenes

For River Delta, run the following **after full GPU generation**. It repairs the guide boundary, fills weak surface coverage and blends color near the edges. The processed scene is `gaussians_scene_harm.ply`. To open it in Studio alongside the original, link it into a separate result directory.

```bash
python scripts/postprocess_run.py outputs/river_delta
mkdir -p outputs/river_delta_finished
ln -s ../river_delta/gaussians_scene_harm.ply outputs/river_delta_finished/gaussians_scene.ply
python -m demo_ui --result outputs/river_delta_finished
```

For low flower beds, `python -m scripts.flatten_band_height outputs/my_flowers` trims peaks along the guide after postprocessing and writes `gaussians_scene_flat.ply`.
