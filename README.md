<p align="center">
  <a href="https://hhhyl567.github.io/AnchorWorld-website/"><img src="assets/readme/anchorworld.jpg" width="720" alt="AnchorWorld"></a>
</p>

<h1 align="center">AnchorWorld: Spatially Controllable 3D World Generation via Optimal Transport</h1>

<p align="center">
  Yinghao Li<sup>1,*</sup> &nbsp;&nbsp; Lingdong Shen<sup>1,*</sup> &nbsp;&nbsp; Jiacheng Li<sup>2,*</sup><br>
  Siheng Wang<sup>3</sup> &nbsp;&nbsp; Jiulu Liu<sup>1</sup> &nbsp;&nbsp; Zhengdao Li<sup>4,&dagger;</sup>
</p>

<p align="center">
  <sup>1</sup>Peking University &nbsp;&nbsp; <sup>2</sup>Tsinghua University &nbsp;&nbsp; <sup>3</sup>Westlake University &nbsp;&nbsp; <sup>4</sup>Independent<br>
  <sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding author
</p>

<p align="center">
  <a href="https://hhhyl567.github.io/AnchorWorld-website/"><b>Project Page</b></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.18458"><b>Paper</b></a> &nbsp;·&nbsp;
  <a href="https://hhhyl567.github.io/AnchorWorld-website/#video"><b>Video</b></a> &nbsp;·&nbsp;
  <a href="#anchorworld-studio"><b>Studio</b></a> &nbsp;·&nbsp;
  <a href="#gpu-generation"><b>Installation</b></a> &nbsp;·&nbsp;
  <a href="experiments/README.md"><b>Experiments</b></a>
</p>

**AnchorWorld** generates a continuous 3D Gaussian world from sparse text anchors without additional training. Place an anchor to describe a region, then guide a road, river or wall across multiple tiles with a single sketch.

<p align="center">
  <img src="assets/readme/teaser.jpg" width="920" alt="AnchorWorld scenes generated from spatially arranged text anchors">
</p>

## AnchorWorld Studio

Studio brings the anchor editor, generation controls and 3D viewer into one browser window. Start with one of **53 presets**, import a JSON config or click **+** next to the world name to build a new layout.

<p align="center">
  <a href="assets/readme/demo.jpg"><img src="assets/readme/demo.jpg" width="960" alt="Studio showing the Lavender Valley preset, four draggable anchors and the generation settings"></a>
</p>

### Try Studio on a CPU

Use Python 3.10 or later in a fresh environment. This setup lets you edit layouts, run the pipeline with synthetic points and inspect existing results without downloading model weights.

```bash
git clone https://github.com/hhhyl567/AnchorWorld.git
cd AnchorWorld
python -m pip install numpy scipy Pillow plyfile fire
python -m demo_ui
```

Open [Studio on localhost](http://127.0.0.1:7860). When model folders are missing or CUDA is unavailable, Studio selects **Dry run** automatically. **Start dry run** checks the configuration, window layout, point fusion and viewer. The placeholder points do not reflect the prompts or sketch. For a generated scene, follow [GPU generation](#gpu-generation).

### Edit a world

| View | What you can do |
| --- | --- |
| **Preview** | Inspect a preset render when available. Moving a pin updates the overlay while the reference image stays fixed. |
| **Layout** | Click a free cell to add an anchor. Drag pins to move or swap them. Set the prompt, grid dimensions, seed and sampling parameters in **Properties**. |
| **Result** | Open **Results** to restore a saved run and orbit or zoom its point cloud. The browser samples up to 600,000 visible points. **Export** offers the full scene files available for that run. |

Use **Export → World config (.json)** to save edits before generating. **Import** loads that JSON back into Studio.

### Cross-tile guides

Open [River Delta in Layout](http://127.0.0.1:7860/?preset=site53_fork_river&view=layout) with Studio running, or choose **Browse all → Cross-tile** to explore the 19 guided presets.

1. In **Scene → Cross-tile guide**, choose **River**, **Road** or **Wall**.
2. Select **Fork**, **Loop** or **S-curve**. The overlay shows the mask used for generation. On rectangular grids, the shorter axis crops the mask. Select **None** to remove it.
3. With the GPU setup ready, turn off **Dry run**, click **Generate world** and follow the log in **Activity**. Studio saves each run in a separate folder.

| River Delta · guide in Layout | River Delta · saved 3D result |
| :---: | :---: |
| [![Forked river mask on the 5 by 5 grid](assets/readme/cross-tile.jpg)](assets/readme/cross-tile.jpg) | [![Interactive point cloud from an existing River Delta run](assets/readme/river-result.png)](assets/readme/river-result.png) |

## GPU generation

We tested generation on Linux with a single NVIDIA RTX 4090. Install [TRELLIS](https://github.com/microsoft/TRELLIS) and its CUDA dependencies first. The Python environment must be able to import the TRELLIS **text** pipeline. If you use a source checkout, place `Code_base/TRELLIS/` next to the `AnchorWorld/` directory.

From the AnchorWorld repository root, in the TRELLIS environment, run

```bash
python -m pip install -r requirements.txt
```

Download the three model repositories below into `models/`. To reuse another model directory, set `ANCHORWORLD_MODEL_DIR` to the parent of these three folders before launching Studio or the CLI.

| Local folder | Weights |
| --- | --- |
| `TRELLIS-text-large/` | [Text flow models and pipeline configuration](https://huggingface.co/microsoft/TRELLIS-text-large) |
| `TRELLIS-image-large/` | [Shared decoders and sparse structure encoder for guided generation](https://huggingface.co/microsoft/TRELLIS-image-large) |
| `clip-vit-large-patch14/` | [CLIP weights and tokenizer](https://huggingface.co/openai/clip-vit-large-patch14) |

Run `python -m demo_ui` in this environment. If Studio and the generator use separate environments, pass the generator's Python executable with `--python`.

For a remote GPU, start Studio on the server. On your local machine, replace `my-gpu-host` with your SSH host and keep the tunnel open.

```bash
ssh -N -L 7860:127.0.0.1:7860 my-gpu-host
```

Then open [localhost:7860](http://127.0.0.1:7860).

### Command line

Generate [Lavender Valley](configs/site59_3x3_city_lavender_fields_village.json) from four text anchors, or [River Delta](configs/site53_fork_river.json) with a forked river guide.

```bash
python -m pipeline.build_anchorworld \
  --config configs/site59_3x3_city_lavender_fields_village.json \
  --out outputs/lavender_valley --seed 3403

python -m pipeline.build_anchorworld \
  --config configs/site53_fork_river.json \
  --out outputs/river_delta --seed 42
```

Add `--dry_run` to either command for a CPU check. Use a fresh output folder for each CLI run. The pipeline writes `config.json` and `gaussians_scene.ply`. A full run also writes `gaussians_scene.splat` when conversion succeeds.

Open an existing result directly with

```bash
python -m demo_ui --result outputs/river_delta
```

Follow the URL printed in the terminal. Studio also lists runs under `outputs/` in **Results**.

## How it works

- **Spatial token transport** computes spatially weighted Wasserstein barycenters of prompt tokens to align features across anchors.
- **Stage-specific generation** uses the transported conditions for sparse structure and blends velocity predictions for structured latents. Overlapping windows update one shared world. An optional sketch guides continuous features between the two stages.
- **Coordinated Gaussian decoding** aligns predictions by world voxel and Gaussian slot, pools them before nonlinear conversion and redistributes opacity across overlapping copies.

## Code and experiments

| Location | Contents |
| --- | --- |
| [`demo_ui/`](demo_ui/) | Studio server, layout editor, guide controls and WebGL viewer |
| [`pipeline/build_anchorworld.py`](pipeline/build_anchorworld.py) | Main generation entry point |
| [`core/anchorworld/`](core/anchorworld/) | Shared-world sampling and Gaussian decoding |
| [`core/`](core/) | Token transport, spatial weighting and sketch-guided structures |
| [`configs/`](configs/) | Presets and additional generation configurations |
| [`experiments/`](experiments/README.md) | Paper configurations, scripts, manifests and metric tables |

In the CPU setup, install `pytest` and run `python -m pytest -q tests/test_demo_ui.py tests/test_release_paths.py`. For the full suite, run `python -m pytest -q tests` in the TRELLIS environment.

## Video

<p align="center">
  <a href="https://hhhyl567.github.io/AnchorWorld-website/#video">
    <img src="https://hhhyl567.github.io/AnchorWorld-website/assets/video/anchorworld-poster.jpg?v=pku1" width="720" alt="Watch the AnchorWorld video">
  </a>
</p>

## Gallery

<p align="center">
  <a href="https://hhhyl567.github.io/AnchorWorld-website/"><img src="https://hhhyl567.github.io/AnchorWorld-website/assets/orbits/corners-sakura-lavender-forest-village.webp" width="30%" alt="Cherry blossom, lavender, conifer forest, and village"></a>
  <a href="https://hhhyl567.github.io/AnchorWorld-website/"><img src="https://hhhyl567.github.io/AnchorWorld-website/assets/orbits/corners-city-lavender-fields-maple.webp" width="30%" alt="City, lavender, terraced fields, and autumn maple"></a>
  <a href="https://hhhyl567.github.io/AnchorWorld-website/"><img src="https://hhhyl567.github.io/AnchorWorld-website/assets/orbits/corners-city-lavender-fields-village.webp" width="30%" alt="City, lavender, terraced fields, and village"></a>
</p>

<p align="center">
  <a href="https://hhhyl567.github.io/AnchorWorld-website/"><img src="https://hhhyl567.github.io/AnchorWorld-website/assets/orbits/corners5-city-lavender-fields-village.webp" width="30%" alt="City, lavender, terraced fields, and village"></a>
  <a href="https://hhhyl567.github.io/AnchorWorld-website/"><img src="https://hhhyl567.github.io/AnchorWorld-website/assets/orbits/corners5-sakura-lavender-forest-village.webp" width="30%" alt="Cherry blossom, lavender, conifer forest, and village"></a>
  <a href="https://hhhyl567.github.io/AnchorWorld-website/"><img src="https://hhhyl567.github.io/AnchorWorld-website/assets/orbits/corners-paper-5x5.webp" width="30%" alt="City, snow, desert, and jungle"></a>
</p>

More results are on the [project page](https://hhhyl567.github.io/AnchorWorld-website/).

## Acknowledgements

We thank the authors of [TRELLIS](https://github.com/microsoft/TRELLIS), [SynCity](https://github.com/paulengstler/syncity), [Map2World](https://github.com/robot0321/Map2World), and [TRELLISWorld](https://arxiv.org/abs/2510.23880) for their open research.

## Citation

```bibtex
@article{li2026anchorworld,
  title={AnchorWorld: Spatially Controllable 3D World Generation via Optimal Transport},
  author={Li, Yinghao and Shen, Lingdong and Li, Jiacheng and Wang, Siheng and Liu, Jiulu and Li, Zhengdao},
  journal={arXiv preprint arXiv:2612.18458},
  year={2026},
  url={https://arxiv.org/abs/2612.18458}
}
```
