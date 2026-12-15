<div align="center">

<img src="docs/assets/surround_title.png#gh-light-mode-only" width="320" alt="Surround">
<img src="docs/assets/surround_title_dark.png#gh-dark-mode-only" width="320" alt="Surround">

<h3>Camera-Controllable 360° Video Generation from Sparse Views via Persistent 3D Conditioning</h3>

<a href="https://facebookresearch.github.io/surround/assets/surround.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper (PDF)"></a>
<a href="https://facebookresearch.github.io/surround/"><img src="https://img.shields.io/badge/Project_Page-Surround-007ec6" alt="Project Page"></a>
<a href="https://huggingface.co/facebook/surround"><img src="https://img.shields.io/badge/Hugging_Face-Weights-orange?logo=huggingface" alt="Hugging Face Weights"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-FAIR_Noncommercial-80b918" alt="License: FAIR Noncommercial Research"></a>

<p>
  <a href="https://kvuong2711.github.io/">Khiem Vuong</a><sup><img src="docs/assets/affiliations/cmu.png" alt="Carnegie Mellon University" height="10"><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://nik-v9.github.io/">Nikhil Keetha</a><sup><img src="docs/assets/affiliations/cmu.png" alt="Carnegie Mellon University" height="10"><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://demuc.de/">Johannes Schönberger</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://scholar.google.com/citations?user=f-4YHeMAAAAJ">Lorenzo Bertoni</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://richardt.name/">Christian Richardt</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> <br>
  <a href="https://scholar.google.com/citations?user=484sccEAAAAJ">Samuel Rota Bulò</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://www.cs.cmu.edu/~deva/">Deva Ramanan</a><sup><img src="docs/assets/affiliations/cmu.png" alt="Carnegie Mellon University" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://www.cs.cmu.edu/~srinivas/">Srinivasa Narasimhan</a><sup><img src="docs/assets/affiliations/cmu.png" alt="Carnegie Mellon University" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://scholar.google.com/citations?user=CxbDDRMAAAAJ">Peter Kontschieder</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup> &nbsp;&nbsp;&nbsp; <a href="https://phogzone.com/">Peter Hedman</a><sup><img src="docs/assets/affiliations/meta.svg" alt="Meta" height="10"></sup>
</p>

<p><img src="docs/assets/affiliations/cmu.png" alt="Carnegie Mellon University" height="14"> Carnegie Mellon University &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <img src="docs/assets/affiliations/meta.svg" alt="Meta" height="14"> Meta Reality Labs</p>


</div>

---

## Overview

From one or more perspective images, **Surround** generates camera-controllable
360° video of the scene, by fine-tuning a video diffusion model conditioned on
panoramic point-cloud renders for geometry/camera and on the input images for
appearance.

- **Sparse input images in, 360° video out.** Give a few input images of a scene and a camera path; Surround generates the
  full equirectangular video along the path.
- **Persistent 3D conditioning.** We render a point cloud of the input images into panoramas along the camera path,
  which serve as camera control and convey the rough geometry of the scene. The renders lack appearance detail, so we
  individually encode each input image into the “prefix” context of the model, to provide the details and correct the
  point-cloud errors from 3D reconstruction.
- **Bidirectional and autoregressive.** 40-step bidirectional models at 960p and 1440p, and 4-step distilled
  autoregressive models that generate the video block by block.

---

## Installation

```bash
git clone https://github.com/facebookresearch/surround.git
cd surround
micromamba create -n surround -c conda-forge python=3.13 ffmpeg -y
micromamba activate surround
python -m pip install -r requirements/cu130.txt    # PyTorch 2.10 for CUDA 13.0; requirements/cu128.txt for CUDA 12.8
python -m pip install -e third_party/cosmos-framework -e ".[tools]"
```

The `tools` extra adds [MapAnything](https://github.com/facebookresearch/map-anything) and the point-cloud renderer,
which turn input images into the 3D conditioning. See [docs/installation.md](docs/installation.md) for CUDA versions,
attention kernels and Hugging Face access.

<a id="checkpoint"></a>
## Checkpoint

The four checkpoints are on [Hugging Face (`facebook/surround`)](https://huggingface.co/facebook/surround)
(after accepting the FAIR Noncommercial Research License and logging in with `hf auth login`). Each folder holds the
weights (`model.safetensors`) and their configuration (`config.json`):

| Checkpoint | Output | Sampling |
|---|---|---|
| [`surround-bidir-960`](https://huggingface.co/facebook/surround/tree/main/surround-bidir-960) | 1920×960 | 40 steps, bidirectional |
| [`surround-bidir-1440`](https://huggingface.co/facebook/surround/tree/main/surround-bidir-1440) | 2880×1440 | 40 steps, bidirectional |
| [`surround-ar-960`](https://huggingface.co/facebook/surround/tree/main/surround-ar-960) | 1920×960 | 4 steps, autoregressive |
| [`surround-ar-1440`](https://huggingface.co/facebook/surround/tree/main/surround-ar-1440) | 2880×1440 | 4 steps, autoregressive |

Download a checkpoint (the Quick Start uses `surround-bidir-1440`):

```bash
hf download facebook/surround config.json \
  surround-bidir-1440/config.json surround-bidir-1440/model.safetensors \
  --local-dir checkpoints
```

The 1440p checkpoints need about 96 GB of GPU memory for an 81-frame clip; on smaller GPUs, use the 960p ones.

---

## Quick Start

Surround generates a video from a few input images, a camera path and a prompt. The example scene in
[`demo/nyc_living`](demo/nyc_living) (from [Zip-NeRF](https://jonbarron.info/zipnerf/)) has all three:

```bash
# Reconstruct the input images into a point cloud with MapAnything:
python -m surround.tools.point_cloud_from_images --images demo/nyc_living/images --output work/cloud.npz

# Render the point cloud along the camera path and generate the video:
python -m surround.generate --images demo/nyc_living/images --points work/cloud.npz \
    --path demo/nyc_living/path.json --prompt demo/nyc_living/prompt.txt \
    --checkpoint checkpoints/surround-bidir-1440 --output outputs/demo
```

https://github.com/user-attachments/assets/07264ae8-8db4-484e-9d26-03a851fa3dfd

The point cloud rendered along the camera path (left) is written to `outputs/demo/render.mp4`, and the generated
video (right) to `outputs/demo/seed1/vision.mp4`. Samples vary with `--seed`; pass `--render outputs/demo/render.mp4`
instead of `--points` and `--path` to try another seed without rendering again.

To use the 960p checkpoint instead, download it and generate from the same render:

```bash
hf download facebook/surround config.json \
  surround-bidir-960/config.json surround-bidir-960/model.safetensors \
  --local-dir checkpoints
python -m surround.generate --images demo/nyc_living/images --render outputs/demo/render.mp4 \
    --prompt demo/nyc_living/prompt.txt --checkpoint checkpoints/surround-bidir-960 --output outputs/demo_960
```

All four checkpoints work the same way.

For your own scene, pass your input images, a prompt describing the scene and a camera path. Camera paths
(`path.json`) hold a frame rate (`fps`) and camera-to-world matrices (`camera_to_world`) in OpenCV axes (+X right,
+Y down, +Z forward), in metres, relative to the first input image's camera, which is the frame MapAnything
reconstructs the input images in. Paths have 4n + 1 cameras, and the autoregressive checkpoints, which generate 7
latent frames per block, need 28k − 3 (81 suits all four). See [docs/custom_scenes.md](docs/custom_scenes.md) for
choosing input images, writing camera paths and conditioning on renders of your own.

---

## License

The majority of Surround is licensed under the FAIR Noncommercial Research
License, however portions of the project are available under separate license
terms: the Cosmos framework in `third_party/cosmos-framework` is licensed under
OpenMDW-1.1, apart from the files Meta added to it, which are under the FAIR
Noncommercial Research License as their headers state. See [LICENSE](LICENSE).

## Citation

```bibtex
@misc{vuong2026surround,
  title  = {{Surround}: Camera-Controllable 360° Video Generation
            from Sparse Views via Persistent {3D} Conditioning},
  author = {Vuong, Khiem and Keetha, Nikhil and Sch{\"o}nberger, Johannes
            and Bertoni, Lorenzo and Richardt, Christian and Rota Bul{\`o}, Samuel
            and Ramanan, Deva and Narasimhan, Srinivasa
            and Kontschieder, Peter and Hedman, Peter},
  year   = {2026}
}
```
