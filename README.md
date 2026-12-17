<div align="center">

# ProxyVerse-15K

### Scaling Editable 3D Proxies for Real Video through Harness Distillation

[![Project Page](https://img.shields.io/badge/Project-Page-2f7f93)](https://garfield-kh.github.io/ProxyVerse-15K/)
[![Data](https://img.shields.io/badge/🤗%20Data-ProxyVerse--15K-ffcc4d)](https://huggingface.co/datasets/kehong/ProxyVerse-15K-data)
[![Weights](https://img.shields.io/badge/🤗%20Weights-baselines-ffcc4d)](https://huggingface.co/kehong/ProxyVerse-15K-weights)
[![arXiv](https://img.shields.io/badge/arXiv-2611.36315-b31b1b)](https://arxiv.org/abs/2611.36315)
[![License](https://img.shields.io/badge/Code-MIT-555)](LICENSE)

<img src="assets/teaser.gif" width="90%" alt="Real video and its frame-aligned 3D proxy across driving, outdoor and indoor scenes">

**14,923 real-video clips · 112 hours · driving / outdoor / indoor — each paired with a frame-aligned, editable 3D proxy.**

</div>

## Updates

- The low-cost, open-model Harness is available for [driving](harness/ad/) and [indoor](harness/indoor/) scenes. Start with the [sample walkthrough](harness/README.md#start-with-a-driving-sample) or the [DeepSeek workflow](harness/ad/open_model/teacher/). Indoor reconstruction requires prepared scene and home priors.

- The gold-standard part of the data-generation harness is released in [`harness/`](harness/), with one end-to-end sample
  per line (outdoor, indoor, nuScenes, Waymo) on [Hugging Face](https://huggingface.co/datasets/kehong/ProxyVerse-15K-data/tree/main/harness/gold_samples).

## Highlights

- **Real video ↔ editable 3D proxy, at scale.** Every clip comes with a 4D proxy scene: typed primitives, posed object and human
  templates and the camera path. Proxies can be rendered from new views and edited object by object.
- **Three domains.** Driving (PhysicalAI-AV, Waymo, nuScenes), outdoor walking (Sekai, MiraData) and indoor egocentric (Nymeria).
- **Harness distillation.** A strong multimodal model refines proxies on a small gold set; recurring fixes are distilled into
  detectors, repairs and narrow visual checks that open models run on the full corpus.
- **Two baselines.** **v2p** (video → proxy, a frozen Pi3X backbone with four trained heads) and **p2v** (proxy → video, a control
  branch on a frozen Wan2.2-TI2V-5B), plus an end-to-end loop: real video → proxy → edit → new video.

## How it is built

<img src="assets/pipeline.png" width="100%" alt="Pipeline: perception and initialization, human-guided refinement, harness distillation, scaling with open models">

A strong model and a human refine proxies on a small gold set; each recurring fix becomes a detector, a repair or a narrow
visual question. Open models then execute this harness on the remaining clips, with no new training.

## Dataset at a glance

| Domain | Sources | Clips | Gold (test) | Clip format |
|---|---|---:|---:|---|
| Driving | PhysicalAI-AV, Waymo, nuScenes | 3,520 | 185 | ~20 s, 10–12 fps, metres |
| Outdoor walking | Sekai, MiraData | 2,321 | 60 | 60 s, 15 fps |
| Indoor egocentric | Nymeria | 9,082 | 866 | 24 s, 15 fps, metres |

The data is hosted on Hugging Face behind a short access form. Some sources cannot be redistributed (PhysicalAI-AV, most of
MiraData); see the [data card](https://huggingface.co/datasets/kehong/ProxyVerse-15K-data) for exactly what is included.

## Quick start

```bash
git clone https://github.com/Garfield-kh/ProxyVerse-15K.git && cd ProxyVerse-15K
export PV_CODE=$PWD PV_ROOT=~/proxyverse; mkdir -p $PV_ROOT

# 9 sample clips (≈0.8 GB): request access on the dataset page, then
huggingface-cli login
huggingface-cli download kehong/ProxyVerse-15K-data --repo-type dataset --include "data/samples/*" --local-dir $PV_ROOT
# baseline weights (≈45.6 GB)
huggingface-cli download kehong/ProxyVerse-15K-weights --local-dir $PV_ROOT

# prepare inputs for both baselines from the samples (CPU, a few seconds)
WK=<your work dir>   # not inside data/samples/
python3 $PV_CODE/tools/run_baselines/prepare_inputs.py $WK
```

Step-by-step commands for environments, v2p inference, p2v generation and scoring are in **[docs/QUICKSTART.md](docs/QUICKSTART.md)**.

## Baselines and weights

Two baselines in opposite directions: **p2v** turns a proxy render into a real-looking video, **v2p** recovers an editable proxy
from a real video.

<img src="assets/baselines.png" width="100%" alt="(a) Proxy-to-video on Wan2.2-TI2V-5B with a control branch; (b) video-to-proxy on Pi3X with four heads">

| Model | Task | Base | Weights |
|---|---|---|---|
| v2p, mixed | video → proxy, all domains | frozen Pi3X + 4 heads (boxes, tracks, ground, BEV structure) | `v2p_mixed_jmix27_r65f_step012000` |
| v2p, driving | video → proxy, driving | same | `v2p_driving_jad15on_r45_step030000` |
| p2v, multi-domain | first frame + proxy render + text → 49-frame video | frozen Wan2.2-TI2V-5B + VACE-style control branch + LoRA | `p2v_multidomain_m4_step020000` |
| p2v, driving | same, driving | same | `p2v_driving_m3adonly_step020000` |

Details: [v2p/README.md](v2p/README.md) · [p2v/README.md](p2v/README.md) · [p2v/eval/README.md](p2v/eval/README.md) (metrics) ·
[docs/WEIGHTS.md](docs/WEIGHTS.md).

## Repository layout

```
v2p/                     video-to-proxy: model, training, inference, post-processing, evaluation
p2v/                     proxy-to-video: training, generation; eval/ holds the metrics
tools/run_baselines/     inputs for both baselines from the 9 sample clips
tools/frames_mp4/        restore image frames from the compact frame files of the dataset
tools/ext_drive_edit/    external driving video -> v2p -> proxy edit -> p2v
docs/                    data overview, weights, script index, quick start
harness/                 data-generation harness: Gold and driving / indoor open-model pipelines
```

## Limitations

- The 9 sample clips are the runnable example; the full test inputs used for the paper tables are not distributed.
- v2p output stops at the scene json; the scene renderer is in `harness/` (see `harness/README.md`).
- GPU inference is not bit-reproducible across machines; compare metrics, not checksums.

## License

Code: [MIT](LICENSE). Our data and weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), research use only.
Content derived from the source datasets stays under each source's terms (Waymo Open Dataset weights and data are
non-commercial). The full table of sources and licenses is in [docs/LICENSES.md](docs/LICENSES.md).

## Citation

```bibtex
@misc{gong2026proxyverse,
  title         = {ProxyVerse-15K: Scaling Editable 3D Proxies for Real Video through Harness Distillation},
  author        = {Gong, Kehong and Hou, Guanli and Zheng, Xiaoxu and Lee, Seunghun and Xu, Mingxi and Li, Zhengyu and Jin, Daisheng and Zhou, Yichen and Wu, Weijia and He, Xiaoyu and Zhang, Mingyuan and Mi, Michael Bi},
  year          = {2026},
  eprint        = {2611.36315},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.36315}
}
```

Questions and issues: GitHub Issues, or the Discussions of the Hugging Face pages.
