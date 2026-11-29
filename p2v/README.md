# ProxyVerse proxy-to-video baselines

Code for the two proxy-to-video baselines of ProxyVerse: a **driving** baseline trained on the driving training split and a
**multi-domain** baseline trained on the driving, indoor and outdoor training splits. Both generate a 49-frame video at 480p from
the first real frame, a text prompt and the rendering of the proxy (the compact 4D scene) along the same camera path.

## Model

- Backbone: Wan2.2-TI2V-5B (diffusers format), frozen.
- Control branch in the style of VACE: every third of the 30 DiT blocks is copied (10 blocks, initialised from the backbone); the proxy
  video is encoded with the same VAE, passed through the copied blocks, and added back to the backbone through zero-initialised
  projections (1.741 B parameters).
- LoRA adapters (rank 32, alpha 32) on the attention and MLP linear layers of the 30 backbone blocks (80.6 M parameters).
- First-frame conditioning is the native TI2V one (clean first-frame latent with timestep 0). Flow-matching loss, shift 5.0.

Files: `common.py` (data reading, model, sampler), `lora.py`, `sampler.py` (hierarchical training sampler), `ctl_crop.py`
(optional control-only crop), `train.py`, `generate.py`, `scripts/`.

## Installation

```bash
conda create -n proxyverse-p2v python=3.11 -y && conda activate proxyverse-p2v
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
# ffmpeg with libx264 must be available (on PATH, or set FFMPEG=/path/to/ffmpeg)
```

## Weights

| file | content |
|---|---|
| `Wan2.2-TI2V-5B-Diffusers/` | base model in diffusers format, from the official Wan2.2 release |
| `p2v_driving.pt` | driving baseline (control branch + LoRA, bf16, about 3.6 GB) |
| `p2v_multidomain.pt` | multi-domain baseline (control branch + LoRA, bf16, about 3.6 GB) |

In the weights repository (plain tar, no compression; see `../docs/WEIGHTS.md`): `Wan2.2-TI2V-5B-Diffusers.tar` (31.85 GiB) unpacks to `Wan2.2-TI2V-5B-Diffusers/`; `p2v_multidomain_m4_step020000.tar` unpacks to `p2v_multidomain_m4_step020000/step020000.pt` (= `p2v_multidomain.pt`); `p2v_driving_m3adonly_step020000.tar` unpacks to `p2v_driving_m3adonly_step020000/step020000.pt` (= `p2v_driving.pt`). Unpack with `tar -xf <package> -C <dir>` (about 38.6 GiB for all three). Set `P2V_BASE` to the unpacked base-model directory; the baseline checkpoints are passed with `--ckpt`.

## Data index

Training and inference read a JSON list of clips. Fields:

| field | meaning |
|---|---|
| `key`, `domain` | unique clip name; `ad` (driving), `indoor` or `outdoor` |
| `subset`, `group` | source dataset (e.g. `physai`, `waymo`, `nuscenes`, `nymeria`) and sampling group (clips of one group never cross splits) |
| `rgb` / `frames` / `frames_dir` | input video: mp4, list of frame paths, or a frame directory (`frames_pat`, default `{:05d}.jpg`) |
| `ctl` | proxy rendering (mp4), frame-aligned with the input |
| `n`, `fps`, `W`, `H` | number of frames, frame rate, input size after `crop` |
| `crop` | optional `[top, bottom, left, right]` fractions cropped from input and proxy |
| `ctl_crop` | optional crop applied to the proxy video only (see `ctl_crop.py`) |
| `stride` | optional frame step |
| `split` | `train`, `val_holdout`, `test_holdout`, ... |
| `test_start` | optional start frame of the evaluation window |
| `caption` | optional; otherwise a per-domain template is used |
| `scene_json` | optional proxy scene file, copied into the evaluation inputs |

Frames are resized to height 480; training takes a random horizontal crop to a multiple of 32 pixels and a random 49-frame window;
evaluation uses the centre crop and the window starting at `test_start`.

## Inference

```bash
export P2V_BASE=/path/to/Wan2.2-TI2V-5B-Diffusers
# one GPU
python generate.py --index test_index.json --model vace --ckpt p2v_multidomain.pt --cfg 3.0 --steps 40 \
    --inputs_dir eval_inputs/ --out videos/multidomain/
# several GPUs (sharded), optional key list
P2V_BASE=$P2V_BASE INDEX=test_index.json CKPT=p2v_multidomain.pt INPUTS=eval_inputs/ OUT=videos/multidomain/ \
    GPUS=0,1,2,3 KEYS=keys.txt bash scripts/generate.sh
```

`generate.py` first stores the evaluation window of every clip as `eval_inputs/<key>/{arrays.npz, ctrl.mp4, ref.mp4, item.json}`
(also available alone with `--prep_only`, no GPU), then writes `videos/<name>/<key>.mp4`. Sampling: UniPC, 40 steps, guidance 3.0,
seed 0 for every clip. `--ctl_mode blank` replaces the proxy with an all-zero video (the "w/o proxy" setting). Roughly one
minute per clip on one 80 GB GPU.

## Training

Both baselines are trained in two stages on 8 GPUs with 80 GB each (one clip per GPU and step, about 46 GB per GPU, about 3.7 s per
step).

| | stage 1 | stage 2 |
|---|---|---|
| driving | driving index, control branch, steps 0 to 10,000 | resume stage 1, + LoRA, steps 10,000 to 20,000 |
| multi-domain | driving + indoor index, domain weights 1:1, control branch, steps 0 to 8,000 | from the stage-1 step-8,000 weights, driving + indoor + outdoor index, domain weights 1:1:0.25, + LoRA, steps 8,000 to 20,000 |

Shared settings: AdamW, learning rate 5e-5 (200 warm-up steps, then constant), gradient clipping 1.0, bf16 autocast, gradient
checkpointing, caption dropout 0.1, seed 1234, hierarchical sampling domain -> dataset -> group -> clip with dataset weights
nuScenes 23.32, PhysicalAI-AV 42.23, Waymo 29.43 and group weight (clips per group)^0.75 for indoor. Stage 2 adds LoRA (rank 32,
learning rate 1e-4), gradient accumulation 2 (16 clips per optimizer step), weight decay 0.1 and control dropout 0.05.
The released checkpoints are the stage-2 weights at step 20,000.

```bash
export P2V_BASE=/path/to/Wan2.2-TI2V-5B-Diffusers
DRIVING_INDEX=driving_train.json RUNS=runs GPUS=0,1,2,3,4,5,6,7 bash scripts/train_driving.sh
STAGE1_INDEX=driving_train.json,indoor_train.json STAGE2_INDEX=driving_train.json,indoor_train.json,outdoor_train.json \
    RUNS=runs GPUS=0,1,2,3,4,5,6,7 bash scripts/train_multidomain.sh
```

Each run directory holds `train.log`, `loss.jsonl`, `loss_subset.jsonl` (loss per dataset), `samples_log/` (every drawn clip, start
frame and crop), preview videos in `samples/` and checkpoints in `ckpt/` (`stepXXXXXX.pt`: control branch + LoRA; `latest.pt`: with
optimizer state for `--resume`). Text embeddings are cached in `$P2V_CACHE` (default `./cache`).

## Reproducing the tables

Generate the test videos of both baselines as above, then follow `eval/README.md`.

## License

Code: MIT (see `../LICENSE`). Weights: see `../docs/WEIGHTS.md`.
