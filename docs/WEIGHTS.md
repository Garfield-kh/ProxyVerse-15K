# Weights

The weights are hosted in the Hugging Face repository
[ProxyVerse-15K-weights](https://huggingface.co/kehong/ProxyVerse-15K-weights) as 8 uncompressed tar archives (45.6 GiB in total).
Each archive unpacks into a directory of the same name. `$PV_ROOT` is the download directory, `$WT` the directory you unpack into.

## Baseline weights (CC BY-NC 4.0)

| Archive | Size | Unpacks to | Used for | How to pass it |
|---|---|---|---|---|
| `v2p_mixed_jmix27_r65f_step012000.tar` | 0.39 GiB | `$WT/v2p_mixed_jmix27_r65f_step012000/{head,traj,ghead,bev,joint}_step012000.pt` | v2p, mixed model (main result; 27 classes; driving + outdoor + indoor) | `--ckpt $CK/head_step012000.pt` etc.; stitching config `configs/stitch_fixed27.json` |
| `v2p_driving_jad15on_r45_step030000.tar` | 0.39 GiB | `$WT/v2p_driving_jad15on_r45_step030000/{head,traj,ghead,bev,joint}_step030000.pt` | v2p, driving-only model (15 classes) | step 030000; `configs/stitch_fixed15.json` |
| `p2v_multidomain_m4_step020000.tar` | 3.39 GiB | `$WT/p2v_multidomain_m4_step020000/step020000.pt` | p2v, multi-domain baseline | `generate.py --ckpt` |
| `p2v_driving_m3adonly_step020000.tar` | 3.39 GiB | `$WT/p2v_driving_m3adonly_step020000/step020000.pt` | p2v, driving baseline | `generate.py --ckpt` |

The five v2p files are `head_` (A, dense centres), `traj_` (B, trajectories), `ghead_` (C, ground), `bev_` (D, BEV structure) and
`joint_` (all four heads in one file, used for D-head inference and resuming training). The md5 sums of the p2v checkpoints are in
`p2v/WEIGHTS.md`. These weights were trained with data derived from the Waymo Open Dataset and are limited to non-commercial use.

## Third-party weights (bundled as-is, own licenses)

| Archive | Size | Unpacks to | Used for | Environment variables |
|---|---|---|---|---|
| `Wan2.2-TI2V-5B-Diffusers.tar` | 31.85 GiB | `$WT/Wan2.2-TI2V-5B-Diffusers/` (official diffusers format) | p2v base model (frozen); Apache-2.0 | `P2V_BASE=$WT/Wan2.2-TI2V-5B-Diffusers` |
| `Pi3X.tar` | 5.07 GiB | `$WT/Pi3X/{model.safetensors,config.json,...}` | v2p backbone (frozen); camera and depth metrics of the p2v evaluation; CC BY-NC 4.0 | v2p: `PI3X_CKPT=$WT/Pi3X/model.safetensors`; evaluation: `PI3_CKPT=$WT/Pi3X` |
| `Pi3_code.tar` | 0.04 GiB | `$WT/Pi3_code/` (checkout of https://github.com/yyfz/Pi3) | same as above; license: see upstream | v2p: `PI3_ROOT=$WT/Pi3_code`; evaluation: `PI3_REPO=$WT/Pi3_code` |
| `eval_weights.tar` | 1.10 GiB | `$WT/eval_weights/i3d_torchscript.pt`, `groundingdino_swint_ogc.pth`, `bert-base-uncased/` | p2v evaluation: FVD, object recall; I3D: see upstream, GroundingDINO and BERT: Apache-2.0 | `I3D=...`, `GDINO_CKPT=...`, `GDINO_BERT=...` |

## Unpack

```bash
export WT=~/proxyverse_weights; mkdir -p $WT && cd $WT
(cd $PV_ROOT/weights && md5sum -c CHECKSUMS.md5)          # optional: verify first
for f in $PV_ROOT/weights/*.tar; do tar -xf $f; done      # about 45.6 GiB
export P2V_BASE=$WT/Wan2.2-TI2V-5B-Diffusers PI3_ROOT=$WT/Pi3_code PI3X_CKPT=$WT/Pi3X/model.safetensors
```

If `PI3_ROOT` / `PI3X_CKPT` are not set, v2p looks for `Pi3_code/` and `Pi3X/model.safetensors` in `$PV_WEIGHTS`, `$PV_ROOT/weights`
and `<repository root>/weights`, and raises an error naming the variables to set if nothing is found.

## Not included

| Item | Used for | What to do |
|---|---|---|
| GroundingDINO code | object recall of the p2v evaluation (driving only), `GDINO_REPO` | build its CUDA ops locally, see `p2v/eval/README.md` |
| LPIPS AlexNet weights | LPIPS metric | downloaded by torch hub on first use (set `TORCH_HOME` on offline machines) |
| Other training steps of v2p / p2v | resuming, comparisons | not released |
| Perception models used for data construction | data construction (described in the paper) | not released |
