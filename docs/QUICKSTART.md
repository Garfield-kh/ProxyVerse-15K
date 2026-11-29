# Quick start

Step-by-step commands for setting up the environments and running both baselines on the 9 sample clips.
Back to the [main README](../README.md).

## Setup

### 1. Code, data and weights

The commands below use two roots: `$PV_CODE`, the clone of this repository, and `$PV_ROOT`, the directory that receives the Hugging
Face downloads (`data/` and `weights/`).

```bash
git clone https://github.com/Garfield-kh/ProxyVerse-15K.git
export PV_CODE=$PWD/ProxyVerse-15K
export PV_ROOT=~/proxyverse; mkdir -p $PV_ROOT

# Data is gated: request access on the dataset page first, then log in.
huggingface-cli login
# Start with the 9 sample clips (about 0.8 GiB, no unpacking needed):
huggingface-cli download kehong/ProxyVerse-15K-data --repo-type dataset \
    --include "data/samples/*" --local-dir $PV_ROOT
# Weights (about 45.6 GiB in total):
huggingface-cli download kehong/ProxyVerse-15K-weights --local-dir $PV_ROOT
```

The data card describes each package and how to unpack and verify it. The weights card lists each tar and its environment
variables (also in `docs/WEIGHTS.md`). Unpack the weights into a directory of your choice, referred to as `$WT` below:

```bash
export WT=~/proxyverse_weights; mkdir -p $WT && cd $WT
(cd $PV_ROOT/weights && md5sum -c CHECKSUMS.md5)
for f in $PV_ROOT/weights/*.tar; do tar -xf $f; done
export P2V_BASE=$WT/Wan2.2-TI2V-5B-Diffusers PI3_ROOT=$WT/Pi3_code PI3X_CKPT=$WT/Pi3X/model.safetensors
```

### 2. Python environments

Both baselines use Python 3.11 and CUDA 12.8 wheels; the pinned versions are those that produced the reported numbers.

```bash
# v2p
python3.11 -m venv env_v2p && . env_v2p/bin/activate
pip install -r $PV_CODE/v2p/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e $PV_CODE/v2p          # optional; scripts/*.py add the package root to sys.path themselves
python -B $PV_CODE/v2p/tests/test_smoke.py   # CPU only, last line: SMOKE_OK

# p2v
python3.11 -m venv env_p2v && . env_p2v/bin/activate
pip install -r $PV_CODE/p2v/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
export FFMPEG=$(which ffmpeg)              # any ffmpeg with libx264; required even for --prep_only
```

Notes:

- If `pip` stalls because of a global pip configuration with an unreachable index, `uv pip install --python <env>/bin/python -r
  <requirements> --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match` avoids it.
- Without a system ffmpeg: `pip install imageio-ffmpeg && export FFMPEG=$(python -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())")`.
- Keep `xformers` installed for v2p; the Pi3 code uses it when present.
- p2v evaluation needs up to three further environments (`p2v/eval/requirements_{metrics,lpips,objdet}.txt`). On servers
  without libGL, replace `opencv-python` with `opencv-python-headless==4.11.0.86` after installing the metrics environment.
- On shared machines, set `GPU=<your card id>`; the commands below use `CUDA_VISIBLE_DEVICES=$GPU`.

## Running the baselines on the 9 sample clips

`data/samples/` of the dataset holds 9 complete test clips (driving 3, outdoor 3, indoor 3: scenes, renderings, real frames). This
is the runnable minimal example.

### 0. Prepare inputs (CPU, a few seconds, needs only numpy)

```bash
WK=<your work dir>          # not inside data/samples/
PV_ROOT=$PV_ROOT python3 $PV_CODE/tools/run_baselines/prepare_inputs.py $WK      # reads $PV_ROOT/data/samples/
```

This writes v2p inputs under `$WK/v2p/{ad,oi}/` and p2v indices `$WK/p2v/index_{paper,gold,auto}.json`.

### 1. v2p: real frames → proxy scene

Input is a calibrated video (images, intrinsics, camera poses; poses are inputs, not predicted). The model is a frozen Pi3X backbone
with four jointly trained heads: dense 3D box centres (A), clip-level trajectories (B), ground (C) and BEV structure (D).

Driving (items-table entry point):

```bash
cd $PV_CODE/v2p
export CUDA_VISIBLE_DEVICES=$GPU
CK=$WT/v2p_mixed_jmix27_r65f_step012000; ST=012000; SET=configs/stitch_fixed27.json
A=$WK/v2p/ad; K=waymo_11799592541704458019_9828_750_9848_750      # or nuscenes_scene-0221
O=$WK/out/v2p_mix/$K; mkdir -p $O; echo $K > $O/key.txt
python -B scripts/infer_dense.py infer --items $A/items.tsv --keys $K --allow_test --ckpt $CK/head_step$ST.pt --out $O/pred_raw
python -B scripts/infer_traj_cache.py --items $A/items.tsv --keys $K --allow_test 1 --ckpt $CK/head_step$ST.pt --out $O/tc --stride 12 --percep r26
python -B scripts/infer_traj.py infer --times $A/times.npz --cache $O/tc --ckpt $CK/traj_step$ST.pt --out $O/traj --allow_test 1
python -B scripts/ground.py infer --items $A/items.tsv --keys $K --allow_test --ckpt $CK/ghead_step$ST.pt --out $O/gpred
python -B scripts/infer_bev.py --ckpt $CK/joint_step$ST.pt --items $A/items.tsv --keys_file $O/key.txt --bev_root $A/bevlab_test --out $O/evald --peek 2 --dump 1
# CPU post-processing -> proxy scene
python -B scripts/stitch.py stitch --run $O/traj --labels $A/labels_ad_test --name st --set $SET --keys $K --workers 4
python -B -W ignore scripts/ground.py bev --pred $O/gpred --items $A/items.tsv --allow_test --keys $K --out $O/ground
python -B scripts/export_ad.py --dump $O/evald/dump --tracks $O/traj/st --keys $K --out $O/exp --bnd_cut 1 --regularize 0 --ground_dir $O/ground
python -B scripts/fixrules.py --export $O/exp --keys $K --out $O/fix
python -B scripts/persist.py --scene $O/fix/$K/scene_r41.json --out $O/pers/$K/scene_r41.json --cams $A/cams/$K.json --cam_margin 2.5
python -B scripts/fixground.py --no_g --key $K --export $O/pers/$K/scene_r41.json --pred $O/gpred --cams $A/cams/$K.json --out $O/final
```

Output: `$O/final/$K/scene_r41.json`. For the driving-only model use
`CK=$WT/v2p_driving_jad15on_r45_step030000; ST=030000; SET=configs/stitch_fixed15.json`.

Outdoor and indoor (label-directory entry point, same path as the test runs):

```bash
cd $PV_CODE/v2p
CK=$WT/v2p_mixed_jmix27_r65f_step012000; OI=$WK/v2p/oi
K=outdoor_wbx01; DOM=outdoor            # or indoor_nym_Loc25_m2xl28v_216_240__gold with DOM=indoor
O=$WK/out/v2p_mix/$K
KEYS_OUTDOOR=$K KEYS_INDOOR=$K TIMES=$OI/times_test.npz PY=python bash scripts/test_oi_gpu.sh $CK 012000 $OI $O $GPU $DOM
```

The CPU post-processing for outdoor (`export_outdoor.py`, `fixrules.py`, `persist.py --fps 15`, `fixground.py`, optional
`smoothcam.py`) and indoor (`export_indoor.py --d_cats wall --min_cells 12`, `fixrules.py`, `indoor_fix.py fix`,
`indoor_rules.py fix --fps 15`, `persist.py --fps 15 --cam_margin 0.3`) is described in `v2p/README.md`.
A run succeeded when `$O/GPU_DONE` exists, `$O/gpu_bad` is empty and the last line of `$O/status` is `GPU_DONE failed stages [ ]`.

Memory: about 18 GB per A/B/C process and about 23 GB for the D head. The proxy renderer is not part of this release, so v2p output
stops at the scene json.

### 2. p2v: first frame + proxy rendering + text → 49-frame video

The model is frozen Wan2.2-TI2V-5B with a VACE-style control branch (10 copied DiT blocks, 1.741 B parameters) and LoRA adapters
(rank 32, 80.6 M parameters). It generates 49 frames at 480p.

```bash
cd $PV_CODE/p2v
export P2V_BASE=$WT/Wan2.2-TI2V-5B-Diffusers P2V_CACHE=$WK/p2v_cache
K=outdoor_wbx240                        # any of the 9 clips; omit --keys to run all 9
# input windows only (CPU, no model)
python -B generate.py --index $WK/p2v/index_paper.json --model vace --out $WK/out/p2v_multi --inputs_dir $WK/p2v_inputs_paper --keys $K --prep_only
# generation (GPU), multi-domain baseline
CUDA_VISIBLE_DEVICES=$GPU python -u generate.py --index $WK/p2v/index_paper.json --model vace \
  --ckpt $WT/p2v_multidomain_m4_step020000/step020000.pt --cfg 3.0 --steps 40 \
  --inputs_dir $WK/p2v_inputs_paper --keys $K --out $WK/out/p2v_multi
```

- Driving baseline: `--ckpt $WT/p2v_driving_m3adonly_step020000/step020000.pt`.
- Without proxy control (ablation): add `--ctl_mode blank`.
- Automated renderings as control: `--index $WK/p2v/index_auto.json` with a separate `--inputs_dir` (windows are cached by clip name).

Sampling is UniPC, 40 steps, guidance 3.0, seed 0. One clip takes about one minute on an 80 GB GPU; peak memory is about 26 GB, so a
24 GB card is not enough. Outputs generated on different hardware are close to, but not bit-identical with, the released videos;
compare metrics, not md5 sums.

### 3. Scoring generated videos

```bash
E=$PV_CODE/p2v/eval/p2v; echo outdoor_wbx240 > $WK/keys.txt
export PI3_REPO=$WT/Pi3_code PI3_CKPT=$WT/Pi3X CUDA_VISIBLE_DEVICES=$GPU TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
python -B $E/precheck.py --inputs $WK/p2v_inputs_paper --gen_dirs "multi=$WK/out/p2v_multi" --keys @$WK/keys.txt
python -B -u $E/video_metrics.py --inputs $WK/p2v_inputs_paper --gen_dirs "multi=$WK/out/p2v_multi" --cam_skip_first 1 --out $WK/out/metrics_a4.json
```

`video_metrics.py` scores every clip under `--inputs`, so keep only the clips you want there. The full metric set (PSNR, SSIM,
LPIPS, camera rotation and ATE, object recall, FVD, depth AbsRel), its protocol and the per-method runner `run_p2v_metrics.sh` are
documented in `p2v/eval/README.md`.

## Training

- **v2p**: 8 GPUs, `python -m torch.distributed.run --nproc_per_node 8 scripts/joint.py train $ARGS`, with arguments from
  `configs/train_ad15.json` (driving) or `configs/train_mix27_stage1.json` → `train_mix27_stage2.json` (mixed). See `v2p/README.md`.
- **p2v**: two stages on 8 × 80 GB GPUs, `scripts/train_driving.sh` and `scripts/train_multidomain.sh`. Settings are in
  `p2v/README.md`.

The training indices and v2p training labels used for the released weights are not included, and the current documentation does
not describe how to rebuild them from the unpacked data. The lists of training clips per baseline and stage are in `data/lists/`
(`train_*.txt`) and in the `train_*` columns of `data/MANIFEST_FINAL.tsv` of the dataset.

## Limitations

- **Paper tables cannot be fully reproduced from the release.** The test inputs used for the tables (v2p labels, BEV records and
  items tables; p2v test index and stored input windows) are not distributed. The 9 sample clips are the runnable minimal example.
- **The proxy renderer is not part of this repository.** v2p output stops at the scene json. The rendering steps of
  `tools/ext_drive_edit/` need an external renderer, specified through `PV_RENDER_GN_DIR`, `PV_TAPE_DIR`, `PV_RENDER_PATH` and `PV_VT_DIR`
  (see its README); the v2p, p2v and edit steps are not affected.
- Re-running the data construction does not reproduce scenes object for object.
- v2p GPU inference is not bit-reproducible; repeated runs on the same machine have identical structure and differ by about 1e-4
  in a few values.

