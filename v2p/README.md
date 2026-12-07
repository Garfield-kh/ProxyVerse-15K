# ProxyVerse v2p: video → proxy perception baseline

Input: a calibrated video (images + camera intrinsics + camera poses; poses are inputs, not predicted). Output: 3D object boxes and
their trajectories, a ground layer and building / wall / fence structures, exported as a proxy scene json.
Model: a frozen Pi3X backbone + four jointly trained heads.

| Head | Code | Output |
|---|---|---|
| A dense centre head | `proxyverse_v2p/models/dense.py` (`Head`) | per-frame 3D box candidates (27 or 15 classes) |
| B clip-level trajectory query head | `proxyverse_v2p/models/traj_head.py` (`TrajHead`) | object trajectories inside each 8-frame clip (centre, yaw, visibility, size, score) |
| C ground head | `proxyverse_v2p/models/ground.py` | per-pixel ground class (6 classes) + height relative to the camera |
| D BEV structure head | `proxyverse_v2p/models/bev_head.py` (`BEVHead`) | building / wall / fence occupancy, base and height (per-domain BEV grid) |

Joint model and training loop: `proxyverse_v2p/models/joint.py`; backbone wrapper: `proxyverse_v2p/models/backbone.py`.
Clips of N = 8 frames, sampling gap 3 label frames, input width 518 px; at test time a clip starts every 12 frames
(`configs/infer_test.json`).

```
proxyverse_v2p/models   backbone, heads A-D, joint model + training
proxyverse_v2p/data     clip reader of the trajectory head, BEV label reader
proxyverse_v2p/infer    trajectory clip cache + inference, ground inference on label directories, head D inference + scoring
proxyverse_v2p/post     clip stitching, scene export, display rules, out-of-view persistence, grounding, camera smoothing
proxyverse_v2p/eval     per-frame box scoring, trajectory scoring, ground scoring, tables
scripts/                one command-line entry per tool; test drivers test_{oi,ad}_{gpu,cpu}.sh
configs/                class tables, stitching / display parameters, training arguments of both weight sets, test settings
tests/test_smoke.py     CPU smoke test (imports, configs, --help of every entry, forward pass of heads A / C)
```

## Installation

```
python3.11 -m venv venv && . venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .        # optional: scripts/*.py add this directory to sys.path themselves
```

Backbone: the Pi3 code (https://github.com/yyfz/Pi3) and the Pi3X weights (`model.safetensors` of HF `yyfz233/Pi3X`, CC BY-NC 4.0),
both in the weights repository (`Pi3_code.tar`, `Pi3X.tar`, see `../docs/WEIGHTS.md`). Set

```
export PI3_ROOT=<unpack dir>/Pi3_code             # directory that contains the pi3 package
export PI3X_CKPT=<unpack dir>/Pi3X/model.safetensors
```

If they are not set, the code looks in `$PV_WEIGHTS`, `$PV_ROOT/weights` and `<repository root>/weights`, and raises an error naming
the variable to set when nothing is found.

Smoke test (CPU, no data or weights): `python -B tests/test_smoke.py`, last line `SMOKE_OK`.

Notes:
- The xformers package of `requirements.txt` is used by the Pi3 code automatically; keep it installed to reproduce the reported
  numbers.
- GPU inference is not bit-reproducible: on the same machine and environment, repeated runs have identical structure (number of
  objects, ids, classes, frame ranges) and values that differ by up to about 1e-4.
- The driving per-frame box scorer (`eval_dense_ad.py`, and `eval_traj.py build`) produced the reported numbers with Python 3.8 and
  the versions of `requirements-eval-ad.txt`; with the main environment a few reference boxes change visibility class (counts differ
  by < 0.1 %). For identical numbers: `PY_AD=<python of that environment> bash scripts/test_ad_cpu.sh ...`.

## Weights

Each weight set is a directory with `head_step<S>.pt` (A), `traj_step<S>.pt` (B), `ghead_step<S>.pt` (C), `bev_step<S>.pt` (D) and
`joint_step<S>.pt` (all four heads; used for head D inference and resuming).

| Name | Step | Classes | Training data | Training configs | Archive → directory |
|---|---|---|---|---|---|
| mixed (main result, jmix27_r65f) | 012000 | 27 (`configs/classes_mix27.json`) | driving + outdoor + indoor | `configs/train_mix27_stage1.json` → `train_mix27_stage2.json` | `v2p_mixed_jmix27_r65f_step012000.tar` → `v2p_mixed_jmix27_r65f_step012000/` |
| driving only (jad15on_r45) | 030000 | 15 (`configs/classes_ad15.json`) | driving | `configs/train_ad15.json` | `v2p_driving_jad15on_r45_step030000.tar` → `v2p_driving_jad15on_r45_step030000/` |

Unpack: `tar -xf v2p_mixed_jmix27_r65f_step012000.tar -C <dir>`, then `CK=<dir>/v2p_mixed_jmix27_r65f_step012000; S=012000`
(driving only: `CK=<dir>/v2p_driving_jad15on_r45_step030000; S=030000`). Inference does not read the `args` entry of the files.

## Data format

Per clip: a label file (`<key>.npz` + `<key>.json`: frame numbers, intrinsics `K`, poses `c2w`, boxes, split), a ground label, a
BEV structure record (`<root>/<split>/<key>.pkl`) and frame times (`times.npz`: key → seconds of every label frame). The driving
test additionally uses an items table (`key subset split frames_dir start n W H fps cams_json cams_kind`) and the `pairs` / `side`
tables of the evaluation set. `tools/run_baselines/prepare_inputs.py` writes all of these for the 9 sample clips of the dataset; the
full test inputs of the paper tables are not distributed.

## Single-clip inference (driving items table: images + calibration)

```
CK=<weights dir>; S=012000; IT=one_segment.items.tsv; O=out/seg
python scripts/infer_dense.py infer --items $IT --allow_test --ckpt $CK/head_step$S.pt --out $O/pred_raw          # A: threshold 0.05, top-k 40
python scripts/infer_traj_cache.py --items $IT --allow_test 1 --ckpt $CK/head_step$S.pt --out $O/tc --stride 12 --percep r26
python scripts/infer_traj.py infer --times <times.npz> --cache $O/tc --ckpt $CK/traj_step$S.pt --out $O/traj --allow_test 1   # B
python scripts/ground.py infer --items $IT --allow_test --ckpt $CK/ghead_step$S.pt --out $O/gpred                  # C
python scripts/infer_bev.py --ckpt $CK/joint_step$S.pt --items $IT --bev_root <BEV record dir> --out $O/evald --peek 2 --dump 1   # D
```

`--allow_test` only lifts the protection of the test split. Head D inference (`infer_bev.py`) reads poses and domain from the clip's
BEV record and scores on the way; there is no label-free head D entry in this version.

Scene export:
- driving: `stitch.py stitch` → `ground.py bev` → `export_ad.py --bnd_cut 1 --regularize 0` → `fixrules.py` → `persist.py --cam_margin 2.5` → `fixground.py --no_g`;
- outdoor: `export_outdoor.py`, `fixrules.py`, `persist.py --fps <fps>`, `fixground.py --no_g` or `fixground_gs.py`, optional `smoothcam.py`;
- indoor: `export_indoor.py --d_cats wall --min_cells 12`, `fixrules.py`, `indoor_fix.py fix`, `indoor_rules.py fix --fps <fps>`, `persist.py --fps 15 --cam_margin 0.3`.

The result is a proxy scene json (`scene_r41.json` / `<key>.json`); the scene renderer is in `harness/` (see `harness/README.md`).

Expected output that is not an error: every GPU step prints `Warning, cannot find cuda-compiled version of RoPE2D, using a slow
pytorch version instead` (the pure PyTorch fallback of the Pi3 code). `test_oi_gpu.sh` leaves empty `W0_bad` files in its output
directory (one per worker; empty = no failed step); a run succeeded when `GPU_DONE` exists, `gpu_bad` is empty and the last line of
`status` is `GPU_DONE failed stages [ ]`.

## Test-set evaluation

The scripts that produced the paper's v2p numbers are included, but their test inputs (labels, ground labels, BEV records, items
tables, `pairs` / `side` tables) are not distributed. The commands below show how they are used.

| Set | Commands | Numbers |
|---|---|---|
| driving 185 clips, both weight sets | `scripts/test_ad_gpu.sh` + `scripts/test_ad_cpu.sh` | `out/ad_*/rows_A_all.tsv`, `traj_ev_all.json`, `geval_all.json`, `g*/evald/segacc.json` |
| outdoor test 60 clips, mixed | `scripts/eval_ref_cache.py` + `scripts/test_oi_gpu.sh ... outdoor` + `scripts/test_oi_cpu.sh` | `out/oi_out/TAB.md` (`TAB.json`) |
| indoor unseen homes, 309 windows, mixed | `scripts/merge_test_data.py` + the outdoor commands with `indoor` | `out/oi_in309/TAB.md`, `valmix_indoor.json` |
| matching thresholds 0.5 / 1 / 2 m | `scripts/eval_traj.py score --extra_dist 0.5`, `scripts/eval_dense.py` | `fe_frame.json`, `thr_*.json` |

```
# driving: GPU part sharded over 4 cards, then CPU scoring
bash scripts/test_ad_gpu.sh $CK $S <evalset>.items.tsv <bevlab_test> <times.npz> out/ad_mix 0,1,2,3
PY_AD=$PY_AD bash scripts/test_ad_cpu.sh out/ad_mix <evalset prefix> <labels_ad_test> <ground_ad_test> 8
# outdoor
python scripts/eval_ref_cache.py $T/labels_outdoor_test $T/fcache_outdoor 8          # reference cache, once
TIMES=<times.npz> bash scripts/test_oi_gpu.sh $CK 012000 $T out/oi_out 0,1,2,3 outdoor
bash scripts/test_oi_cpu.sh out/oi_out $T 8                                           # -> out/oi_out/TAB.md
```

- The stitching set follows the number of classes of the checkpoint: 27 (mixed) → `configs/stitch_fixed27.json`, 15 (driving only)
  → `configs/stitch_fixed15.json` (read from `out/ad_*/g0/traj/raw/_meta.json`; a 6th argument overrides it).
- `test_ad_gpu.sh` splits clips over the cards by frame count (LPT). With a different number of cards the raw output of head B can
  differ in the last digits (batches combine different clips; up to about 6e-4), which does not change three-decimal metrics.
- `eval_traj.py score --extra_dist` only adds matching distances; without it the output equals the original one value for value.
- Memory: about 18 GB per GPU process (one A / B / C chain on a card) and about 23 GB for head D; an 80 GB card holds at most 4
  processes.

## Training

8 GPUs, 4 clips per GPU (32 clips = 256 frames per step), Pi3X forward online (frozen). The launch arguments of each run are in
`configs/train_*.json` (placeholders `{DATA}` `{CONFIGS}` `{OUT}` `{INIT}`):
```
ARGS=$(python -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['args']))" configs/train_ad15.json | sed "s#{DATA}#$DATA#g; s#{CONFIGS}#configs#g; s#{OUT}#runs/ad15#g")
python -m torch.distributed.run --nproc_per_node 8 scripts/joint.py train $ARGS
```
The mixed model has two stages: `train_mix27_stage1.json` (30,000 steps), then `train_mix27_stage2.json` (`{INIT}` = the stage-1
`joint_step030000.pt`, 12,000 steps). Checkpoints: `<out>/ckpt/{joint,head,traj,ghead,bev}_step<N>.pt` every 4,000 steps,
`<out>/last.pt` every 500 steps (`--resume`). The training labels are not distributed.
