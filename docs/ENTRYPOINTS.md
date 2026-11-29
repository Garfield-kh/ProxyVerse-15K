# Script index

Task → script → input / output → where it is documented. Paths are relative to the repository root. "Inputs released" says whether
the inputs used in the documentation are part of the release (the 9 sample clips are; the full test inputs of the paper tables are not).

## 1. Minimal example (sample clips)

| Task | Script | Input → output | Documentation | Inputs released |
|---|---|---|---|---|
| Build run directories for both baselines on the 9 sample clips | `tools/run_baselines/prepare_inputs.py <work dir>` | `$PV_ROOT/data/samples/` → `<work dir>/v2p/{ad,oi}/…`, `<work dir>/p2v/index_{paper,gold,auto}.json` | main `README.md`, "Running the baselines" | yes (numpy only) |

## 2. Video-to-proxy baseline (v2p)

Run from `v2p/`; set `PI3_ROOT` and `PI3X_CKPT` first (`docs/WEIGHTS.md`).

| Task | Script | Input → output | Documentation | Inputs released |
|---|---|---|---|---|
| Smoke test (CPU, no data, no weights) | `tests/test_smoke.py` | – → last line `SMOKE_OK` | `v2p/README.md`, "Installation" | – |
| Head A: per-frame 3D boxes | `scripts/infer_dense.py infer` | items table + `head_step*.pt` → `pred_raw/` | `v2p/README.md`, "Single-clip inference" | samples |
| Head B: clip trajectories | `scripts/infer_traj_cache.py` → `scripts/infer_traj.py infer` | items table + `head_`, `traj_step*.pt` + frame times → `tc/`, `traj/` | same | samples |
| Head C: ground | `scripts/ground.py infer` | items table + `ghead_step*.pt` → `gpred/` | same | samples |
| Head D: BEV structure | `scripts/infer_bev.py` | items table + `joint_step*.pt` + BEV records → `evald/` | same (no label-free entry) | samples |
| Outdoor / indoor, all four heads | `scripts/test_oi_gpu.sh <ckpt dir> <step> <test data> <out> <cards> outdoor\|indoor` | label directories (labels / ground / bev / times) → per-head outputs | `v2p/README.md` | samples |
| Driving, all heads (sharded over cards) | `scripts/test_ad_gpu.sh` | items table, BEV records, frame times → `out/ad_*/g*/` | `v2p/README.md` | no |
| Post-processing to a proxy scene (driving) | `scripts/stitch.py stitch` → `ground.py bev` → `export_ad.py` → `fixrules.py` → `persist.py` → `fixground.py` | head outputs → `final/<clip>/scene_r41.json` | `v2p/README.md`, main `README.md` | samples (CPU) |
| Post-processing (outdoor) | `stitch.py` → `export_outdoor.py` → `fixrules.py` → `persist.py` → `fixground.py` → (optional) `smoothcam.py` | same → `final/<clip>/scene_r41.json` | `v2p/README.md` | samples (CPU) |
| Post-processing (indoor) | `stitch.py` → `export_indoor.py` → `fixrules.py` → `indoor_fix.py fix` → `indoor_rules.py fix` → `persist.py` | same → `final/<clip>.json` | `v2p/README.md` | samples (CPU) |
| Scoring: driving 185 clips | `scripts/test_ad_cpu.sh` (calls `eval_dense_ad.py`, `eval_traj.py`, ground scoring) | predictions + evaluation set + labels → `rows_A_all.tsv`, `traj_ev_all.json`, `geval_all.json` | `v2p/README.md` | no; Python 3.8 scorer environment (`PY_AD`) |
| Scoring: outdoor 60 / indoor 309 | `scripts/eval_ref_cache.py` → `scripts/test_oi_cpu.sh`; indoor first `scripts/merge_test_data.py` | predictions + labels → `TAB.md` | `v2p/README.md` | no |
| Matching-threshold table | `scripts/eval_traj.py score --extra_dist 0.5`, `scripts/eval_dense.py` | predictions → `fe_frame.json`, `thr_*.json` | `v2p/README.md` | no |
| Training | `python -m torch.distributed.run --nproc_per_node 8 scripts/joint.py train $ARGS`, arguments in `configs/train_{ad15,mix27_stage1,mix27_stage2}.json` | training labels, ground labels, BEV labels, frame times → `<out>/ckpt/` | `v2p/README.md`, "Training" | no (8 GPUs) |

## 3. Proxy-to-video baseline (p2v)

Run from `p2v/`; set `P2V_BASE`, `P2V_CACHE`, `FFMPEG` first.

| Task | Script | Input → output | Documentation | Inputs released |
|---|---|---|---|---|
| Input windows only (CPU) | `generate.py --index … --model vace --inputs_dir … --prep_only` | index json → `<inputs_dir>/<clip>/{ctrl.mp4,ref.mp4,arrays.npz,item.json}` | `p2v/README.md` | samples |
| Generation (one GPU) | `generate.py --index … --model vace --ckpt … --cfg 3.0 --steps 40 --inputs_dir … --out …` | index + checkpoint + base model → `<out>/<clip>.mp4` (49 frames) | same | samples |
| Generation (sharded) | `scripts/generate.sh` (`INDEX CKPT INPUTS OUT GPUS [KEYS]`) | same | same | samples |
| Without proxy (ablation) | add `--ctl_mode blank` | same | same | samples |
| Train the driving baseline | `scripts/train_driving.sh` (`DRIVING_INDEX RUNS GPUS`) | training index → `<RUNS>/…/ckpt/step*.pt` | `p2v/README.md`, "Training" | no (8 × 80 GB) |
| Train the multi-domain baseline | `scripts/train_multidomain.sh` (`STAGE1_INDEX STAGE2_INDEX RUNS GPUS`) | same, two stages, 20,000 steps | same | no |

## 4. Proxy-to-video evaluation

Scripts in `p2v/eval/p2v/`; environments and third-party weights in `p2v/eval/README.md`.

| Task | Script | Input → output | Documentation | Inputs released |
|---|---|---|---|---|
| Attach scene cameras to driving input windows | `attach_cameras.py --inputs … --cameras … --out …` | input windows + camera table → windows with cameras | `p2v/eval/README.md` | camera table with the dataset |
| All per-clip metrics | `run_p2v_metrics.sh` (`METHOD GEN INPUTS KEYS OUT GPU OBJ …`; calls `precheck.py`, `video_metrics.py`, `lpips_metric.py`, `depth_edge.py`, `object_recall.py`, `fvd.py`) | generated videos + input windows + key list → `<runs>/<method>/*.json` | same | samples; GroundingDINO must be built |
| Outdoor keyframe camera metrics | `run_outdoor_keyframe_camera.sh` (calls `keyframe_camera.py`) | same → `metrics_kfC.json` | same | samples |
| Tables: driving, indoor | `summarize.py --index … --runs … --keys … --methods …` | per-clip results → table | same | – |
| Tables: outdoor | `summarize_outdoor.py` | same | same | – |

## 5. Tools

| Task | Script | Documentation |
|---|---|---|
| Restore training frames from mp4 / source clips | `tools/frames_mp4/unpack_mp4_to_frames.py`, `tools/frames_mp4/extract_outdoor_frames.py` | `tools/frames_mp4/README.md` |
| External driving data → v2p input | `tools/ext_drive_edit/prep.py` + `adapters/` | `tools/ext_drive_edit/README.md` |
| Whole chain: v2p → post-processing → edit → render → p2v → compose | `tools/ext_drive_edit/pipeline/chain.sh` (`run_v2p.sh`, `post.sh`, `edit_render.py`, `run_p2v.sh`), edits in `edits/`, composition in `compose/` | same (rendering needs an external renderer) |
