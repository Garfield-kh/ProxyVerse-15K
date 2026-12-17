# Driving harness (`ad/`)

Builds the driving proxy scenes for PhysicalAI-AV, Waymo and nuScenes clips. See `../README.md` for the environment
variables, the DeepSeek relay and the Qwen server.

- `harness/` production pipeline: scene building with DeepSeek, fixed rule chains, repair rolls, rendering.
- `delta/` preprocessing and launch scripts that sit next to the pipeline in the work tree.
- `gold/` code that converts, checks and post-processes the gold scenes (the gold annotations themselves were produced
  separately and are released with the dataset).

## Build a work tree

From the repository root run `python3 harness/setup_project.py ad "$RUN"` with a new absolute path for RUN. It copies the production tree, then delta, then the shared archive, blockout and code directories in ad/gold. It places ext/pv_src under $RUN/work. Set V2B_PROJ to $RUN/proj, PV_WORK to $RUN/work and V2B_RELEASE_LIB to the absolute harness/shared directory. The original Gold sources in gold/src are an optional overlay selected with --gold. Keep the two workspaces separate.

Use [the sample test](../README.md) to check initial geometry. Follow [the open-model driver](open_model/teacher/README.md) for DeepSeek or [the Gold driver](gold/teacher/README.md) for the original teacher. The upstream shell scripts live in gold/up. Supply external checkouts, calibrations, weights and dataset-specific map files from the same sequence.

All paths below are relative to `ad/`. In the work tree they live under `$V2B_PROJ/` (the `harness/` and `delta/`
parts are merged there; `harness/ext/pv_src/` and `delta/ext/pv_src/` go under `$PV_WORK/`).

Preserve the `ext/pv_src/` prefix when merging those files: the shipped LiDAR wrapper is
`$PV_WORK/ext/pv_src/projects/ext_rgbd/workspace/pseudo/v2/lidar_pseudo.py`, with
`adapters.py` beside it and `run_models.py` one level above. PhysicalAI imports this shipped
wrapper; `$PV_EXT` still supplies the external model checkouts and weights. Do not replace
the shipped wrapper with an older copy from an external checkout.


Shorthands: `DL = blockout/lowcost_v21/ds_loop_v22`, `CA = $DL/physai_pilot/code/r_v37/add605_v41`.

## PhysicalAI-AV

1. Preprocessing (per segment: frames, depth, segmentation, vehicle tracks):
   - `delta/$DL/physai_pilot/bulk_prep3/pw.py`, `delta/$DL/physai_pilot/bulk_prep3/code/vt_cache_bp3.sh`
   - The worker's `a0` step calls `bulk_prep3/code/physai_a0_b3.py KEY CLIP_UUID` (CPU):
     calibrated fisheye-to-pinhole frames, camera poses, motion-compensated LiDAR and GT boxes.
     Its `rest` step calls `bulk_prep3/code/structure_physai_b3.py SEQ`; the shared geometry code
     is in `delta/code/labelpack/structure/{outdoor,common}.py`. Merge these delta files into the
     work tree together with the other preprocessing files.
     `V2B_PHYSAI_RAW` selects the original dataset root (default `$V2B_PROJ/data/physicalai_av`).
     Each clip is found under `bulk`, `bulk2`, `bulk3`, `bulk3b` or `b1000`, keyed by its UUID;
     keep its calibration, camera video/timestamps, ego poses, obstacle and LiDAR parquet files.
     The `--keys` file for `pw.py` starts each row with `KEY CLIP_UUID`; extra columns are ignored.
     Use the same row for every stage and finish `a0` before pseudo-depth or segmentation.
     The CPU preprocessing environment (`PV_PY_RGBD`) needs NumPy, pandas, PyArrow, OpenCV,
     SciPy, DracoPy, Open3D, Matplotlib and scikit-learn. Install DracoPy there, or set `PV_PHYSAI_PYLIB` to an existing
     directory containing that module. This optional import path does not install anything.
   - The instance and finalization steps share `delta/code/labelpack/tc_v17/tc_v17_cpu.py`,
     `audit_temporal/audit_temporal.py` and `full_v2/points.py`; these are included in the driving
     delta tree and must be merged into `$V2B_PROJ/code/labelpack/` before running those steps.
   - `delta/$DL/physai_pilot/code/physai_inputs.py` (per-key chain inputs), `delta/$DL/physai_pilot/code/add_shared.sh`
   - camera heights: set `PV_CAM_HEIGHT` to a JSON file `{sequence: front-wide camera height in m}`. The `cam_height`
     step of `pw.py` fills it from your copy of the dataset calibration (`sensor_extrinsics.offline.parquet`, z of
     `camera_front_wide_120fov`); the chain inputs and the road layer stop with a message when it is missing.
2. Scene building + fixed chain (scheduler and segment workers):
   - `harness/$CA/a6_sched6.sh` scheduler; reads its settings from `harness/$CA/conf/` (copy `conf.example/` and
     replace `@V2B_PROJ@`, see `../README.md`); `touch STOP_SCHED6.<tag>` in its run folder drains it.
   - `harness/$CA/seg8c/a6_segsw.sh` dispatches a segment to `seg8c/a6_seg2.sh` or `seg6e/a6_seg2.sh`.
   - `harness/$DL/g4/full/physai_fix555_v41/run_chain_v4.sh` fixed repair chain of one segment.
3. Post-processing rolls:
   - `harness/$DL/physai_pilot/r_v37/fix_day_v42/roll_loop3.sh`, `.../roll_r3c.sh`
   - `harness/$CA/p19_ask6/roll_fix6b.sh`
   - `harness/$CA/consfix_v43/roll_worker_final.py` + `consfix_final.py` (final consistency rules)
4. Rendering of the clean first-person videos: `harness/$CA/clean_fpv/render_clean_fpv.py`,
   `harness/$CA/clean_fpv_wn/run_wn.sh` + `clean_wn.py`.

## Waymo / nuScenes

1. Label packs: `delta/code/labelpack/lpad.py` is a shared library, not an executable producer.
   Run `adapter_waymo.py SEG` or `adapter_nuscenes.py SCENE` from that same directory for stage A;
   `inst_ad.py` supplies the GPU instance layer. The adapters preserve production calibration,
   depth merging and clip partitioning. They require the original raw data plus the upstream
   camera/semantic and pseudo-depth products; an empty `labels/` directory alone is insufficient.
   For nuScenes, put selected scene names in `$V2B_PROJ/labels/_shared/ad/list_nuscenes.txt`,
   then run `nus_index.py` to build `_nus_index/` from the trainval metadata tables. This index
   preserves original ego poses, without the scene converter's optional height correction.
   Stage A writes `STAGE_A_DONE` for each clip. Check all expected markers and the `_failed/`
   directory as well as the process status before starting the instance layer.
2. Scene building (DeepSeek sample), per key: `bash delta/$DL/g4/full/full_sample.sh KEY GPU` (start scene
   `gold_seqrun_v20/v2far/KEY/init_scene.json` from `v2far/prep_far.sh KEY`; output `$V2B_PROJ/$DL/FULL1/KEY`; relay and sandbox
   settings as for PhysicalAI below; the template tool reads `$V2B_PROJ/data_ref/city3d/`, shipped in
   `delta/data_ref/city3d/`, terms in its `DATA_LICENSE.md`). Add the key to `$V2B_PROJ/$DL/g4/full/order_FULL1.txt` and `cc_queue_full.txt`.
3. Readiness workers: `delta/$DL/g4/full/vt_worker_v3.sh G4 G30` (vehicle tracks; Qwen3-VL 4B / 30B-A3B under
   `$PV_EXT/ext_models/ckpt/`, `VT30_UTIL=0.88` on a whole GPU;
   `G4` = `G30` runs the 4B and the 30B steps one after the other), `delta/$DL/g4/full/cc_worker.sh sd|tree GPU TAG` (camera
   cache), `harness/$DL/g4/full/map_full.sh KEYFILE` (official map export, Waymo road polygons),
   `MV_ROOT=$V2B_PROJ/$DL/g4/full/mvcache bash harness/$DL/harness_gold_v3/ds/mv_ng/mv_cache_ng.sh KEYFILE LOGDIR 1`
   (360-degree GT objects, multiview cameras; nuScenes needs all six cameras of the raw scene), and the gold-free stub
   `$V2B_PROJ/$DL/g4/full/inputs/KEY/inputs.json` = `{"key": KEY, "bld_ver": "DS"}`.
4. Fixed 2g chain, per key: `bash delta/$DL/g4/full/k2g_one_v4.sh KEY GPULIST` (nuScenes first runs `post_full.sh` with
   the 30B VLM offline on a listed GPU with >= 50 GB free; exit 5 = wait) -> row in `$V2B_PROJ/$DL/g4/full/final_map_full.txt`;
   then `delta/$DL/g4/full/preflight_2h.sh KEY` before the lane assembly.
5. Lane assembly: `delta/$DL/g4/g24/asm2h_v15.sh` with the launch settings `delta/$DL/g4/g24/launchFREEZE7_gveh_d.env`
   (its `MV_ROOTS` adds multiview roots for non-gold keys; `sv_v25` then loads `delta/$DL/g4/svng2/mv_roots.py`);
   final vehicle windows: `delta/$DL/g4/full/v6_v36/v6w.sh`.
6. Repair chain and rendering: `harness/$DL/g4/full/chain_v40/run_chain.sh LIST` (13-class repair chain),
   `launch_full.sh [prep|go|render]`, `render_loop.sh LIST GPUS GPU_JOBS NPAR`.

## Running one segment

```
. ./env.sh                                   # your exported variables (see ../README.md)
DL=blockout/lowcost_v21/ds_loop_v22; CA=$DL/physai_pilot/code/r_v37/add605_v41
export PATH=$V2B_PROJ/$DL/physai_pilot/code/r_v34/ds_trial/ds/bin:$PATH   # local tool-server shim (BLK_HOST=selfloop)
touch $V2B_PROJ/$CA/GO                       # the scheduler starts no segment without it
(while sleep 300; do touch $V2B_PROJ/$CA/patrol_heartbeat; done) &   # liveness file, see below
cd $V2B_PROJ/$CA && bash a6_sched6.sh        # one key without the scheduler: see the next section
```

The scheduler writes `STOP` when `patrol_heartbeat` is older than 25 minutes or when free disk falls below the
`mindisk_shared_gb` / `mindisk_tmp_gb` settings (defaults 500 / 100 GB). The other switch files (`STOP_DS`,
`STOP_SAMPLE`, `release/Bn`, `SAMPLE_AHEAD`, `EXTRA_OK`) are listed at the top of `a6_sched6.sh`.

Every step writes per-segment markers under its run folder and skips finished segments on restart.

## PhysicalAI: one segment from raw data to the final scene

Shorthands as above, plus `A = $V2B_PROJ/$DL/physai_pilot/r_v37/add605_v41` (run folder) and
`OA = $V2B_PROJ/$DL/g4/full/physai_add605_v41/out` (final chain output).

Variables in addition to `../README.md`:
- `V2B_PHYSAI_RAW` (dataset root), `PV_CAM_HEIGHT` (camera-height JSON, written by the `cam_height` step).
- `PV_BIN_V2B_VLLM`: required for the `vt` stage (the vLLM environment's `bin/` must be on `PATH`, its JIT build calls `ninja`).
- `LC_NO_KEY=1` when DeepSeek goes through the relay (the relay adds the upstream key).
- The scene-building template tool (`tmpl`) runs `PV_PY_MAIN` and `PV_PY_GEOMCHK` with `HOME` set to the scene work dir:
  both environments need NumPy, SciPy, OpenCV and Shapely installed in the environment itself (packages installed with
  `pip --user` under `~/.local` are not seen there).
- Scene building and the scene-refine step run model-written code in a sandbox: `LC_SANDBOX=setpriv` (root driver),
  `PV_CONDA_ROOT` (Python with NumPy, SciPy, OpenCV, Shapely for the sandbox), optionally `LC_SETPRIV_USERNS=1`
  (user + network + pid namespace) and `LC_ISOLATE=1` (per-run uid). `PV_LOCAL_DIR` holds the sandbox work folders and
  must be traversable by the sandbox uid (e.g. mode 711).
- `PV_PAI_LABELS` (optional): per-clip attribute table, CSV with a header row and one row per clip, first column the clip
  UUID; column 6 `lighting` (`day` / `night` / `dark` ...), columns 2 / 3 `weather` / `road_surface` and column 13
  `snow_falling` (`True` / `False`) are read. Build it from your copy of the dataset metadata. Without it every clip is
  treated as daytime and snow on the road is decided from the images only.
- Models: Mask2Former Mapillary weights (`facebook/mask2former-swin-large-mapillary-vistas-semantic`) at
  `$PV_CKPT/m2f_mapillary` or `$V2B_PROJ/ckpt/m2f_mapillary` (camera cache `cc`); Qwen3-VL 4B and 30B-A3B instruct under
  `$PV_EXT/ext_models/ckpt/` (`vt`); the Qwen server must answer the model name `qwen3.8` (the vLLM example does).

1. Preprocessing: write `KEY CLIP_UUID` to `$V2B_PROJ/$DL/physai_pilot/bulk_prep3/keys_all.txt` and run `pw.py` from that
   folder stage by stage in this order: `a0`, `pseudo`, `seg2`, `adapter`, `inst`, `rest` (also runs `cam_height`),
   `cc` (camera cache), `fin` (chain inputs from `physai_inputs.py`, linked into the shared input folders by
   `add_shared.sh`; the check covers the links), `vt` (vehicle-track VLM cache). GPU stages take `--gpu G`; `vt` takes
   `--gpu G --gpu2 G2` and needs one whole free GPU (about 73 GB) for the 30B model plus about 16 GB on a second GPU.
   A stage starts only when the previous one has its `st/<stage>/ok/KEY` marker. `vt` appends `KEY ok` to
   `$V2B_PROJ/$DL/physai_pilot/logs/vt/done.txt`, which the fixed chain waits for.
2. Settings: append `KEY` to `$A/list_all.txt` (`a6_seg2.sh` refuses keys that are not listed); copy
   `harness/$CA/conf.example/` to `$A/conf/` (replace `@V2B_PROJ@`) and write the GPU list to `$A/conf/gpus`; write the
   Qwen chat endpoint (`$V2B_QWEN_BASE/v1/chat/completions`) to `$OA/VLM_EP`.
3. Image questions: the segment scripts send their Qwen questions to `$S13_GW/<segment>/<category>/v1/...`. A plain vLLM
   server answers these paths with 404; start the shipped gateway
   `python3 $V2B_PROJ/$CA/s13_gw.py PORT $V2B_QWEN_BASE` and write `http://127.0.0.1:PORT` to `$A/conf/s13_gw`.
   The gateway sets the model name to `qwen3.8` (`S13_GW_MODEL`) and `enable_thinking: false` in every request (the
   segment asks send short answers and a placeholder model name); the post steps (`$OA/VLM_EP`) and `vlm_tree.py` set
   `enable_thinking: false` themselves. So the Qwen server only has to answer `qwen3.8`; thinking may stay on by default.
4. Run `cd $PV_RUN_CWD && bash $V2B_PROJ/$CA/seg8c/a6_segsw.sh KEY`: pack -> sample (DeepSeek scene building) ->
   fixed-chain gate -> fixed chain (`chain77_p13.sh`: harness lanes from `harness_gold_v3/ds/lanes_ng` and
   `g4/full/lanes_ng_full`, A3..A9 layers) -> cams169 -> tail -> fix1 -> newgate -> prep13 -> detfix (when
   `$V2B_PROJ/$DL/physai_pilot/r_v37/b4/USE_DETFIX` exists, as shipped) -> dd (DeepSeek scene refine, `seg13_cg.sh` ->
   `v13/dd82/dd_agent.py`) -> final chain (`g4/full/physai_fix555_v41/run_chain_v4.sh`). Progress: `$A/seg/KEY/status`.
   Without the scheduler nobody opens the fixed-chain gate: when `$A/state/gate/<tag>/want/KEY` appears
   (`<tag>` = `PV_HOST_TAG`, default `local`), create `$A/state/gate/<tag>/go/KEY` (`mkdir -p`).
   The result: `$OA/final/KEY` holds the path of the final `scene.json` (`$OA/state/KEY` = `chain_done`).
   `a6_retry.sh` needs the scheduler's state (`$A/state/end/KEY`); for a single segment move the outputs of the failed
   step aside and remove its `done_<step>` marker in `$A/seg/KEY/` before running the segment again.

## Tests

`a6_sched6.sh` was checked with a stub segment worker (claims, stop / drain, failure handling, two concurrent
schedulers). The DeepSeek driver prompt build and one request through `dsfwd` were checked against a mock upstream.

PhysicalAI full-sequence packaging (`code/pk/seqpack3.py`), reference preparation
(`adref3_physai.py`) and CPU far-building initialization (`init3_physai.py --install`)
are included under `delta/`; merge that tree into the configured work root before running them.
Run with `PV_PY_MAIN` set to the Python interpreter containing NumPy, SciPy and OpenCV.
