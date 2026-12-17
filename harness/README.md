# ProxyVerse data-generation harness

| Pipeline | Entry | Inputs |
|---|---|---|
| Driving | [Open-model workflow](ad/README.md) and [DeepSeek teacher](ad/open_model/teacher/README.md) | PhysicalAI-AV, nuScenes or Waymo. The two driving samples support starting at the packaged teacher stage. |
| Indoor | [Open-model workflow](indoor/README.md) | Nymeria recordings and prepared scene and home priors. These priors are external inputs. |
| Gold | [Driving](ad/gold/teacher/README.md), [indoor](indoor/gold/teacher/README.md), [outdoor](outdoor/gold/teacher/README.md) | Separate teacher workflows. The outdoor open-model pipeline is outside this release. |

## Start with a driving sample

Obtain the [sample archive](https://huggingface.co/datasets/kehong/ProxyVerse-15K-data/tree/main/harness/gold_samples) under the applicable dataset terms. Extract it first. Run these commands from the repository root on a Linux GPU machine with PyTorch, NumPy, SciPy, OpenCV, Pillow, Shapely and the renderer dependencies. Keep the extracted sequence name and use a new work directory.

~~~bash
export SAMPLE=/path/to/nuscenes_scene-0061
export ROOT="$PWD/harness" RUN="$HOME/proxyverse-driving"
python3 "$ROOT/setup_project.py" ad "$RUN" --sample "$SAMPLE"
export V2B_PROJ="$RUN/proj" PV_WORK="$RUN/work" PV_EXT="$RUN/ext"
export V2B_HV="$RUN/hv" PV_LOCAL_DIR="$RUN/local" V2B_RELEASE_LIB="$ROOT/shared"
export PV_PY_MAIN="$(command -v python3)"
KEY="$(basename "$SAMPLE")"
START="$V2B_PROJ/blockout/gold_seqrun_v20/v2far/$KEY/init_scene.json"
"$PV_PY_MAIN" "$ROOT/ad/open_model/teacher/teacher_run.py" --domain driving \
  --key "$KEY" --round 1 --start "$START" --work "$RUN/task" --out "$RUN/out" \
  --gpu 0 --teacher false --dry
~~~

This copies the package, reference and initial scene from step 08. It writes TASK.md and evaluates the initial geometry without contacting a model. Steps 01–07 are described in the sample README. For Gold, add --gold at setup and use ad/gold/teacher/teacher_run.py. For live inference follow the teacher README in a separate work directory. A completed run may still fail individual quality checks.

## Services and data

- Configure the [DeepSeek relay](dsfwd/dsfwd.py) on loopback. Use umask 077, create a random ticket outside the checkout and provide the API key on standard input. Both the ticket and URLs containing it are secrets. Keep jobs, logs and credentials outside the public tree.
- A [Qwen launch example](shared/serve_qwen_vllm.sh) is included. Check the served model names before running vision calls.
- Use isolated workspaces and network isolation for model-generated commands. Read the [teacher setup](ad/open_model/teacher/README.md) before running tools. API inference is billed by the provider. Obtain permission before sending images or other data to external services.
- [Reference maps](ad/delta/data_ref/city3d/DATA_LICENSE.md) have separate attribution and licensing terms. Original recordings, checkpoints and indoor priors must be supplied separately.

## Configuration

Machine-specific settings (work roots, interpreters, model endpoints, hosts) come from environment variables:

| Variable | Meaning |
|---|---|
| `V2B_PROJ` | project work root (code links, `blockout/`, `data/`, `labels/` and step outputs) |
| `V2B_HV` | indoor work root (stage inputs and outputs) |
| `PV_CKPT` | model checkpoint root |
| `PV_EXT` | root of external code checkouts and checkpoints used by some steps: `ext_rgbd/` (pseudo-depth code, Depth-Anything-3 / Pi3 checkouts, data), `ext_models/` (Qwen-VL checkpoints, `third_party/sam3`), `ext_depth/` and `ext_v2b/` (checkpoints); the two small code pieces shipped here are in `ad/delta/ext/pv_src/projects/` |
| `PV_WORK` | general work root (caches, the `ext/pv_src` code tree) |
| `PV_PY_<ENV>` | python interpreter of a conda environment: `PV_PY_MAIN`, `PV_PY_GEOMCHK`, `PV_PY_RGBD`, `PV_PY_AR_DATA`, `PV_PY_SAM3`, `PV_PY_V2B_PHMR`, `PV_PY_V2B_VLLM`, `PV_PY_V2B_GVHMR`, `PV_PY_V2B_HUMAN3R`, `PV_PY_WD3D` (unset = the current `python`) |
| `FFMPEG`, `FFPROBE` | ffmpeg / ffprobe binaries |
| `PV_BIN_V2B_VLLM`, `PV_CUDA_COMPAT`, `PV_BLENDER_ENV`, `PV_EXTRA_SITE` | optional tool paths (vLLM env bin dir, CUDA compat libs, Blender env, extra site-packages) |
| `V2B_QWEN_BASE` | base URL of the large Qwen vision-language server, served under the model name `qwen3.8` (questions marked q180 / 180B in the code). The outdoor pre-run and a7 launchers also send their small-model questions here (as in the release run), so this server must answer to `qwen3-vl-30b` as well |
| `V2B_QWEN_VL_BASE` | base URL of the Qwen3-VL-30B server (model name `qwen3-vl-30b`; small-model questions of the other steps). Pointing both variables at one 30B server runs, but gives different answers than the release run |
| `V2B_DS_BASE`, `V2B_DS_API` | base URL of the DeepSeek relay (`dsfwd`) |
| `V2B_DSFWD_TOKEN_FILE` (driving), `V2B_DS_TOKEN_FILE` (indoor) | file that holds the relay token |
| `PV_HOST_TAG`, `PV_GPUS` | name tag used in run markers, lock and log names (default `local`), GPU list for a launcher |
| `PV_PATH_ALIAS`, `PV_PATH_ALIAS_TO` | optional: a path prefix (for example a bind-mount alias of the work disk) that some driving steps rewrite to `PV_PATH_ALIAS_TO` in paths read from earlier outputs (unset = no rewrite) |
| `PV_CORES` | optional: number of cores the load-cap defaults are scaled to (default: the cgroup CPU quota from `/sys/fs/cgroup/cpu.max`, else `nproc`) |
| `PV_CPU_HOST`, `BLK_HOST` | host for the CPU tool server; default `selfloop` = the local machine (needs `ad/harness/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/ds_trial/ds/bin` on `PATH`, as the launchers set it) |
| `LC_SANDBOX`, `PV_CONDA_ROOT`, `PV_SANDBOX_HOME` | tool sandbox of the DeepSeek driver: `setpriv` (unprivileged uid in an empty network namespace via `unshare --net`; needs root, and the driver refuses to run if `unshare --net` fails; with `LC_SETPRIV_USERNS=1` the uid enters an unprivileged user + network namespace, `unshare -Urnp`, for containers where root cannot run `unshare --net`), `userns` (`unshare -Urnp` only: no network, own pid namespace, but the commands read every file the driver's account can read) or the default bubblewrap (`--unshare-net`); conda root put on the sandbox `PATH` (default `~/miniconda3`); home whose `miniconda3/` the bubblewrap sandbox binds (default `~`) |
| `PV_CAM_HEIGHT` | driving, PhysicalAI-AV: JSON file with the front-wide camera height per sequence, built from your copy of the dataset calibration (see `ad/README.md`) |
| `V2B_CODE_PP` | optional root of the PhysicalAI tool-server code (default `$V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/physai_pilot`) |
| `PV_LOCAL_DIR` | local (not shared) disk for lock, slot and marker files (driving scheduler markers, chain lock dir) the driving DeepSeek sandbox run dirs and the outdoor triangulation scratch `weak_colmap/` (default `/tmp`); also the RAM-disk scratch of the outdoor people fix, instance cache and r10 SAM frames and of the driving lidar pseudo-depth (default the system RAM disk; point `PV_LOCAL_DIR` at a folder on a RAM disk for speed) |
| `TMPDIR` | recommended: a folder inside your work root. Libraries used by the steps write scratch files to it (python `tempfile`, `mktemp`, the torch inductor cache, colmap / glog logs); unset = `/tmp` |
| `SB_ASK_EP` | driving: chat-completions URL used by the short Qwen question scripts (`*_ask*.py`, `bare_vote.py`, `wet_ask.py`); required, the driving launchers set it (`env_sb.sh`, `a6_seg2.sh`) |
| `D77_ASKPAR`, `D77_ASK_LOCKDIR`, `D77_ASK_SLOTS` | optional, driving question scripts: `D77_ASKPAR=1` caps the requests in flight across processes with lock files in `D77_ASK_LOCKDIR` (required then; a shared disk caps across machines), `D77_ASK_SLOTS` requests (default 8), and retries network errors twice |
| `PV_STAMP_OUTPUTS`, `PV_PROVENANCE_HOST` | optional, default off: `PV_STAMP_OUTPUTS=1` writes the wall-clock time into the time fields of output metadata (provenance `when`, `now_local`, `created`, ...); `PV_PROVENANCE_HOST=1` writes the host name, absolute code / input paths and model endpoint URLs into output metadata. Off = those fields are null or hold only a file name |
| `PV_OFFPEAK_WAIT`, `PV_PEAK_HOURS`, `PV_OFFPEAK_TZ` | optional: hold extra DeepSeek work during peak-price hours (default off). Needs PV_OFFPEAK_WAIT=1 and PV_PEAK_HOURS = comma-separated weekday hour ranges START-END (END exclusive) of your provider's peak window; unset = never peak. Time zone default = local. PV_PEAK_HOURS alone also sets the peak-price factor (x2) in the cost estimate of the DeepSeek driver `ds_agent_r12c.py` |
| `V2B_EXTRA_GT_ROOT` | optional extra ground-truth root for indoor rendering (default: none) |
| `V2B_GOLD_HELP_CELL` | optional, indoor checks `r1b37.py` / `wallocc_n.py`: exact key of the expert gold-help cell in `p27/row.json` (default: the only `gold help <name>` cell that is not a model cell such as `gold help DeepSeek`; several candidates stop the run) |

## Scene renderer

The driving gold folder also holds the scene renderer used for every proxy video: `gpu_render.py` rasterises the scene json
with PyTorch (GPU or CPU, no Blender), `people_patch.py` and `hd_patch.py` add posed people and building detail,
`render_gn.py` is the entry module, `tape_render.py` (with `pp_tape2.py`, `pp_tape.py`, `person_tape.py`) adds the facing tapes on
people and `vehicle_templates_v4.py` builds the vehicle templates. It needs only `torch`, `numpy`, `opencv-python` and
`ffmpeg`, not the base harness. `tools/ext_drive_edit/` uses it through:

```
G=<repo>/harness/ad/gold
export V2B_PROJ=$G/src V2B_HV=$G/hv
export PV_RENDER_GN_DIR=$G/src/code/blockout_gold/gold_seqrun_v20/gold_new
export PV_TAPE_DIR=$G/src/blockout/lowcost_v21/ds_loop_v22/g4/full/tape_v36
export PV_VT_DIR=$G/src/code/blockout_gold/gold_seqrun_v20/vehicle_tmpl
```

## Samples

One sample per line, in https://huggingface.co/datasets/kehong/ProxyVerse-15K-data under `harness/gold_samples/`: raw
input (or where to download it), every intermediate step and the gold scene, with the numbers of each stage in its README.
