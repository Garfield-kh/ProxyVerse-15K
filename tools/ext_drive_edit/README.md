# tools/ext_drive_edit: external driving video → proxy → edit people / vehicles → regenerate

Takes the front-camera video of an external driving dataset (PandaSet and Argoverse 2, not used in the paper), infers a proxy scene
with the v2p baseline, edits the trajectories of pedestrians or vehicles in the proxy, renders the proxy video and generates the
edited photo-realistic video with the p2v baseline. The chain uses the two released baselines and a scene renderer; nothing is
retrained. The scene renderer is not included: the rendering steps need an external renderer, specified through
`PV_RENDER_GN_DIR`, `PV_TAPE_DIR`, `PV_RENDER_PATH` and `PV_VT_DIR` (see **Renderer** below); the v2p, edit and p2v steps are not affected.

Examples: 14 clips with 52 edits (videos, scenes, edit plans) are hosted with the dataset (`examples/ext_drive_edit/` of the
Hugging Face data repository). Two of them (`pandaset_030` person edits, `pandaset_106` vehicle edits; scenes, edited scenes, plans
and thumbnails, no videos) are kept in `examples/` here. See `examples/ATTRIBUTION.md` for the data licenses.

## Pipeline

```
raw files of the external dataset (PandaSet / AV2)
   │  select_segments.py   scores candidate clips (brightness, number of pedestrians / ego speed); clips are picked by hand
   │  prep.py + adapters/  frames, poses, intrinsics → undistort, crop to 16:9, resize to 1024x576, 10 Hz;
   │                       world frame shifted to the first camera; writes the v2p inputs (cams / labels / bevlab / items.tsv / times.npz)
   ▼
<W>/data/<clip>/frames/*.jpg  +  <W>/v2p_in/
   │  pipeline/run_v2p.sh  v2p mixed model (jmix27_r65f step012000): dense head A, trajectories B, ground C, BEV D     [GPU]
   │  pipeline/post.sh     stitch → ground bev → export_ad → fixrules → persist → fixground
   │                       → pipeline/to_ctl_scene.py converts to the renderer scene scene_cam.json                  [CPU]
   ▼
<W>/scene/<clip>/ctl/<clip>/scene_cam.json     (proxy scene inferred by v2p)
   │  pipeline/render.sh   renders the original proxy video → check/projcheck.py projection check (dataset boxes vs proxy boxes) [GPU/CPU]
   │  edits/person.py      delete / re-route across the road / add a crossing pedestrian  ┐
   │  edits/vehicle.py     cut-in / turn / lead-car brake / aggressive cut-in              ┘→ <W>/edit/<clip>/{orig,<edit>}.json + plan.json [CPU]
   │  pipeline/render.sh   renders every edited scene                                                      [GPU]
   │  pipeline/p2v_index.py + run_p2v.sh   p2v (multi-domain m4 step020000), first frame = real frame 0 of the window [GPU]
   │  compose/compose.py   four panels: real | original proxy | edited proxy | generated from the edited proxy [CPU]
   ▼
<W>/page/<clip>__<edit>.mp4
```

`pipeline/chain.sh` runs everything after v2p as one chain (one clip per GPU).

## Files

| Path | Purpose |
|---|---|
| `env.sh` | settings shared by all scripts: `PROXYVERSE_ROOT` (this repository), python interpreters, ffmpeg, weights. Set the environment variables (or edit the defaults here) first |
| `adapters/` | dataset adapters: `pandaset.py`, `av2.py`, shared helpers in `common.py`, registered by clip-name prefix in `__init__.py` |
| `select_segments.py` | candidate scoring (`--mode person` / `--mode vehicle`) |
| `prep.py` | runs the adapter, writes the v2p inputs |
| `edits/` | `person.py` (pedestrian edits), `vehicle.py` (vehicle edits), `lead_probe.py` (lists lead cars in the ego lane, i.e. whether a lead-car brake is possible) |
| `pipeline/` | `run_v2p.sh`, `post.sh`, `to_ctl_scene.py`, `render.sh` + `edit_render.py`, `p2v_index.py`, `run_p2v.sh`, `chain.sh` |
| `check/` | `projcheck.py` (projection check image), `sheet.py` (thumbnail sheets of candidates / results) |
| `compose/compose.py` | four-panel comparison videos (labels are added only here; renderings and generated videos have none) |
| `examples/` | two example clips (see above) |

`select_segments.py` is not called `select.py`: a `select.py` next to the scripts shadows the standard library module `select` and
breaks `multiprocessing` / `subprocess`.

## Environment and weights

Unpack the weights first (`../../docs/WEIGHTS.md`), then set:

```bash
export PROXYVERSE_ROOT=$PV_CODE            # this repository (default: two levels above this tool)
export PY_V2P=<python of the v2p env>      # v2p/requirements.txt; also runs prep, edits, checks, compose (numpy, scipy, pandas, opencv, pyarrow)
export PY_RENDER=<python with torch+CUDA>  # scene renderer
export PY_P2V=<python of the p2v env>      # p2v/requirements.txt; defaults to PY_RENDER
export FFMPEG=<ffmpeg with libx264>        # ffprobe defaults to the same directory
export V2P_CKPT_DIR=~/proxyverse_weights/v2p_mixed_jmix27_r65f_step012000
export PI3_ROOT=~/proxyverse_weights/Pi3_code PI3X_CKPT=~/proxyverse_weights/Pi3X/model.safetensors
export P2V_CKPT=~/proxyverse_weights/p2v_multidomain_m4_step020000/step020000.pt
export P2V_BASE=~/proxyverse_weights/Wan2.2-TI2V-5B-Diffusers
export PANDASET_ROOT=<dir with the 001 002 ... sequences>  AV2_ROOT=<dir with val/ train/>
```

GPU ids are always passed as arguments (the scripts set `CUDA_VISIBLE_DEVICES`); the optional `cores` argument pins with
`taskset -c`, and every process runs under `nice -n 10`.

**Renderer.** The scene renderer (`render_gn.py`, `tape_render.py`, `vehicle_templates_v4.py` and their helper modules) is not part
of this repository. The rendering steps (`pipeline/render.sh`, `pipeline/edit_render.py`) and the scene conversion
(`pipeline/to_ctl_scene.py`) need `PV_RENDER_GN_DIR`, `PV_TAPE_DIR`, `PV_RENDER_PATH` (further module directories, separated by
`:`) and `PV_VT_DIR` pointing to a renderer installation; without them they stop with a message. The v2p, edit and p2v steps do not
need the renderer.

## Commands

```bash
T=$PROXYVERSE_ROOT/tools/ext_drive_edit
W=/path/to/work            # work directory; all outputs go here (not inside this repository)

# 1. candidate selection (CPU, optional; known clip names can be used directly)
$PY_V2P $T/select_segments.py --mode vehicle --out $W/select.json --workers 24
$PY_V2P $T/check/sheet.py cands 106,117 c865c156-0f26-411c-a16c-be985333f675 $W/cand_sheet.jpg

# 2. v2p inputs (CPU)
$PY_V2P $T/prep.py $W pandaset_106,av2_c865c156-0f26-411c-a16c-be985333f675

# 3. whole chain, one clip per GPU (GPU 0, cores 0-7)
bash $T/pipeline/chain.sh $W pandaset_106 vehicle 0 0-7
bash $T/pipeline/chain.sh $W pandaset_008 person  1 8-15

# in two stages: v2p and the original rendering first, look at <W>/check/<clip>.jpg, then edit
STAGE=a bash $T/pipeline/chain.sh $W pandaset_106 vehicle 0
EDIT_START=0 STAGE=b bash $T/pipeline/chain.sh $W pandaset_106 vehicle 0
# after tuning an edit by hand (e.g. BRAKE_G0=13 and re-running edits/vehicle.py), only render + generate:
SKIP_EDIT=1 STAGE=b P2V_EDITS=brake bash $T/pipeline/chain.sh $W pandaset_106 vehicle 0
```

Progress is written to `<W>/logs/chain_<clip>.status`; step logs are in `<W>/logs/`, `<W>/v2p_out/<clip>/`, `<W>/scene/<clip>/`.

Single steps (arguments are documented at the top of each file):

```bash
bash $T/pipeline/run_v2p.sh <W>/v2p_in/items_<clip>.tsv <W>/v2p_out/<clip> <gpu> [cores]
bash $T/pipeline/post.sh <W> <clip> <W>/v2p_out/<clip> [cores]
bash $T/pipeline/render.sh <W> <clip> <scene.json> <out.mp4> <gpu|cpu> [cores]
$PY_V2P $T/edits/vehicle.py <W> <clip> [window start]        $PY_V2P $T/edits/person.py <W> <clip>
$PY_V2P $T/pipeline/p2v_index.py <W> <clip> [index.json] [--edits orig,cutin,...]
bash $T/pipeline/run_p2v.sh <W> <index.json> <clip>__orig,<clip>__cutin <gpu> [cores] [tag]
$PY_V2P $T/compose/compose.py <W> <clip>
```

## Supported datasets

| Prefix | Dataset | Camera | Frames | Processing |
|---|---|---|---|---|
| `pandaset_<seq>` | PandaSet | front_camera, 1920x1080, no distortion | 80 frames, 10 Hz | resized to 1024x576; K scaled by 1024/1920 |
| `av2_<log uuid>` | Argoverse 2 sensor (val / train / test found automatically) | ring_front_center, 1550 wide x 2048 high, radial distortion k1 k2 k3 | 20 Hz, every 2nd frame → 10 Hz, 160 frames in the examples | undistorted with the original K; 16:9 band of height round(W·9/16) centred at cy; resized to 1024x576; cy of K shifted by the crop and scaled; pose = city_SE3_egovehicle interpolated at the image timestamp × egovehicle_SE3_sensor |

### Adding a dataset

Add a module to `adapters/` (e.g. `waymo_ext.py`) and register its prefix in `ADAPTERS` of `adapters/__init__.py` (no underscore in
the prefix; clip names are `<prefix>_<id>`). The module provides:

```python
def prepare(seg_id, frames_dir, r=None) -> dict:
    # write the frames as <frames_dir>/00000.jpg, 00001.jpg, ... (1024x576, 16:9, JPEG); existing frames are not rewritten
    return dict(
        n=...,          # number of frames
        c2w=...,        # [n,4,4] camera to world; OpenCV camera axes (x right, y down, z forward); world z up (against gravity), metres; any origin
        K=...,          # [3,3] for the 1024x576 frames (after undistortion, crop, resize)
        t=...,          # [n] seconds, 0 at the first frame
        src_size=(W, H), scale=...,   # source image size and scale (stored in the cams json for reference)
        gt=[...],       # dataset 3D boxes (may be empty): dict(frame, label, id, center[3], size[l,w,h], yaw), same world as c2w
    )
```

Conventions:
- `prep.py` moves the world origin to the first camera centre (translation only, no rotation, so the source world must already be z
  up). The "mean camera-down" printed by `prep.py` should be close to (0, 0, -1); otherwise poses or axes are wrong.
- The frame rate should be about 10 Hz: the p2v window is 49 frames, and pedestrian speeds are converted with 10 fps.
- Pedestrian edits use `gt` to decide that the deleted person is not visible in the first frame; without boxes they fall back to a
  person that is visible in the first frame. Vehicle edits and v2p do not use `gt`. `check/projcheck.py` draws `gt` boxes (green /
  yellow) together with the v2p boxes (red / blue) over the rendering; a wrong K, c2w, axis or origin shows up immediately, so look at
  this image first when adding a dataset.
- Only a single front camera is supported.

## Edits and physical constraints

All edits are designed inside the p2v input window: 49 frames from `start` (10 Hz, 4.8 s). The motion of the real ego vehicle is
unchanged; it does not brake or yield because of an edit.

### Pedestrians (`edits/person.py`)

| Edit | Procedure and constraints |
|---|---|
| window start | over all starts, find a person who is in the image and closer than 30 m on at least 12 of window frames 4–48, while neither the dataset box (< 60 m) nor the v2p box is in the image at the start frame and the next one. Score = visible frames / (1 + (median distance / 8)²), highest wins. If none is found, start 0 and delete the most prominent person of the first frame (`plan.delete.in_first_frame = true`); the generated video then shows a ghost at the beginning |
| `del` | delete the whole track of the selected person |
| `move` | at window frame 6, find a person in the image within 14 m along the road from the crossing point and 2.5–12 m to the side. The crossing point is Dc = clip(1.6 × ego speed, 9, 16) m ahead of the ego vehicle, reached at frame start+30. From frame start+7 the person leaves the original track, waits until departure, walks straight across the crossing point and stops 5.5 m beyond it; speed = distance / time, limited to 1.4–3.5 m/s; heading along the walking direction |
| `add` | a new person (0.6 × 0.45 × median pedestrian height of the scene) stands at the roadside from the window start, 6.5 m to the side opposite the `move` person (left without `move`), departs in time to reach the point Dc ahead of the ego vehicle at frame start+40, and stops 5.5 m beyond; speed 1.4–2.6 m/s |

### Vehicles (`edits/vehicle.py`)

Trajectories are designed in path coordinates of the real ego path (arc length s, lateral offset d, left positive; the smoothed path
is extended 80 m forward and backward) and timed by the arc length of the real ego vehicle, so they follow its speed. A new vehicle
copies the part model of a sedan of the scene (length closest to 4.6 m) with a red body; heading along the motion; height = smoothed
median height of the nearby v2p road cells.

Each edit searches a set of candidate parameters (side, timing, gap, turn radius, ...) and takes the first one that satisfies:
- no overlap with any vehicle, person or static object of the scene in any frame (oriented top-view boxes, 0.3 m margin);
- no overlap with the ego vehicle (4.7 × 2.0 m, front 1.5 m ahead of the camera, 0.5 m margin);
- at least 85% of the positions more than 4 m ahead of the ego vehicle lie on v2p road cells (a cell within 1.2 m; 70% for turns);
- at least 15 frames with the centre projected into the image at 2–70 m.

If none qualifies, the candidate with the fewest collisions is used and `plan.<edit>.ok = false`.

| Edit | Procedure and constraints |
|---|---|
| adjacent lane | ±3.5 m beside the ego vehicle: road-cell coverage of that lane > 50% and no oncoming vehicle in the window; lanes with same-direction traffic first, then the right side |
| `cutin` | the new vehicle starts in the adjacent lane next to or 2 m behind the ego vehicle (not in the first frame), relative speed rises and falls along a quintic profile, reaching 14–16 m ahead at ego speed within 4.5 s; it merges into the ego lane within at most 3 s, starting at 1.0–2.6 s and at least 3 m ahead. Fallback: starts 17–26 m ahead in the adjacent lane at ego speed and merges in 3.5 s with a 2 m smaller gap |
| `turn` | intersections ahead are found from the v2p road cells (road coverage ≥ 40% on one side at 9–16 m lateral offset, at most 5, ≥ 6 m apart). Four kinds: oncoming vehicle turning left into a right-side road (crossing the ego lane), vehicle from a right-side road crossing and turning left into the oncoming lane, vehicle from a left-side road turning left into the ego lane, lead vehicle slowing down and turning right. Radius 10 or 7 m; 8 m/s straight, 5.5 / 4.5 m/s in the turn, 2.5 m/s² braking before and 2 m/s² acceleration after; when crossing the ego lane the ego vehicle is at least 15 m away and the crossing happens between window frame 12 and the 8th-last frame; right-turning vehicles start 10–58 m ahead and keep ≥ 6 m gap. Also: median vehicle height in the image ≥ `TURN_MIN_PX` (55 px), and the arc starts between window frames 3 and 37 (`TURN_IN_WINDOW=0` disables this) |
| `brake` | with a lead vehicle: use the existing one if it is present in the first frame, in at least 80% of the window frames and at the end, with median lateral offset < 1.4 m, maximum < 2.5 m, gap always > 10 m and first-frame gap < `LEAD_MAX_M` (55 m). Its smoothed trajectory brakes to a stop at 7 m/s² from some time after 1.0 s, gap ≥ 8 m throughout. Without a lead vehicle a new one drives at ego speed `BRAKE_G0` ahead (20, 23, 26, 30, 35 m are tried) and brakes at 7 m/s², at the latest `BRAKE_TAIL_S` (1.5 s) before the window ends, gap ≥ 8 m throughout |
| `aggr` | the new vehicle starts 7 m behind in the adjacent lane (not in the first frame), 5 / 6 / 4 m/s faster than the ego vehicle, cuts into the ego lane right ahead within 2.0 s with a 6–10.5 m gap at the end of the cut, minimum gap ≥ 5 m afterwards; 1 s after the cut starts it brakes at 4 m/s² down to ego speed − 2.5 m/s |

`edits/lead_probe.py <W> <clip>` lists the lead vehicles in the ego lane of the window; no output means the clip is not suitable for
a lead-car brake (see Known limitations).

Fixed markers written into the scenes (kept for byte-identical output with the examples): the added pedestrian id `added_ped_1119`,
added vehicle ids `veh_<edit>_1119`, and the scene keys `_edit_ext_1119` / `_edit_veh_1119` = edit name. `orig.json` is the v2p scene
plus this marker.

## Examples

```
examples/person/<clip>/                     pedestrian edits (here: pandaset_030; all 6 clips with the dataset)
examples/vehicle/<clip>/                    vehicle edits (here: pandaset_106; all 8 clips with the dataset)
    v2p_scene.json.gz                       proxy scene inferred by v2p (scene_cam.json)
    edits/<edit>.json.gz                    edited scenes (del move add / cutin turn brake aggr)
    plan.json                               edit plan: window start, selected person / vehicle, speeds, gaps, results of every check
    thumbs/frameNNNNN.jpg                   real input thumbnails of window frames 0, 24, 48 (384x216)
    videos/<clip>__orig.mp4                 (dataset only) three panels: real | original proxy | generated from the original proxy
    videos/<clip>__<edit>.mp4               (dataset only) four panels: real | original proxy | edited proxy | generated from the edited proxy
```

Scene json files are compressed with `gzip -n`; read them with `zcat` or `gzip.open`.

Known issues of the examples (from frame-by-frame inspection):
- Lead-car brake: only the 3 clips with an existing lead vehicle (PandaSet 106, 117, 098) work; in the other 5 the added lead vehicle
  is not generated by p2v (see below).
- Turn: in PandaSet 098 the turning vehicle is too far and small to be visible in the generation; in PandaSet 055 and AV2 cae56e40
  it is small and far.
- Aggressive cut-in: in AV2 cae56e40 and 6803104a the generated vehicle has black artefacts on the roof or looks like a convertible.
- Delete: distant people are hard to notice when deleted; PandaSet 030 deletes a person who is visible in the first frame, leaving a
  ghost at the beginning.
- The `turn.json` of AV2 c865c156 was generated before the "arc inside the window" check (its arc is at frames 0–3); with the current
  defaults it is not selected, use `TURN_IN_WINDOW=0` to reproduce it. Its `plan.json` also has an entry
  `brake_v3_13m_not_generated` for a tried but unused 13 m start gap.

## Known limitations

- p2v starts from the real frame 0 of the window: new objects that do not exist in the real first frame (e.g. a new lead vehicle that
  must be visible in frame 0) are not generated, or only as a blur. Added people and vehicles are therefore designed to be outside
  the first frame and enter later; the lead-car brake only works with an existing lead vehicle.
- Distant edits are hard to see: a person 20–30 m away or a vehicle turning 70–80 m away covers very few pixels at 1024x576 and is
  often not visible in the generation.
- The real ego vehicle does not react to the edits (no braking or yielding); in brake and aggressive cut-in scenes the gap keeps
  shrinking.
- Defects of the v2p proxy carry over: buildings often appear only as a few grey faces, tree crowns are too large, occasionally
  spurious or missing boxes; edits change only the selected person / vehicle.
- Vehicle edits need at least one sedan recognised by v2p as a template, otherwise they exit.
- Only a single front camera; a new dataset needs a front view of about 10 Hz that can be cropped to 16:9.

## Memory and run time

Measured on an 80 GB GPU (8 s per clip: PandaSet 80 frames, AV2 160 frames):

| Step | Device | Time / clip | Memory |
|---|---|---|---|
| `prep.py` | CPU | about 7 s | – |
| `run_v2p.sh` | GPU | about 2.2 min (A 50 s, B 30 s, C 26 s, D 25 s) | about 18 GB per process, D about 23 GB (see `../../v2p/README.md`) |
| `post.sh` | CPU | about 25 s | – |
| `render.sh` | GPU | 4–13 s per scene | peak 9.4–14.7 GB |
| `edits/vehicle.py` / `person.py` | CPU | about 40 s / about 4 s | – |
| `run_p2v.sh` | GPU | about 2 min for one 49-frame clip (including about 1 min model loading), about +1 min per further clip in the same process | two p2v processes on one 80 GB GPU worked |
| `compose.py` | CPU | about 3 s for 5 videos | – |

One vehicle clip (original + 4 edits through p2v) takes about 10 minutes on one GPU from start to end.
