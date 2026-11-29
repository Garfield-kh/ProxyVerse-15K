# ProxyVerse evaluation

Scoring scripts for the two directions of the benchmark.

- **Video-to-proxy**: the evaluation scripts live with the video-to-proxy baseline, see `../../v2p/README.md` (`scripts/eval_*.py`).
- **Proxy-to-video**: this directory, `p2v/`.

## Proxy-to-video

### Protocol

All methods are run on the test clips with the gold proxies. The methods on the Wan2.2 backbone receive the same first frame and
prompt and generate one sample per clip (40 sampling steps, guidance 3.0, seed 0, 49 frames at 480p). Frame 0 is the given real frame,
so all per-frame metrics start at frame 1.

| column | script | definition |
|---|---|---|
| PSNR, SSIM | `video_metrics.py` | against the real frames; mean over frames 1..48 (SSIM on frames 4, 8, ..., 48), then over clips |
| LPIPS | `lpips_metric.py` | AlexNet LPIPS, frames 1..48, mean over clips |
| Rot. | `video_metrics.py` | Pi3X camera of the generated video on frames 4, 8, ..., 48, relative rotation to frame 4 compared with the reference camera, mean per clip; **median** over clips (degrees) |
| ATE | `video_metrics.py` | Pi3X camera positions Sim(3)-aligned to the reference camera, RMSE divided by the reference trajectory length; mean over clips (driving clips whose reference moves less than 0.5 m are excluded) |
| Obj. | `object_recall.py` | recall of the proxy's visible movable objects by GroundingDINO on the generated frames (IoU >= 0.5), frames 1..48, mean over clips (driving only) |
| FVD | `fvd.py` | I3D (StyleGAN-V TorchScript), one 16-frame window per clip starting at frame 1, all clips of a set pooled |
| depth AbsRel (supplementary) | `depth_edge.py` | Pi3X depth of generated vs real video, median-scaled AbsRel |

Reference camera: for driving clips the scene camera used to render the proxy (`cam_json`, added by `attach_cameras.py`); for other
clips the camera stored in the proxy scene (`scene_json`) if it has per-frame poses, otherwise Pi3X run on the proxy video.
Each table also reports `_real` (the real video) and `_blockout` (the proxy video) as estimator reference rows.

### Environments

Three Python environments are used because the third-party models pin different versions:

| environment | requirements | used by |
|---|---|---|
| A, Python 3.11 | `requirements_metrics.txt` + Pi3 repository and Pi3X checkpoint | `video_metrics.py`, `depth_edge.py`, `fvd.py`, `precheck.py`, `summarize.py`, `attach_cameras.py` |
| B, Python 3.10 | `requirements_lpips.txt` | `lpips_metric.py` |
| C, Python 3.8, CUDA 11.7 | `requirements_objdet.txt` + GroundingDINO repository (built with its CUDA ops) | `object_recall.py` |

External models (download from their official releases; paths are passed by environment variables):

| variable | content |
|---|---|
| `PI3_REPO`, `PI3_CKPT` | Pi3 repository checkout and Pi3X checkpoint directory |
| `GDINO_REPO`, `GDINO_CKPT`, `GDINO_BERT` | GroundingDINO checkout, `groundingdino_swint_ogc.pth`, local `bert-base-uncased` directory |
| `I3D` | `i3d_torchscript.pt` (StyleGAN-V FVD detector, sha256 `bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2`) |
| `TORCH_HOME` | torch hub cache holding the LPIPS AlexNet weights when running offline |

Pi3 code, Pi3X, I3D, the GroundingDINO checkpoint and `bert-base-uncased` are in the weights repository (`Pi3_code.tar`, `Pi3X.tar`, `eval_weights.tar`; see `../../docs/WEIGHTS.md`): after unpacking, `PI3_REPO=<dir>/Pi3_code`, `PI3_CKPT=<dir>/Pi3X`, `I3D=<dir>/eval_weights/i3d_torchscript.pt`, `GDINO_CKPT=<dir>/eval_weights/groundingdino_swint_ogc.pth`, `GDINO_BERT=<dir>/eval_weights/bert-base-uncased`. The GroundingDINO code (CUDA ops must be built) and the LPIPS torch hub cache are not packed.

If the GroundingDINO CUDA extension was built against a separate CUDA 11.7 runtime, put its libraries on `LD_LIBRARY_PATH`.

### Steps

1. Generate the test videos and store the evaluation windows (see `../README.md`):
   `python ../generate.py --index test_index.json --model vace --ckpt <baseline>.pt --cfg 3.0 --inputs_dir inputs/ --out videos/<method>/`.
   Other methods must write `videos/<method>/<key>.mp4` with the size of the stored window (49 frames).
2. Driving clips: attach the scene cameras: `python p2v/attach_cameras.py --inputs inputs/ --cameras cameras.tsv --out inputs_cam/`.
3. Per method, all per-clip metrics (resumable):
   ```bash
   METHOD=multidomain GEN=videos/multidomain INPUTS=inputs_cam KEYS=keys_driving.txt OUT=runs GPU=0 \
   PY_PI3=<python A> PY_LPIPS=<python B> PY_GDINO=<python C> OBJ=1 MANIFEST=test_index.json \
   PAIRS=gold_scenes.tsv OBOX_TABLE=gold_oriented_boxes.tsv FVD_SUBSETS=all bash p2v/run_p2v_metrics.sh
   ```
   `OBJ=1` (object recall) applies to driving clips only; use `OBJ=0` for indoor and outdoor key lists.
   The script runs `precheck.py` first (every video present, 49 frames, correct size) and writes
   `runs/<method>/{metrics_a4,metrics_a0,lpips,struct,objpos,fvd_<subset>}.json`.
4. Tables:
   ```bash
   python p2v/summarize.py --index test_index.json --runs runs --methods wan22,fun_depth,driving,multidomain \
       --subsets all --keys keys_driving.txt --fvd 1 > table_driving.md
   ```
   `--subsets all` pools all listed keys (the paper tables); `physai,waymo,nuscenes` gives per-dataset blocks; `--pairs A-B` adds paired
   differences with bootstrap intervals; `--objpos_json` reads object recall of all methods from one merged file.

Test keys: driving 185 clips (PhysicalAI-AV, Waymo, nuScenes), indoor 309 windows from the four test homes, outdoor 60 clips; the
key lists, the camera table (`cameras.tsv`: key, scene_json, cam_file, cam_sha1), the gold scene list (`gold_scenes.tsv`: seg,
scene_json) and the oriented-box table are distributed with the dataset.

### Indoor 309 windows: control videos used in the paper

The paper's proxy-to-video indoor table uses 309 windows of the unseen test homes (a group of 43 windows and a group of 266). For
122 of them (21 of the 43, 101 of the 266) the control video was a gold rendering with corrected people, which differs from the
`render_gold.mp4` of the dataset; for the other 187 windows both files are identical. The 122 files are in two packages of the
dataset, members `indoor/<clip>/render_gold_paper_p2v.mp4`, no clip in both:

| Package | Windows | Size | md5 | Per-window table |
|---|---|---|---|---|
| `data/proxies/indoor_render_gold_p2v_paper.tar` | 21 of the 43 | 104.6 MiB | `d5b5158082ba92f813080ef317e8c156` | `data/lists/p2v_indoor_unseen43_paper_ctl.tsv` |
| `data/proxies/indoor_render_gold_p2v_paper_rest266.tar` | 101 of the 266 | 520.6 MiB | `bb6eb48e48b82fcd87cb703ce44009df` | `data/lists/p2v_indoor_unseen266_paper_ctl.tsv` |

To reproduce the indoor p2v numbers, replace `render_gold` with the packed rendering for these windows. Table columns: clip,
differs or not, both md5s, member path.

```bash
P=$PV_ROOT/data/proxies    # PV_ROOT = directory of the downloaded dataset
L=$PV_ROOT/data/lists
cd ~/proxyverse_data                                   # where indoor_render_gold.tar was extracted
for t in indoor_render_gold_p2v_paper indoor_render_gold_p2v_paper_rest266; do tar -xf $P/$t.tar; done
                                                       # -> indoor/<clip>/render_gold_paper_p2v.mp4 (21 + 101 = 122 files)
# per-window control video used in the paper: differing windows take the packed file, the rest keep render_gold.mp4
# both lists for the 309 windows; only the first one for the 43
for l in p2v_indoor_unseen43_paper_ctl p2v_indoor_unseen266_paper_ctl; do
  awk -F'\t' 'NR>1{print $1"\t"($2==1 ? $5 : "indoor/"$1"/render_gold.mp4")}' $L/$l.tsv
done > ctl_in309_paper.tsv
# or overwrite in place (drops the dataset render_gold):
# for f in indoor/*/render_gold_paper_p2v.mp4; do cp -f "$f" "$(dirname "$f")/render_gold.mp4"; done
```
