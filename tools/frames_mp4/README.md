# tools/frames_mp4: restore image frames from the compact frame files

Real image frames of the training clips are distributed in a compact form in `$PV_ROOT/data/frames/` of the dataset
(`$PV_ROOT/data/frames/MANIFEST.tsv` gives the form and file of every clip). These scripts restore them as JPEG frames.

| File | Purpose | Requirements |
|---|---|---|
| `unpack_mp4_to_frames.py` | driving / indoor training clips (driving 3,197, indoor 8,160): `<clip>.mp4` + `<clip>.mp4.frames.json` → jpg frame directory with the original file names; self-checks frame count, resolution, file names and sampled thumbnails, exits with an error otherwise | Python 3.8+ standard library; ffmpeg 5.1 or newer (verified with 9.0.2) |
| `extract_outdoor_frames.py` | outdoor: extracts the frames listed in the index from the 60 s source clips, with the same names as the original frames | opencv-python-headless 4.11.0 pip wheel, numpy |
| `outdoor_frames_index.json.gz` | outdoor frame index: source clip path, split, width / height and source frame numbers of all 2,321 clips | – |

```bash
OUT=<output root>; FFMPEG=<ffmpeg>
T=$PV_CODE/tools/frames_mp4
# indoor: one clip; <LocNN> is the location in the clip id (driving: data/frames/driving/<clip>.mp4, no <LocNN>)
python3 $T/unpack_mp4_to_frames.py $PV_ROOT/data/frames/indoor/<LocNN>/<clip>.mp4 $PV_ROOT/data/frames/indoor/<LocNN>/<clip>.mp4.frames.json $OUT/indoor/<clip> --ffmpeg $FFMPEG
# indoor: a whole domain (driving: $PV_ROOT/data/frames/driving/*.mp4)
for v in $PV_ROOT/data/frames/indoor/*/*.mp4; do s=$(basename $v .mp4); python3 $T/unpack_mp4_to_frames.py $v $v.frames.json $OUT/indoor/$s --ffmpeg $FFMPEG; done
# outdoor: one clip / one split (train, val, test, other)
python3 $T/extract_outdoor_frames.py --index $T/outdoor_frames_index.json.gz --clips-root $PV_ROOT/data/frames/outdoor_raw_clips --out $OUT/outdoor --seg outdoor_wbx01
python3 $T/extract_outdoor_frames.py --index $T/outdoor_frames_index.json.gz --clips-root $PV_ROOT/data/frames/outdoor_raw_clips --out $OUT/outdoor --all --split train
```

Restored directory and file names: `driving/<clip>/00000.jpg`, `indoor/<clip>/00000.jpg`, `outdoor/<clip>/<source frame number>.jpg`.

- Driving / indoor frames go through H.264 (crf 14) and are not bit-identical to the original JPEGs. For test, validation and gold
  use the original frames in `$PV_ROOT/data/frames/eval_frames/` (plain tar packages, no script needed; verify with
  `md5sum -c MD5SUMS`).
- Outdoor frames re-extracted with the OpenCV version above are byte-identical to the original frames.
- Source clips of MiraData (Pexels) are included only for the 14 test clips (solely to reproduce the reported test results; not for
  training or redistribution; the MiraData terms and the Pexels License apply). The other 21 MiraData clips stay in the index with
  their original relative path `longtake_raw/mira_pexels/v/<pexels id>.mp4`; `extract_outdoor_frames.py` prints `MISSING CLIP` and
  skips them (`--all` does not stop). Videos you download yourself can be placed there, but a different version (resolution,
  encoding, length) may not align frame by frame with the proxies.
