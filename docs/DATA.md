# Data overview

The data is hosted in the gated Hugging Face repository
[ProxyVerse-15K-data](https://huggingface.co/datasets/kehong/ProxyVerse-15K-data). Its data card is the reference for the package
list, sizes, unpacking, checksums and licenses; this page is a short summary for users of the code.

## Scale

14,923 clips, 111.99 hours, 5,662,559 scene frames.

| Domain | Upstream datasets (clips) | Clips | Gold (test) | Split train / val / test |
|---|---|---|---|---|
| Driving | PhysicalAI-AV 1,906; Waymo 957; nuScenes 657 | 3,520 | 185 (PhysicalAI 64, Waymo 61, nuScenes 60) | 3,197 / 138 / 185 |
| Outdoor walking | Sekai 2,286; MiraData (Pexels) 35 | 2,321 | 60 (Sekai 46, MiraData 14) | 2,210 / 23 / 60, plus 28 clips marked `other` |
| Indoor egocentric | Nymeria | 9,082 (24 s windows) | 866 | 8,160 / 56 / 866 |

- The test-set gold is the 1,111 clips with a non-empty `scene_gold` column of `data/MANIFEST_FINAL.tsv` (driving 185, outdoor 60,
  indoor 866). The `is_gold=1` flag additionally covers 61 outdoor clips with keyframe gold only (`scene_gold_kf`; all Sekai: train 58, val 2,
  other 1); select the test set by `split` or `scene_gold`, not by `is_gold`.
  The paper uses 142 outdoor gold clips; 121 are included in the data release, and the 21 MiraData-sourced keyframe-gold clips are not redistributed.
- PhysicalAI-AV data is not redistributed (clip IDs, splits and official uuids only). MiraData (Pexels) is included only for the 14
  test clips, solely to reproduce the reported test results. With these exclusions the release has data for 12,996 clips.

## Dataset layout (Hugging Face)

```
data/
  MANIFEST_FINAL.tsv     one row per clip: domain, source, split, duration, frames, fps, package paths, train_* / eval_sets columns
  SOURCES.tsv            upstream dataset, official ID, time range and raw-data location of every clip
  FORMAT.md              field-level description of scenes and manifest columns
  lists/                 split lists, training lists
  proxies/               proxy scenes, cameras and proxy renderings (tar / tar.gz packages)
  frames/                real image frames in compact form (eval_frames/, driving/, indoor/, outdoor_raw_clips/)
  samples/               9 complete test clips, no unpacking needed (input of tools/run_baselines/)
  demo/                  baseline result videos
examples/
  ext_drive_edit/        example results of tools/ext_drive_edit/ (Argoverse 2 and PandaSet)
weights/                 (weights repository) baseline and third-party weights, see docs/WEIGHTS.md
```

## Using the data with this code

- Set `PV_ROOT` to the directory that holds the downloaded `data/` (and `weights/`).
- `tools/run_baselines/prepare_inputs.py` builds the v2p / p2v run directories from `data/samples/`.
- `tools/frames_mp4/` restores the training frames from the compact mp4 / source-clip form; test, validation and gold frames are
  shipped as original JPEGs in `data/frames/eval_frames/`.
- Scenes use a world frame with z up and OpenCV camera axes; frames are aligned by index (`frames[i]`), not by timestamp.

## License

Data created by us: CC BY-NC 4.0. Source-derived content remains subject to the terms of each source dataset; see the
[Licenses and terms](../README.md#licenses-and-terms) section of the main README and the data card.
