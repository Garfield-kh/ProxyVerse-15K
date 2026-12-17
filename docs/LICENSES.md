# Licenses and terms

Back to the [main README](../README.md).

- **Driving reference maps** in harness/ad/delta/data_ref/city3d are covered by [separate source licenses and attributions](../harness/ad/delta/data_ref/city3d/DATA_LICENSE.md).
- **Code** in this repository: [MIT License](../LICENSE).
- **Data** created by us (proxy scenes, cameras, renderings, gold, tables and lists, hosted on Hugging Face):
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Content derived from the source datasets below remains subject
  to the terms of each source; where a source's terms are more restrictive, those terms apply.
- **Our model weights** (`v2p_*`, `p2v_*`): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They were trained with
  data derived from the Waymo Open Dataset and are therefore limited to non-commercial use (see the Waymo notice below).
- **Third-party weights** bundled with the weights repository keep their own licenses (table below).

**Research use only, non-commercial.** The data is provided through a gated Hugging Face repository. Before requesting access,
confirm that you have obtained download/use permission from each source dataset below and declare it in the access form; applicants
are responsible for the truth of their declarations. Users must follow each source's terms; this repository only gives the sources
and links. The access form items are listed on the data card.

| Source | What the release contains | License / terms |
|---|---|---|
| Waymo Open Dataset | Driving clips: frames, proxies, renderings, gold | https://waymo.com/open/terms/ |
| nuScenes | Driving clips: frames, proxies, renderings, gold | https://www.nuscenes.org/terms-of-use (CC BY-NC-SA 4.0) |
| Nymeria (Project Aria) | Indoor clips: frames, proxies, renderings, gold | https://www.projectaria.com/datasets/nymeria/ (CC BY-NC 4.0) |
| Sekai | Outdoor clips: source clips, frames, proxies, renderings, gold | https://github.com/Lixsp11/sekai-codebase |
| MiraData (Pexels subset) | Only the 14 test clips (the MiraData clips in test60): source clips, frames, proxies, gold. Provided solely to reproduce the reported test results; must not be used for training or redistributed; users must comply with the MiraData terms and the Pexels License. For the other 21 clips (train 17, val 3, other 1) only clip IDs, splits and official IDs (`pexels:<id>`, see `data/SOURCES.tsv`, `data/lists/`) are provided; download them from the original source (the data construction pipeline is described in the paper). | https://github.com/mira-space/MiraData (its LICENSE grants no rights to copy or distribute); video copyright: https://www.pexels.com/license/ |
| Argoverse 2 | 7 `av2_*` examples of `tools/ext_drive_edit/`, hosted with the dataset (`examples/ext_drive_edit/`; derived videos and scenes) | https://www.argoverse.org/about.html#terms-of-use (data CC BY-NC-SA 4.0: attribution, non-commercial, share-alike; these examples are provided under the same license) |
| PandaSet | 7 `pandaset_*` examples of `tools/ext_drive_edit/`, hosted with the dataset; 2 of them (scenes and plans, no videos) are also in `tools/ext_drive_edit/examples/` | CC BY 4.0 + PandaSet Dataset Terms (the original site pandaset.org is no longer available; archived terms: https://web.archive.org/web/20221205120250/https://scale.com/legal/pandaset-terms-of-use) |
| Pi3 / Pi3X | `weights/Pi3X.tar`, `weights/Pi3_code.tar` | https://github.com/yyfz/Pi3 (Pi3X weights CC BY-NC 4.0; Pi3 code: see upstream) |
| Wan2.2-TI2V-5B | `weights/Wan2.2-TI2V-5B-Diffusers.tar` | https://github.com/Wan-Video/Wan2.2 (Apache-2.0) |
| I3D, GroundingDINO, BERT | `weights/eval_weights.tar` (evaluation) | I3D: see upstream (StyleGAN-V / kinetics-i3d); GroundingDINO: Apache-2.0 (https://github.com/IDEA-Research/GroundingDINO); bert-base-uncased: Apache-2.0 |

**Waymo notice.** Data from the Waymo Open Dataset in this release and its derivatives (including model weights trained with it)
are for non-commercial use only and are subject to the Waymo Open Dataset License Agreement (full text:
https://waymo.com/open/terms/). Attribution: This dataset uses the Waymo Open Dataset, provided by Waymo LLC under license terms
available at waymo.com/open.

## PhysicalAI-AV (not included)

Because of the terms of NVIDIA PhysicalAI-AV, this release contains no PhysicalAI-AV proxies, renderings, cameras or frames,
except for a small amount of illustrative material in `data/samples/` and `data/demo/` of the dataset. Only the clip IDs, splits and
official clip uuids are kept (`data/SOURCES.tsv`). The data construction pipeline is described in the paper.

