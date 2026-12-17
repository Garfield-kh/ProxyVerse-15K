#!/usr/bin/env python
"""teacher mode material packing: 3 scenes per dataset, each scene has materials (for teacher) + referee (only for eval service).

Reuse Pack from blk_v02/pack_v02.py (frames/camera/sensor depth/point cloud/label layers/objects_merged/SOURCES); changes only in this file:
  - 32 keyframes (v02 uses 16);
  - no start scene: scene_init.json is written only into referee/ (used by eval service as reference); materials/ has no scene_init / scene.json;
  - DL3DV / SpatialVID: put labels/_structure_weak_v16/<clip>/structure.json (new weak ground layer) into labels/;
  - Oxford Spires: full sequence is too large (6000-11000 frames), take only the selected clip and one cam0 clip before/after (about 450 frames),
    record scene as modelled_scope; point cloud = merged points_static of these clips;
  - large sequences (CA-1M / ScanNet++ thousands of frames): cap referee / final_test at 48 frames each (still take g%8==4 / g%8==6; no depth for any of these frames);
  - prepend notes to SOURCES.md (pseudo-labels are not ground truth, origin and confidence of each layer), remove the scene_init line, add weak ground layer note;
  - labelpack/ view: materials without photos is the "label pack"; the replay pipeline reads only it (see replay_teacher.py).

  python pack_teacher.py --ds waymo            # 3 scenes for that dataset
  python pack_teacher.py --all
Output: $P/blockout/gold/expert_teacher/_staging/<key>/{materials,referee,MANIFEST.json}; shared docs _staging/_kit/
"""
import argparse, glob, json, math, os, shutil, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = (__import__("os").environ['V2B_PROJ'])
V02 = f"{P}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/pk"
sys.path.insert(0, HERE); sys.path.insert(0, V02)
import pack_v02 as PV
import v02_lib as L

OUT = f"{P}/blockout/gold/expert_teacher/_staging"
WEAK = f"{P}/labels/_structure_weak_v16"
PV.N_KEY = 32
REF_CAP = 48

PICKS = {
    "waymo": ["3577352947946244999_3980_000_4000_000", "30779396576054160_1880_000_1900_000", "12866817684252793621_480_000_500_000"],
    "nuscenes": ["scene-0916", "scene-0221", "scene-0103"],
    "ca1m": ["45261179", "45662921", "42897501"],
    "scannetpp": ["7bc286c1b6", "09c1414f1b", "4e0b8cbd33"],
    "oxspires": ["2024-03-13-observatory-quarter-02_c013", "2024-03-14-blenheim-palace-01_c010", "2024-05-20-bodleian-library-02_c004"],
    "dl3dv": ["8K_0341e71a8f_s000", "2K_48f9a4e18c_s000", "11K_f33bfc22a1_s096"],
    "spatialvid": ["e107736a-ab0b", "00de627f-18b3", "c3a49a4b-a7f6"],
    "dronescapes": ["barsana_2580_121", "herculane_8880_121", "gradistei_8880_121"],
}
PICK_NOTE = {"scannetpp_4e0b8cbd33": "选中 clip 是 4e0b8cbd33_c018；按“每条完整序列一份白模”给整条序列（22 个 clip）。"}


def keys_of(ds):
    return [f"{ds}_{s}" for s in PICKS[ds]]


def resolve(key):
    ds, rest = key.split("_", 1)
    if ds != "oxspires":
        return PV.resolve(key)
    seq, c = rest.rsplit("_c", 1); n = int(c)
    clips = []
    for k in (n - 1, n, n + 1):
        d = f"{PV.LB}/oxspires/{seq}_c{k:03d}"
        if os.path.isdir(f"{d}/frames") and os.path.exists(f"{d}/cameras.json"):
            clips.append(d)
    return ds, rest, clips


class TPack(PV.Pack):
    def __init__(self, key, out):
        self.key = key; self.ds, self.scene, self.clips = resolve(key)
        self.root = f"{out}/{key}"; self.M = f"{self.root}/materials"; self.R = f"{self.root}/referee"
        self.log = []
        self.scope = None
        if self.ds == "oxspires":
            names = [os.path.basename(c) for c in self.clips]
            self.scope = dict(kind="region", clips=names,
                              note=f"Oxford Spires 整条序列 6000–11000 帧，老师模式只给选中 clip {self.scene} 及前后各 1 个 cam0 clip"
                                   f"（{', '.join(names)}）；白模只覆盖这段区域，必须写顶层 modelled_scope，不能当整条序列的完整白模。")

    def run(self):
        t0 = time.time()
        for d in (self.M, self.R):
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.makedirs(d)
        self.load(); self.frames_and_cams(); self.cap_sets(); self.points(); self.labels(); self.weak_structure()
        self.scene_init(); self.move_init(); self.docs(); self.manifest(time.time() - t0)

    def cap_sets(self):
        """referee / final_test frame lists for the server capped at REF_CAP (all g%8 in {4,6} frames stay without depth)."""
        F = json.load(open(f"{self.R}/frames.json"))
        for k in ("referee", "final_test"):
            s = self.sets[k]
            if len(s) > REF_CAP:
                idx = np.round(np.linspace(0, len(s) - 1, REF_CAP)).astype(int)
                s = [s[i] for i in sorted(set(idx))]
            F["sets"][k] = s
        F["sets"]["held_out_all"] = sorted(set(self.sets["referee"]) | set(self.sets["final_test"]))
        self.sets = dict(referee=F["sets"]["referee"], final_test=F["sets"]["final_test"])
        PV.jdump(F, f"{self.R}/frames.json")
        cams = json.load(open(f"{self.M}/cameras.json"))
        cams["held_out"]["note"] = ("no sensor / pseudo depth is given for any held-out frame (every g%8==4 or 6); blk metrics uses "
                                    f"{len(F['sets']['referee'])} of the referee frames, the final score {len(F['sets']['final_test'])} final_test frames")
        cams["held_out"]["metrics_referee_subset"] = F["sets"]["referee"]
        PV.jdump(cams, f"{self.M}/cameras.json")
        if self.scope:
            self.scope["frames"] = [0, len(self.G) - 1]

    def points(self):
        if self.ds != "oxspires" or len(self.C) == 1:
            return super().points()
        Xs, Cs = [], []
        for c in self.C:
            z = np.load(f"{c['dir']}/points_static.npz"); Xs.append(z["xyz"]); Cs.append(z["rgb"])
        X = np.concatenate(Xs).astype(np.float32); rgb = np.concatenate(Cs); vox = 0.05
        q = np.floor(X / vox).astype(np.int64); _, first = np.unique(q, axis=0, return_index=True)
        if len(first) > 4_000_000:
            first = np.random.default_rng(0).choice(first, 4_000_000, replace=False)
        first.sort()
        np.savez_compressed(f"{self.M}/points.npz", P=X[first], rgb=rgb[first])
        self.points_info = dict(file="points.npz", n=int(len(first)), voxel=vox,
                                note=f"TLS map (static laser scan) points visible somewhere in clips {[c['name'] for c in self.C]}, merged, voxel 0.05 m; GT geometry, may miss people / moved objects")
        self.say(f"points.npz: {len(first)} points (oxspires {len(self.C)} clips merged)")

    def weak_structure(self):
        if self.ds not in ("dl3dv", "spatialvid") or self.structure:
            return
        d = f"{WEAK}/{self.scene}"
        if not os.path.exists(f"{d}/structure.json"):
            self.say("WARNING: no weak structure layer"); return
        LD = f"{self.M}/labels"
        shutil.copy(f"{d}/structure.json", f"{LD}/structure.json"); self.lab_files["structure.json"] = f"{d}/structure.json"
        for im in ("topview.png", "overlay_3frames.jpg"):
            if os.path.exists(f"{d}/{im}"):
                shutil.copy(f"{d}/{im}", f"{LD}/structure_{im}")
        self.structure = json.load(open(f"{d}/structure.json"))
        self.say(f"weak structure layer: {len(self.structure.get('entities', []))} entities")

    def move_init(self):
        shutil.move(f"{self.M}/scene_init.json", f"{self.R}/scene_init.json")
        if os.path.exists(f"{self.M}/scene.json"):
            os.remove(f"{self.M}/scene.json")

    def docs(self):
        import sources_md as SM
        s = SM.render(self)
        s = "\n".join(l for l in s.splitlines() if not l.startswith("| scene_init.json"))
        s = s.replace("16 key frames", f"{len(self.key_frames)} key frames")
        if self.ds in ("dl3dv", "spatialvid") and self.structure:
            s = s.replace("| labels/structure.json | scene structure layer (walls / floors / ceilings / doors / windows, or roads / sidewalks / curbs / facades / ground) | none |",
                          "| labels/structure.json | WEAK ground / floor layer (labels/_structure_weak_v16): one error-driven TIN surface_patch per connected ground layer, fitted on PSEUDO depth x PSEUDO semantics, relative units (s_ref inside the file) | PSEUDO (see 弱地面层 below) |")
        open(f"{self.M}/SOURCES.md", "w").write(cn_head(self) + s)
        jdump_scope = dict(key=self.key, dataset=self.ds, clips=[c["name"] for c in self.C], n_frames=len(self.G),
                           key_frames=self.key_frames, modelled_scope=self.scope, pick_note=PICK_NOTE.get(self.key))
        PV.jdump(jdump_scope, f"{self.M}/SCENE_INFO.json", indent=1)


def cn_head(pk):
    ds = pk.ds
    t = [f"# 场景 {pk.key} 的材料说明（中文摘要在前，英文详表在后）\n",
         "**伪标签不是真值。** 下面每一层都写了它是怎么来的、可信到什么程度。只有标成 GT 的层是数据集真值（而且 GT 也可能有错，",
         "例如 2 Hz 标注插值、静态扫描和视频不同步）。PSEUDO 层是我们自己的模型输出，有可测的错误率；C / U 档、conf ≤ 2、",
         "VLM 类别都要先对照照片和点云再用。标签放在这里不等于它对；标签和照片冲突时以照片为准，并在 decisions.jsonl 里记一条。\n",
         "| 层 | 怎么来的 | 可信程度 |", "|---|---|---|",
         "| frames_all / frames（照片） | 传感器 RGB | 真值（管线不许读，只供你修正时看） |",
         "| cameras.json | 数据集位姿 × 标定（DL3DV / SpatialVID 是数据集自己的 SfM 估计） | 自驾 / 室内 / Oxford：GT；DL3DV / SpatialVID：半真值 |",
         f"| sensor_depth/ 与 {pk.points_info['file']} | {pk.sensor['desc']} | {pk.sensor['status']} |",
         "| labels/depth + depth_conf | 传感器与伪深度融合；conf 4 = 传感器且与伪深度一致，3/2/1 = 伪深度档位，0 = 无值 | 只有 conf 4 是传感器真值；conf 3 实测误差约 1–4 %，conf 1 约 12–29 % |",
         "| labels/inst, seg (+inst_conf) | SAM3 / 分割模型；有 GT 框的动态物体用 GT 框提示 | 伪标签；inst_conf 3/2/1 = 与框 IoU ≥0.7 / 0.5–0.7 / 更低 |",
         "| labels/objects_merged.json | 全部标签物体：`box_src`（gt = 数据集标注，fit = 我们拟合的框，none = 无框）、`cls_src`（gt / seg / vlm…）、boxcheck 档位 A/B/C/U 与推荐框、动态轨迹档位 | gt 框 = 标注；fit 框与类别 = 伪标签，按档位用（标准 §4.2） |",
         "| labels/<clip>/humans_pose_v2.json | 两个人体模型对同一 GT 框求姿态，档 A/B/C/S_* | 伪标签，且不独立于框；Human3R 根位置偏约 83 cm，从不用 |",
         ]
    if ds not in ("dl3dv", "spatialvid"):
        t.append("| labels/structure.json | 结构层（墙 / 地 / 顶 / 门窗，或路 / 人行道 / 路缘 / 立面 / 地面），逐字段 provenance | 由数据集三维真值（激光网格、LiDAR 语义、官方地图、TLS；Dronescapes 为官方 SfM 重建）几何拟合，半真值 |")
    else:
        t.append("| labels/structure.json（本数据集特有） | **弱地面层**（新做）：伪深度 × 伪语义上 CPU 拟合的误差驱动粗三角面，相对尺度，s_ref 在文件里 | 伪标签；覆盖率 / 残差见文件 qc 字段；不是真值 |")
    if ds == "nuscenes":
        t.append("| nuScenes zfix | 起相机、点、框、姿态都已做逐帧高度校正（zfix-rev16b），与结构层同一坐标系；**不要再减 dz** | 校正后远处地面中位差 0.7 cm；约 24 % 路面板 p90 > 30 cm |")
    if ds == "oxspires":
        t.append(f"| 范围 | 只给了 {', '.join(c['name'] for c in pk.C)} 三段（选中 clip 及前后各 1 段） | scene.json 必须写 modelled_scope |")
    t.append("\n帧号一律是全局帧号（cameras.json）。留出帧（g%8==4 或 6）没有深度，照片可以看。\n\n---\n")
    return "\n".join(t) + "\n"


def write_kit(out):
    """Shared docs for every dataset workspace: r4 spec, labeling method, labelpack spec, FORMAT, templates, classes."""
    K = f"{out}/_kit"; os.makedirs(K, exist_ok=True)
    for src, dst in ((f"{P}/docs/spec/BLOCKOUT_SPEC_v0.3_draft_r4.md", "BLOCKOUT_SPEC_v0.3_r4.md"),
                     (f"{P}/docs/spec/LABELING_METHOD_v16.md", "LABELING_METHOD_v16.md"),
                     (f"{P}/docs/spec/LABELPACK_SPEC.md", "LABELPACK_SPEC.md"),
                     (f"{V02}/kit/FORMAT.md", "FORMAT_v0.2_machine.md")):
        shutil.copy(src, f"{K}/{dst}")
    PV.jdump(L.template_table(), f"{K}/templates.json", indent=1)
    PV.jdump(dict(version=L.CLASSES_VERSION, groups=L.CLASS_GROUPS), f"{K}/classes.json", indent=1)
    shutil.copy(f"{P}/labels/_structure_weak_v16/_summary.md", f"{K}/structure_weak_v16_summary.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", action="append"); ap.add_argument("--key", action="append"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    keys = list(a.key or [])
    for ds in (PICKS if a.all else (a.ds or [])):
        keys += keys_of(ds)
    write_kit(a.out); bad = []
    for k in keys:
        try:
            TPack(k, a.out).run()
        except Exception:
            import traceback; traceback.print_exc(); bad.append(k)
    if bad:
        print("FAILED:", bad); sys.exit(1)


if __name__ == "__main__":
    main()
