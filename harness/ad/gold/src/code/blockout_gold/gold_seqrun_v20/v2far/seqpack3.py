

import glob, hashlib, json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "step2"))
import seqpack2 as S2P
SP = S2P.SP; P = S2P.P; SEQ = S2P.SEQ
V2 = f"{P}/blockout/gold_seqrun_v20/v2far"; OUT = f"{V2}/_staging"; VROOT = f"{V2}/_vseq"
OUT1 = f"{V2}/_staging_step1"; VSEQ1 = f"{P}/blockout/init_seq_vs_clip_v20/staging/vseq"

SRC_MD = """

## v2far v20 新增两层（IMPROVE5 第 3 条，远处建筑）
| 文件 | 内容 | 可信度 |
|---|---|---|
| labels/objects_farbld_v2.json | 最终 objects 层里没有 3D 框的 building 实例补的远景框（box_src=far_facade_fit，id 与 objects_merged 的 id 相同）；`facade` = 竖直立面（origin、u 水平方向、n 朝相机的法向、u_range、z_range、width_m、height_m、depth_spread_m）；fit_status=ok 才有框 | 由 conf>=2 伪深度拟合，远处误差大，当提示用，和照片/点核对 |
| points_static_sem.npz | 静态点云（与 labels 侧 points_static.npz 同口径，包坐标）：xyz、rgb、weight，加 sem（seg 类别号，类名见 seg_classes，255=无票）和 sem_frac（得票占比）| 伪深度 conf>=2 反投影，相机深度 (0.1,150) m 以外的点被截掉；远处稀 |
"""

SRC_MD_HUM = """

## hd v20 人体姿态层
| 文件 | 内容 | 可信度 |
|---|---|---|
| labels/humans_pose_v2_seq.json | 整条序列的 humans_pose_v2（格式同上文 humans_pose_v2.json；帧号 = 包帧号，person id = 整条 GT id）| 伪标签，只有近处的人有；init 里 A/B 档关节已写成 kind=human 的人（逐帧 poses，其余帧中性人偶），人物照原样保留，不要删改 |
"""

def sha(p):
    h = hashlib.sha256(); f = open(p, "rb")
    for b in iter(lambda: f.read(1 << 20), b""):
        h.update(b)
    return h.hexdigest()

def add_far(key, root):
    ds, seq = key.split("_", 1); S = f"{SEQ}/{ds}/{seq}"; M = f"{root}/{key}/materials"; rep = dict(key=key, src=S, when=time.strftime("%F %T"))

    for name, dst in (("objects_farbld_v2.json", f"{M}/labels/objects_farbld_v2.json"), ("points_static_sem.npz", f"{M}/points_static_sem.npz"),
                      ("humans_pose_v2.json", f"{M}/labels/humans_pose_v2_seq.json")):
        s = f"{S}/{name}"
        if os.path.exists(s):
            if os.path.exists(dst) and sha(dst) != sha(s):
                shutil.move(dst, f"{dst}.bak_{int(time.time())}")
            shutil.copy2(s, dst); rep[name] = dict(present=True, sha256=sha(dst), bytes=os.path.getsize(dst))
        else:
            rep[name] = dict(present=False)
    sm = f"{M}/SOURCES.md"
    if any(rep[n]["present"] for n in ("objects_farbld_v2.json", "points_static_sem.npz")) and os.path.exists(sm) and "v2far v20" not in open(sm).read():
        open(sm, "a").write(SRC_MD)
    if rep["humans_pose_v2.json"]["present"] and os.path.exists(sm) and "humans_pose_v2_seq" not in open(sm).read():
        open(sm, "a").write(SRC_MD_HUM)
    pr = f"{S}/_work/points_sem_report.json"
    if os.path.exists(pr):
        r = json.load(open(pr)); rep["points_sem_z150"] = dict(rule=r.get("rule"), n_points=r.get("n_points"), n_building_samples_dropped_by_z150=r.get("n_building_samples_dropped_by_z150"))
    json.dump(rep, open(f"{root}/{key}/FAR_LAYERS.json", "w"), indent=1)
    return rep

def pack2(key):
    ds = key.split("_")[0]; t0 = time.time(); S2P.OUT = OUT
    if not os.path.exists(f"{OUT}/{key}/MANIFEST.json"):
        V, rep = S2P.build_full(key, VROOT); print("vseq", json.dumps(rep)[:300], flush=True)
        SP.SeqPack(key, OUT, V, SP.OBJ_LAYER[ds]).run()
    F = json.load(open(f"{OUT}/{key}/referee/frames.json")); S2P.bridge(key, len(F["frames"]))
    far = add_far(key, OUT)
    json.dump(dict(key=key, secs=round(time.time() - t0, 1), objects_layer=SP.OBJ_LAYER[ds], n_frames=len(F["frames"]), far_layers={k: v.get("present") for k, v in far.items() if isinstance(v, dict) and "present" in v}),
              open(f"{OUT}/{key}/PACK_v20.json", "w"))
    print("packed", key, len(F["frames"]), round(time.time() - t0, 1), json.dumps({k: v.get("present") for k, v in far.items() if isinstance(v, dict) and "present" in v}), flush=True)

def pack1(key):
    ds = key.split("_")[0]; t0 = time.time()
    V = sorted(glob.glob(f"{VSEQ1}/{key}/*_seq")); assert len(V) == 1 and os.path.exists(f"{V[0]}/VSEQ_DONE"), V
    if not os.path.exists(f"{OUT1}/{key}/MANIFEST.json"):
        SP.SeqPack(key, OUT1, V[0], SP.OBJ_LAYER[ds]).run()
    far = add_far(key, OUT1)
    print("packed step1", key, round(time.time() - t0, 1), json.dumps({k: v.get("present") for k, v in far.items() if isinstance(v, dict) and "present" in v}), flush=True)

if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--step1":
        for k in a[1:]:
            pack1(k)
    else:
        for k in a:
            pack2(k)
