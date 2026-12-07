

import sys, json, pickle, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
P = (__import__('os').environ['V2B_PROJ']); WK = f"{P}/data/indoor_v30/nymeria_work"
key = sys.argv[1]; OD = f"{WK}/struct/{key}"
TI = pickle.load(open(f"{OD}/topinfo.pkl", "rb"))
sf = json.load(open(sys.argv[2] if len(sys.argv) > 2 else f"{OD}/structure_fix.json"))
cams = json.load(open(f"{WK}/segs/{key}/cameras.json"))["frames"]; CW = np.array([np.array(f["c2w"])[:3, 3] for f in cams])
tag = "before" if len(sys.argv) > 2 else "after"
for ti in TI:
    lo, W, H = ti["lo"], ti["W"], ti["H"]; ext = [lo[0], lo[0] + W * 0.05, lo[1], lo[1] + H * 0.05]
    zf = ti["zf"]
    fig, ax = plt.subplots(figsize=(16, 16 * H / W + 1))
    ax.imshow(np.log1p(ti["FJ"]), origin="lower", extent=ext, cmap="gray_r", vmin=0, vmax=np.log1p(ti["FJ"]).max() * 0.8)
    ax.plot(ti["T2"][:, 0], ti["T2"][:, 1], ".", ms=0.6, color="0.6")
    cm = plt.get_cmap("tab20")
    for i, o in enumerate([o for o in sf["objects"] if o["category"] == "floor" and abs(o["poly"][0][2] - zf) < 0.6]):
        p = np.array(o["poly"])[:, :2]; ax.add_patch(Polygon(p, closed=True, fc=cm(i % 20), alpha=0.25, ec="k", lw=0.5))
        ax.text(*p.mean(0), o["id"].split("_")[-1], fontsize=8)
    for o in sf["objects"]:
        if o["category"] != "wall":
            continue
        col = "r" if o.get("inferred") else "b"
        for pp in o["parts"]:
            c = np.array(pp["center"]); Rr = np.array(pp["R"]); s = pp["size"]
            if abs(c[2] - (zf + 1.3)) > 2.5:
                continue
            t = Rr[:2, 0]; a = c[:2] - t * s[0] / 2; b = c[:2] + t * s[0] / 2
            full = s[1] > 1.5
            ax.plot([a[0], b[0]], [a[1], b[1]], "-", color=col if full else "g", lw=2.2 if full else 1.2, alpha=0.9)
    ax.plot(CW[:, 0], CW[:, 1], "-", color="orange", lw=2); ax.plot(CW[0, 0], CW[0, 1], "o", color="orange")
    for fi in range(0, len(cams), 20):
        Cm = np.array(cams[fi]["c2w"]); fw = Cm[:2, 2] / (np.linalg.norm(Cm[:2, 2]) + 1e-9)
        ax.arrow(Cm[0, 3], Cm[1, 3], fw[0] * 0.7, fw[1] * 0.7, color="darkorange", width=0.02, head_width=0.15)
        ax.text(Cm[0, 3], Cm[1, 3], f"f{fi}", fontsize=8, color="darkred")
    for o in sf["objects"]:
        if o["category"] == "wall":
            c = np.array(o["boxes"][0]["center"]); ax.text(c[0], c[1], o["id"].split("_")[-1], fontsize=6, color="navy")
    ax.set_xlim(max(ext[0], min(CW[:, 0].min(), ti["T2"][:, 0].min()) - 2), min(ext[1], max(CW[:, 0].max(), ti["T2"][:, 0].max()) + 2))
    ax.set_ylim(max(ext[2], min(CW[:, 1].min(), ti["T2"][:, 1].min()) - 2), min(ext[3], max(CW[:, 1].max(), ti["T2"][:, 1].max()) + 2))
    ax.set_aspect("equal"); ax.set_title(f"{key} storey {ti['lv']} floor {zf:.2f} ceil {ti['zc']:.2f}  [{tag}] blue=wall(MPS pts) red=inferred green=lintel/sill over opening, orange=segment cams")
    plt.tight_layout(); plt.savefig(f"{OD}/top_{tag}_lv{ti['lv']}.png", dpi=80); plt.close()
    print(f"{OD}/top_{tag}_lv{ti['lv']}.png")
