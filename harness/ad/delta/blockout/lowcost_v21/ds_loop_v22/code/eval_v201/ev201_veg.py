

import argparse, hashlib, json, os, re, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
D = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22")
sys.path.insert(0, f"{D}/code/eval_v2"); sys.path.insert(0, f"{D}/code")
import ev2_raw as ER
import obj_cmp as OC
from scipy.spatial import cKDTree
VER = "eval_v2.0.1-cand"
VEG_RE = re.compile(r"(?<!s)tree|vegetation|palm|shrub|bush|hedge", re.I)
SHRUB_RE = re.compile(r"shrub|bush|hedge|grass", re.I)

def trees_noskip(items):

    parts = [it for it in items if OC.TREE_RE.search(it["cat"]) and not OC.NOT_TREE.search(it["cat"]) and it["hi"][2] >= 1.0]
    n = len(parts); par = list(range(n))
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    C = np.array([(p["lo"][:2] + p["hi"][:2]) / 2 for p in parts]) if n else np.zeros((0, 2))
    for i in range(n):
        for j in np.nonzero(np.linalg.norm(C - C[i], axis=1) <= 1.5)[0]:
            par[f(i)] = f(int(j))
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(parts[i])
    inst = []
    for g in groups.values():
        lo = np.min([p["lo"] for p in g], 0); hi = np.max([p["hi"] for p in g], 0)
        if hi[2] < 3.0:
            continue
        low = min(g, key=lambda p: p["lo"][2])
        inst.append(dict(xy=(low["lo"][:2] + low["hi"][:2]) / 2, top=float(hi[2]), crown=float(max(hi[:2] - lo[:2])), ids=[p["id"] for p in g][:6]))
    return inst

def h_axes(q):
    R = np.asarray(q.get("R") or np.eye(3), float); s = np.asarray(q["size"], float)
    cols = sorted([R[:, i] * s[i] / 2 for i in range(3)], key=lambda v: -np.linalg.norm(v[:2]))
    return cols[0][:2], cols[1][:2]

def measure(sc, cams, grid, Z, lkd, lP):
    objs = sc["objects"]; un, blob, grey = [], [], 0
    for o in objs:
        cat = str(o.get("category", ""))
        if not VEG_RE.search(cat) or o.get("kind") == "dynamic":
            continue
        ells = [q for q in (o.get("parts") or []) if q.get("shape") in ("ell", "sphere")]
        if not o.get("parts"):
            ells = [dict(shape="ell", center=b["center"], size=b["size"], R=b.get("R"), _boxonly=True)
                    for b in (o.get("boxes") or []) if b.get("frame", -1) in (-1, None)][:1]
        if not ells:
            continue
        ctr = np.array([q["center"][:2] for q in ells], float)
        if float(OC.dist_path(ctr, cams).min()) > 100:
            continue
        big = [q for q in ells if max(q["size"]) > 3.0]
        grey += sum(1 for q in big if q.get("rgb") is None and not q.get("_boxonly"))
        gq = any(q.get("rgb") is None and not q.get("_boxonly") for q in big)
        if big and (not o.get("obj_tmpl") or gq):
            un.append(dict(id=o.get("id"), cat=cat, tmpl=bool(o.get("obj_tmpl")), grey=gq, boxonly=bool(big[0].get("_boxonly"))))
        for q in ells:
            a, b = h_axes(q); la, lb = 2 * np.linalg.norm(a), 2 * np.linalg.norm(b)
            if la <= 15.0:
                continue
            asp = la / max(lb, 0.1); cov = None
            if lkd is not None:
                u = np.linspace(-1, 1, 21); U, V = np.meshgrid(u, u); m = U ** 2 + V ** 2 <= 1
                pts = q["center"][:2] + U[m][:, None] * a[None] + V[m][:, None] * b[None]
                g = ER.gh_at(Z, grid, pts); hit = 0
                for p_, gz, idx in zip(pts, g, lkd.query_ball_point(pts, 1.0)):
                    hit += bool(idx) and bool((lP[idx, 2] > gz + 2.0).any())
                cov = hit / max(len(pts), 1)
            if asp > 3.0 or (cov is not None and cov < 0.5):
                blob.append(dict(id=o.get("id"), cat=cat, tmpl=bool(o.get("obj_tmpl")), long=round(float(la), 1), aspect=round(float(asp), 2),
                                 lidar_cov=None if cov is None else round(cov, 3), at=[round(float(x), 1) for x in q["center"]]))
                break
    items = []
    for o in objs:
        cat = str(o.get("category", ""))
        if o.get("kind") == "dynamic" or OC.SKIP_RE.search(cat):
            continue
        pp = OC.obj_pts(o)
        if pp is not None:
            items.append(dict(id=o.get("id"), cat=cat, lo=pp.min(0), hi=pp.max(0)))
    env = []
    for t in OC.near(trees_noskip(items), cams):
        if lkd is None:
            break
        idx = lkd.query_ball_point(t["xy"], t["crown"] / 2 + 1.0)
        if len(idx) < 30:
            continue
        z = lP[idx, 2]; g = float(ER.gh_at(Z, grid, t["xy"][None])[0])
        if (z > g + 2.0).sum() < 30:
            continue
        e97 = float(np.percentile(z, 97)); pts = lP[idx][z > g + 2.0, :2]
        lw = float(max(np.percentile(pts[:, 0], 97) - np.percentile(pts[:, 0], 3), np.percentile(pts[:, 1], 97) - np.percentile(pts[:, 1], 3)))
        ot = t["top"] > e97 + max(3.0, 0.5 * max(e97 - g, 0.0)); ow = t["crown"] > 2 * max(lw, 0.5)
        if ot or ow:
            env.append(dict(xy=[round(float(x), 1) for x in t["xy"]], top=round(t["top"], 1), env97=round(e97, 1), crown=round(t["crown"], 1), lw=round(lw, 1),
                            over_top=bool(ot), over_w=bool(ow), ids=t["ids"]))
    return dict(n_untmpl=len(un), n_untmpl_shrub=sum(1 for u in un if SHRUB_RE.search(u["cat"])), n_env=len(env), n_env_big=sum(1 for e in env if e["crown"] > 15),
                n_blob=len(blob), n_grey=grey, untmpl=un[:40], env=env[:40], blob=blob[:40])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--arm", action="append", default=[]); a = ap.parse_args()
    t0 = time.time(); key = a.key
    g2p = json.load(open(f"{D}/gold121_g2.json"))[key]["gold"]; scG = json.load(open(g2p)); frames = scG["frames"]
    grid = ER.C3.Grid(frames); cams = np.array([np.array(f["c2w"], float)[:3, 3] for f in frames])
    Z, zsrc = ER.ground_map(key, grid, np.zeros((grid.H, grid.W), bool), np.zeros((grid.H, grid.W), np.float32))
    lP = lkd = None; fl = f"{ER.V2}/_adref/{key}/lidar_rays.npz"
    if os.path.exists(fl):
        lP = np.asarray(np.load(fl)["P"], float)
        if len(lP) > 1500000:
            lP = lP[np.random.default_rng(0).choice(len(lP), 1500000, replace=False)]
        lkd = cKDTree(lP[:, :2])
    code_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
    os.makedirs(f"{D}/eval_v201/raw/{key}", exist_ok=True)
    for spec in [f"G2={g2p}"] + a.arm:
        name, p = spec.split("=", 1)
        if not os.path.exists(p):
            print(key, name, "MISSING", p); continue
        sc = scG if p == g2p else json.load(open(p))
        r = dict(key=key, arm=name, eval_version=VER, code_sha=code_sha, scene=p, mtime=os.path.getmtime(p), g2=g2p, ground_src=zsrc,
                 veg=measure(sc, cams, grid, Z, lkd, lP))
        json.dump(r, open(f"{D}/eval_v201/raw/{key}/{name}.json", "w"), indent=1)
        v = r["veg"]; print(key[:22], name, "untmpl", v["n_untmpl"], "shrub", v["n_untmpl_shrub"], "env", v["n_env"], "blob", v["n_blob"], "grey", v["n_grey"], flush=True)
    print("done", round(time.time() - t0, 1), "s")

if __name__ == "__main__":
    main()
