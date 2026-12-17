

import os, sys, json, pickle, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import h2_detect as D
HERE = os.path.dirname(os.path.abspath(__file__)); C = os.environ["V2B_HV"] + "/pp_v35/code"; TP = (__import__('os').environ['V2B_PROJ'])
PYO = ((__import__('os').environ.get('PV_PY_MAIN') or 'python')); PYH = ((__import__('os').environ.get('PV_PY_V2B_PHMR') or 'python'))
def _env(gpu):
    return dict(os.environ, PYTHONNOUSERSITE="1", NUMPY_MADVISE_HUGEPAGE="0", OMP_NUM_THREADS="4", CUDA_VISIBLE_DEVICES=str(gpu), HG_TORCH_GPUS=str(gpu))
def recover_track_local(w, IN, R, q, work, gpu=7):
    IN = os.path.abspath(IN); work = os.path.abspath(work); X = D.Win(w); N = X.N; os.makedirs(work, exist_ok=True); log = dict(tool="recover_track_local", run=R["id"], q=q)
    for nm in ("frames", "sam", "cameras.json", "now.json"):
        if not os.path.exists(f"{work}/{nm}"): os.symlink(f"{N}/{nm}", f"{work}/{nm}")
    if q is not None:
        tz = np.load(N + "/tracks.npz"); sel = tz["items"][:, 0] == q; tj = json.load(open(N + "/tracks.json"))
        np.savez_compressed(work + "/tracks.npz", items=tz["items"][sel], m=tz["m"][sel])
        json.dump(dict(tj, tracks=[t for t in tj["tracks"] if t["id"] == q]), open(work + "/tracks.json", "w"))
        ph = pickle.load(open(N + "/phmr.pkl", "rb")); tr = [t for t in ph["tracks"] if t["id"] == q + 1]
        if not tr: log["err"] = "no phmr for tracklet"; return None, log
        pickle.dump(dict(ph, tracks=tr), open(work + "/phmr.pkl", "wb")); log["phmr"] = "reused"
    else:
        PD = D.person_dets(X); it = []; pk = []; hs = []
        for f in R["frames"]:
            d = [x for x in PD.get(f, []) if x["row"] == R["rows"][str(f)]]
            if len(d) != 1: continue
            it.append([0, f]); pk.append(np.packbits(d[0]["m"].ravel())); hs.append(d[0]["box"][3] - d[0]["box"][1])
        np.savez_compressed(work + "/tracks.npz", items=np.array(it, np.int32), m=np.array(pk))
        json.dump(dict(W=X.W, H=X.H, n=X.n, fps=float((X.n - 1) / max(X.ts[-1] - X.ts[0], 1e-6)), tracks=[dict(id=0, f0=it[0][1], f1=it[-1][1], n=len(it), h=float(np.median(hs)), cov=float(R["armcov"]))], rep={}), open(work + "/tracks.json", "w"))
        e2 = dict(_env(gpu), TORCH_HOME=f"{TP}/data/_scout/humans_temporal_r2/_phmr_cache/torch_hub", HF_HOME=f"{TP}/data/_scout/humans_temporal_r2/_phmr_cache/hf", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        with open(work + "/phmr.log", "w") as fo:
            r = subprocess.run([PYH, "-u", C + "/pp_phmr.py", work, X.k], cwd=f"{TP}/third_party/PromptHMR", env=e2, stdout=fo, stderr=subprocess.STDOUT)
        if r.returncode or not os.path.exists(work + "/phmr.pkl"): log["err"] = "phmr failed"; return None, log
        log["phmr"] = "local"

    e = dict(_env(gpu), H2_SPEEDMAX="8", H2_MINPERSON=".3", H2_EXT="0", H2_IDPFX="h2gen_p")
    with open(work + "/ppl.log", "w") as fo:
        r = subprocess.run([PYO, HERE + "/pp_people_h2.py", work, X.k, IN, work + "/ppl.json"], cwd=work, env=e, stdout=fo, stderr=subprocess.STDOUT)
    if r.returncode or not os.path.exists(work + "/ppl.json"): log["err"] = "pp_people failed"; return None, log
    S2 = json.load(open(work + "/ppl.json")); old = {str(o.get("id")) for o in json.load(open(IN))["objects"]}
    gen = [o for o in S2["objects"] if o.get("kind") == "human" and str(o.get("id")).startswith("h2gen_p")]
    log["observer_hit"] = [str(o["id"]) for o in gen if str(o.get("is_observer")) == "True"]
    new = [o for o in gen if str(o.get("is_observer")) != "True" and o.get("poses")]
    rep = json.load(open(work + "/ppl.json.rep.json")) if os.path.exists(work + "/ppl.json.rep.json") else {}
    log["pp_people_dropped"] = rep.get("dropped"); out = []
    for k, o in enumerate(new):
        o = dict(o); o["id"] = f"rt_{w.split('_')[1]}_{R['id']}_q{q}_{k}"
        if o["id"] in old: log["err"] = "id exists " + o["id"]; return None, log
        o["src"] = str(o.get("src")) + f" | h2_people recover_track_local {R['id']} q={q}"; out.append(o)
    log["n_new"] = len(out); log["frames"] = [len(o["poses"]) for o in out]
    return out, log
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
def _interp(Pa, Pb, s):

    P = np.zeros((24, 3)); P[0] = Pa[0] * (1 - s) + Pb[0] * s
    for j in range(1, 24):
        p = PAR[j]; da, db = Pa[j] - Pa[p], Pb[j] - Pb[p]; la, lb = np.linalg.norm(da), np.linalg.norm(db)
        v = da / max(la, 1e-9) * (1 - s) + db / max(lb, 1e-9) * s; nv = np.linalg.norm(v)
        v = v / nv if nv > 1e-3 else (da / max(la, 1e-9) if s < .5 else db / max(lb, 1e-9))
        P[j] = P[p] + v * (la * (1 - s) + lb * s)
    return P
def bridge_person_gap(IN_S, hid, a, b):
    o = [x for x in IN_S["objects"] if str(x.get("id")) == hid][0]; o = json.loads(json.dumps(o)); Pa = np.array(o["poses"][str(a)], float)[:24]; Pb = np.array(o["poses"][str(b)], float)[:24]
    if any(str(f) in o["poses"] for f in range(a + 1, b)): return None, dict(tool="bridge_person_gap", hid=hid, err="gap not empty")
    bx = {int(x["frame"]): x for x in (o.get("boxes") or []) if "frame" in x}; add = []
    for f in range(a + 1, b):
        s = (f - a) / (b - a); Jn = _interp(Pa, Pb, s); o["poses"][str(f)] = Jn.round(4).tolist(); add.append(f)
        if bx:
            h = float(np.ptp(Jn[:, 2]) + .17); bx[f] = dict(frame=f, center=[float(Jn[:, 0].mean()), float(Jn[:, 1].mean()), float(Jn[:, 2].min() - .05 + h / 2)], size=[.5, .5, h])
    if bx: o["boxes"] = [bx[k] for k in sorted(bx)]
    o["src"] = str(o.get("src")) + f" | h2_people bridge {a}-{b}"
    return o, dict(tool="bridge_person_gap", hid=hid, frames=add)
