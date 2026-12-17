"""ghost_v42 glib.py: shared helpers (site scene resolution, projection, SAM dets) for the wearer-ghost / tv-ghost scans."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_LOCAL = _v2b_os.environ["V2B_LOCAL"]
V2B_PUB = _v2b_os.environ["V2B_PUB"]
import os, json, numpy as np
R = (V2B_HV + "/help9/R8/fix_v38/refine_v41"); FD = (V2B_HV + "/help9/R8/fix_v38/full_v40")
PP = (V2B_HV + "/help9/pp10"); HF = R + "/handfix4"
_P2V = None
def p2v():
    global _P2V
    if _P2V is None:
        _P2V = {}
        for l in open(R + "/p2v_pairs_v42.tsv"):
            c = l.rstrip("\n").split("\t")
            if c[0].startswith("nym_"): _P2V[c[0]] = c
    return _P2V
def site_scene(w):
    """JSON behind the current site window = p2v_pairs_v42.tsv source column (source column is authoritative)."""
    c = p2v().get(w); src = c[7] if c else ""
    EXP = {"full_v40": FD + "/run/{w}/final.json", "roll776": R + "/roll776/chain/{w}/final.json", "batch150": R + "/batch150/chain/{w}/final.json",
           "batch50": R + "/batch50/chain/{w}/final.json", "bigobj": R + "/bigobj/fix2/{w}/final.json", "tvghost": R + "/tvghost/fix/{w}/final.json"}
    return (EXP[src].format(w=w), src) if src in EXP else (None, src)
def site_video(w):
    c = p2v().get(w)
    if not c or not c[6]: return None
    v = c[6]
    if not v.startswith("/"): v = R + "/" + v
    return v.replace((V2B_PUB), (V2B_LOCAL))
_BC = None
def hand_scene(w):
    """hand-layer scene for windows on the list (handfix4/sw/basechk.tsv: B plan + A real).
    Base mismatch (same=False) -> the rebuilt chain6fx/W (None while it is not there yet -> caller must wait).
    Returns (path or None, status)."""
    global _BC
    if _BC is None:
        _BC = {}
        for i, l in enumerate(open(HF + "/sw/basechk.tsv")):
            a = l.rstrip("\n").split("\t")
            if i and len(a) >= 6: _BC[a[0]] = a
    a = _BC.get(w)
    if a is None: return None, "nohand"
    if a[5] != "True":
        p = HF + f"/chain6fx/{w}/final.json"
        return (p, "fx") if os.path.exists(p) and os.path.getsize(p) > 0 else (None, "fx_pending")
    for p in ((HF + f"/chain6/{w}/final.json",) if a[1] == "B" else (HF + f"/trialA/chain_all/{w}/final.json", HF + f"/trialA/chain/{w}/final.json")):
        if os.path.exists(p) and os.path.getsize(p) > 0 and open(os.path.join(os.path.dirname(p), "base.txt")).read().strip() == a[4]: return p, a[1]
    return None, "hand_missing"
def sam_dets(w):
    K = w.rsplit("_", 2)[0]; p = f"{PP}/{w}/sam/{K}.json"
    if not os.path.exists(p): return None
    d = json.load(open(p)); out = {}
    for x in d["dets"]: out.setdefault(x["frame"], []).append(x)
    return out
def cam_proj(fr, X):
    """X (N,3) world -> uv (N,2), depth (N,)"""
    Kc = np.asarray(fr["K"], float); c2w = np.asarray(fr["c2w"], float)
    p = (np.asarray(X, float) - c2w[:3, 3]) @ c2w[:3, :3]; z = p[:, 2]; zz = np.maximum(z, 1e-3)
    return np.stack([Kc[0, 0] * p[:, 0] / zz + Kc[0, 2], Kc[1, 1] * p[:, 1] / zz + Kc[1, 2]], 1), z
def people(s):
    return [o for o in s["objects"] if isinstance(o.get("poses"), dict) and o.get("category") in ("person", "human") and not str(o.get("id", "")).startswith("wearer")]
