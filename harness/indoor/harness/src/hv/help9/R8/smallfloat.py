"""smallfloat.py: small static objects hanging in the air with nothing under them -> drop onto the nearest support below.
  python smallfloat.py IN OUT LOG        (one window)      |   python smallfloat.py --scan WIN...   (report only)
  r9c whitelist version (old one in smallfloat.py.bak_v38wl): only floor-standing small items (WL categories / ids), never
  microwave / sink / basin / wall- or counter-mounted ids (BAN); floor polygons count as support (old version missed them and sank items
  standing on the floor down to the foundation box); the landing support must be the floor (within 5 cm of a floor polygon height);
  drop 0.08..0.30 m only."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, os, json, re, numpy as np
sys.path.insert(0, (V2B_HV + "/help9/R8")); import phys_fix as PF
import cv2
WALLMNT = re.compile(r"picture|painting|poster|frame|mirror|clock|lamp|light|pendant|chandelier|fan|curtain|blind|window|door|shelf|cabinet|hood|tv|television|display|screen|sign|board|dartboard|hook|rack|towel|vent|sconce|speaker|ac|air|thermostat|switch|outlet|calendar|plant_hanging|decoration", re.I)
STRUCT = ("wall", "floor", "ceiling", "stairs", "railing", "column", "rug", "mat")
WL_CAT = {"table", "side_table", "end_table", "stool", "plant", "potted_plant", "pot", "heater", "basket", "box", "bin", "trash_can", "ottoman", "floor_lamp"}
WL_ID = re.compile(r"side_table|end_table|nightstand|stool|potted_plant|plant_pot|planter|heater|basket|hamper|box|bin|ottoman|pouf|floor_lamp", re.I)
BAN = re.compile(r"microwave|sink|basin|wall|counter|mount|shelf|hanging|ceiling|tap|faucet|cabinet|desk_top|worktop", re.I)
MAXDROP, MINDROP, FLOORTOL = 0.30, 0.08, 0.05
def boxes(o): return [PF.obb(p) for p in PF.sparts(o)]
def lohi(L):
    P = np.concatenate([PF.corners(*x) for x in L]); return P.min(0), P.max(0)
def wl(o):
    c, i = PF.cat(o), str(o.get("id"))
    if BAN.search(c + " " + i): return False
    if c == "lamp" or "lamp" in i: return "floor_lamp" in i or "floor lamp" in str(o.get("name", "")).lower()
    if c in WL_CAT: return True
    return bool(WL_ID.search(i)) and c not in STRUCT
def find(sc):
    objs = [o for o in sc["objects"] if o.get("kind") in ("static", "stuff")]
    floors = [(np.asarray(o["poly"], float)[:, :2].astype(np.float32).reshape(-1, 1, 2), float(np.asarray(o["poly"], float)[:, 2].mean())) for o in sc["objects"] if PF.cat(o) == "floor" and "poly" in o]
    sup = []   # (xy lo, xy hi, top z, id)
    for o in objs:
        for c, R, h in boxes(o):
            lo, hi = lohi([(c, R, h)]); sup.append((lo[:2], hi[:2], hi[2], o.get("id")))
    out = []
    for o in objs:
        if o.get("kind") != "static" or PF.cat(o) in STRUCT or not wl(o): continue
        if WALLMNT.search(PF.cat(o) + " " + str(o.get("id"))) and "floor_lamp" not in str(o.get("id")): continue
        L = boxes(o)
        if not L: continue
        lo, hi = lohi(L); vol = float(np.prod(hi - lo))
        if vol > 0.15: continue
        cxy = (lo[:2] + hi[:2]) / 2; bot = lo[2]
        below = [t for a, b, t, i in sup if i != o.get("id") and np.all(cxy >= a - 0.02) and np.all(cxy <= b + 0.02) and t <= bot + 0.03]
        fz = [z for P, z in floors if cv2.pointPolygonTest(P, (float(cxy[0]), float(cxy[1])), False) >= 0 and z <= bot + 0.03]
        below += fz
        if not below or not fz: continue
        top = max(below); gap = bot - top
        if abs(top - max(fz)) > FLOORTOL: continue          # landing support must be the floor
        if MINDROP < gap <= MAXDROP: out.append((o.get("id"), PF.cat(o), round(float(gap), 2)))
    return out
def fix(sc):
    F = {i: g for i, _, g in find(sc)}
    for o in sc["objects"]:
        g = F.get(o.get("id"))
        if g is None: continue
        for key in ("parts", "boxes"):
            for p in (o.get(key) or []):
                if isinstance(p, dict) and "center" in p: p["center"] = [p["center"][0], p["center"][1], p["center"][2] - g]
    return F
if __name__ == "__main__":
    if sys.argv[1] == "--scan":
        for w in sys.argv[2:]:
            if not os.path.exists(f"{os.environ['V2B_HV']}/e42w/n6f/{w}/scene.json"): continue
            r = find(json.load(open(f"{os.environ['V2B_HV']}/e42w/n6f/{w}/scene.json")))
            if r: print(w, r)
    else:
        sc = json.load(open(sys.argv[1])); F = fix(sc); json.dump(sc, open(sys.argv[2], "w")); json.dump(F, open(sys.argv[3], "w")); print("SF", len(F))
