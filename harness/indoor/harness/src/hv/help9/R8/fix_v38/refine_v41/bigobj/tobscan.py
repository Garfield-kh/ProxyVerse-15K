"""tobscan.py (bigobj v2): physical-size rule for repair-layer table items (tabobj4 tob_*) + unchanged detached-hand rule.
Read-only on scenes; writes OUTDIR/<KEY>.jsonl with per-window ops.
Base scene = tvghost/fix/<w>/final.json for the 7 recordings whose site film is tvghost/trial/film3, else tvscan.scene_of (what the site film was rendered from).
Per tob item (z up, bottom kept on its current height):
  1) size limit by category (metres): cup/bottle/vase/tissue/can/mug/glass h<=0.30 w<=0.15; bowl h<=.15 w<=.30; plate h<=.05 w<=.32;
     book h<=.10 w<=.35; laptop h<=.30 w<=.40; small_item h<=.20 w<=.25;
     box/bag/backpack/other: relative to the support top part (L = long side, S = short side):
        w <= min(clip(0.25 L, 0.20, 0.45), max(0.15, 0.6 S)),  h <= clip(0.20 L, 0.15, 0.35)   (w = largest horizontal side)
     over the limit -> uniform shrink to the limit (one factor, keeps shape), bottom fixed.
  2) after shrink, delete when
     occl : in front of a person (object nearest depth + 0.1 < person nearest depth) and box overlap >= OCC_P of the person box, on >= OCC_N sampled frames
     float: bottom not on the support (no support part under the item centre within 0.05 m in xy, or |bottom - part top| > 0.05 m, or support gone)
     near : distance to camera < 0.4 m and box covers >= 8% of the 640x480 view on >= NEAR_N sampled frames
  Sampled frames = every 3rd frame, item not hidden. Visible effect of an op = max over frames of (view fraction before - after) (delete: before).
  A window is changed only when some op has visible effect >= VIS (0.3% of view); then all ops of that window are applied.
Hands (rule unchanged, handscan.scan): grip frames newly drawn by the hand step and detached from the forearm, grip with >= 3 such frames -> hide those frames.
usage: tobscan.py OUTDIR KEY [KEY ...]"""
import os, sys, json, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bigscan as B, handscan as HS, tvscan
TV7 = {"nym_Loc11_mqwkz4c", "nym_Loc11_mw08jlh", "nym_Loc19_mbs6pug", "nym_Loc20_m6luckz", "nym_Loc31_mmhhxmg", "nym_Loc39_mwhrohp", "nym_Loc49_mpprpjw"}
OCC_P, OCC_N, NEAR_N, VIS = float(os.environ.get("OCC_P", .3)), int(os.environ.get("OCC_N", 3)), int(os.environ.get("NEAR_N", 1)), float(os.environ.get("VIS", .003))
CUP = ("cup", "bottle", "vase", "tissue", "roll", "can", "mug", "glass", "jar")
FIX = dict(bowl=(.15, .30), plate=(.05, .32), book=(.10, .35), laptop=(.30, .40), small_item=(.20, .25))
TIGHT = os.environ.get("LIMS") == "tight"   # round 3: tighter limits (cup-like .25/.12, bowl .12/.25, plate .04/.28, book .06/.30, laptop .25/.36, small .15/.20; boxes 0.2L/0.15L, 0.5S)
if TIGHT: FIX = dict(bowl=(.12, .25), plate=(.04, .28), book=(.06, .30), laptop=(.25, .36), small_item=(.15, .20))
def base_scene(K, w):
    p = os.path.join(B.TV, "fix", w, "final.json")
    if K in TV7 and os.path.exists(p): return p, "tvghost"
    return tvscan.scene_of(K, w)
def sparts(o):
    return [x for x in (o.get("parts") or o.get("boxes") or []) if x.get("frame", -1) in (-1, None)] or (o.get("boxes") or [])[:1]
def support(o, Ob):
    m = re.search(r" on (\S+)", o.get("evidence", "")); sid = m.group(1) if m else None
    b = o["boxes"][0]; c = np.array(b["center"]); bot = c[2] - b["size"][2] / 2
    sp = Ob.get(sid)
    if sp is None or not sp.get("boxes"): return sid, None, None, "support gone"
    best = None
    for x in sparts(sp):
        R = np.array(x["R"]); l = R.T @ (c - np.array(x["center"])); s = np.array(x["size"]) / 2
        if abs(l[0]) <= s[0] + .05 and abs(l[1]) <= s[1] + .05:
            top = x["center"][2] + x["size"][2] / 2; g = bot - top
            if best is None or abs(g) < abs(best[0]): best = (g, x)
    if best is None: return sid, None, None, "off support"
    x = best[1]; L, S = max(x["size"][:2]), min(x["size"][:2])
    return sid, (L, S), round(float(best[0]), 3), ("gap %.2f" % best[0]) if abs(best[0]) > .05 else None
def limits(cat, LS):
    c = str(cat).lower()
    if any(k in c for k in CUP): return (.25, .12) if TIGHT else (.30, .15)
    if c in FIX: return FIX[c]
    L, S = LS if LS else (1.0, 0.6)
    if TIGHT: return float(np.clip(.15 * L, .12, .30)), float(min(np.clip(.20 * L, .15, .40), max(.12, .5 * S)))
    return float(np.clip(.20 * L, .15, .35)), float(min(np.clip(.25 * L, .20, .45), max(.15, .6 * S)))
def box_pts(b):
    return B.corners(b)
def scan(s):
    Ob = {o["id"]: o for o in s["objects"]}; F = {f["frame"]: f for f in s["frames"]}; frs = sorted(F)[::3]
    ppl = [o for o in s["objects"] if "poses" in o and o.get("category") == "person"]
    ops = []
    for o in s["objects"]:
        if not o.get("tob") or not o.get("boxes"): continue
        b = o["boxes"][0]; sz = np.array(b["size"], float); h, w = sz[2], sz[:2].max()
        sid, LS, gap, flo = support(o, Ob); hl, wl = limits(o.get("category"), LS)
        f = min(1.0, hl / h, wl / w)
        nb = dict(b); nb["size"] = list(sz * f); nb["center"] = list(np.array(b["center"]) - [0, 0, (h - h * f) / 2])
        P0, P1 = box_pts(b), box_pts(nb)
        occ = near = 0; oc = {.2: 0, .3: 0, .5: 0}; vis_sh = vis_del = 0.0; fmax1 = 0.0; dmin = 99.
        for fr in frs:
            if B.hidden(o, fr): continue
            r0 = B.proj(F[fr], P0); r1 = B.proj(F[fr], P1)
            a0 = B.area(r0[0]) / 307200 if r0 else 0.; a1 = B.area(r1[0]) / 307200 if r1 else 0.
            vis_del = max(vis_del, a0); vis_sh = max(vis_sh, a0 - a1)
            if not r1: continue
            bb, d, zmin = r1; fmax1 = max(fmax1, a1); dmin = min(dmin, d)
            if d < .4 and a1 >= .08: near += 1
            for p in ppl:
                q = p["poses"].get(str(fr))
                if q is None or B.hidden(p, fr): continue
                rp = B.proj(F[fr], np.array(q))
                if rp is None: continue
                if rp[2] > zmin + .1:
                    ir = B.inter(bb, rp[0]) / max(B.area(rp[0]), 1)
                    hit = [t for t in oc if ir >= t]
                    if hit: occ_f = max(hit); break
            else: occ_f = None
            if ppl and occ_f:
                for t in oc:
                    if occ_f >= t: oc[t] += 1
        occ = oc[OCC_P] if OCC_P in oc else oc[.3]
        why = []
        if occ >= OCC_N: why.append("occl%d" % occ)
        if flo: why.append("float:" + flo)
        if near >= NEAR_N: why.append("near%d" % near)
        rec = dict(id=o["id"], cat=o.get("category"), size=[round(x, 3) for x in sz], lim=[round(hl, 3), round(wl, 3)], scale=round(f, 3),
                   support=sid, gap=gap, oc20=oc[.2], oc30=oc[.3], oc50=oc[.5], near=near, flo=flo, vis_del=round(vis_del, 4), vis_sh=round(vis_sh, 4), fmax1=round(fmax1, 4), dmin=round(dmin, 3))
        if why: rec.update(op="del", why=why, vis=round(vis_del, 4)); ops.append(rec)
        elif f < .999: rec.update(op="shrink", vis=round(vis_sh, 4)); ops.append(rec)
        else: rec.update(op="none", vis=0.0); ops.append(rec)
        rec.update(new_size=[round(x, 4) for x in nb["size"]], new_center=[float(x) for x in nb["center"]])
    return ops
if __name__ == "__main__":
    od = sys.argv[1]; os.makedirs(od, exist_ok=True); H = B.H
    for K in sys.argv[2:]:
        o = os.path.join(od, K + ".jsonl")
        if os.path.exists(o): continue
        L = []
        for w in open(os.path.join(tvscan.RD, "wins810", K + ".txt")).read().split():
            p, src = base_scene(K, w); b0 = os.path.join(H, "e42w/n6f", w, "scene.json")
            try:
                s = json.load(open(p)); ops = scan(s)
                hands = HS.scan(json.load(open(b0)), s) if os.path.exists(b0) else []
                L.append(dict(win=w, src=src, scene=p, ops=ops, hands=[x for x in hands if x["hit"] >= 3]))
            except Exception as e: L.append(dict(win=w, src=src, err=repr(e)[:200]))
        open(o + ".tmp", "w").write("".join(json.dumps(x, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else float(v)) + "\n" for x in L)); os.rename(o + ".tmp", o)
