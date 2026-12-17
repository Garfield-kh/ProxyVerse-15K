"""sizescan.py VERSION KEYLIST OUT.jsonl [NPROC]
Class: a person in the blockout whose on-screen size jumps between frames ("jumps between large and small").
Per person per frame: S = 3D body scale (sum of rigid SMPL bone lengths), z = camera depth of the body (median joint depth),
apparent size a = log S - log z (what the eye sees; pose free), pixel height = vertical extent of projected joints.
Adjacent frames f-1 -> f: da = dlogS + dmove + dcam, where dcam = change of log depth of the f-1 body seen from camera f vs camera f-1
(camera's own motion, NOT a defect), dmove = person moved along depth (as seen from camera f), dlogS = body scale change.
Unexplained u = dlogS + dmove.  Hit frame: body visible both frames (chest in front, >= half joints inside the image) and
 (a) |u| > JUMP (.10, i.e. 10 % size step in 1/15 s), or (b) spike: cumulative U(f) off its +-7 frame median by > SPIKE (.15) and (body depth off its local median by > DZ, or mostly scale).
A depth hit also needs the depth step > DZ (.15 m, + .1 m per missing frame): faster than walking.
A person who appears after a gap (2..15 frames) is compared across the gap ('gap' kind).  Seams: last visible frame of window w vs
first of window w+1 (same id_before), camera motion removed the same way.  Events = hits merged within 15 frames.
Event cause: scale (|dlogS| dominant), depth (|dmove| dominant), idswitch (the object changes at that frame among tracks of one person),
gap, seam.  Also per person: robust spread of log S over the window (scale_sd)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, os, json, numpy as np
from multiprocessing import Pool
FIX = (V2B_HV + "/help9/R8/fix_v38"); RUN = FIX + "/full_v40/run"; RD = FIX + "/refine_v41"
SRC = {"site": [], "roll776": [RD + "/roll776/chain"], "b150": [RD + "/batch150/chain"], "b50": [RD + "/batch50/chain"], "b150all": [RD + "/batch150/chain", RD + "/batch50/chain"]}
JUMP = float(os.environ.get("SZ_JUMP", .10)); SPIKE = float(os.environ.get("SZ_SPIKE", .15)); MERGE = 15; DZ = float(os.environ.get("SZ_DZ", .15))
BONES = [(1, 4), (4, 7), (2, 5), (5, 8), (0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (16, 18), (18, 20), (17, 19), (19, 21)]
def scene_path(ver, w, extra=None):
    if extra is None and ver.startswith("dirs:"): extra = ver[5:].split(",")      # dirs:D1,D2,... first that has WIN/final.json, else full_v40/run
    for d in (extra or SRC[ver]):
        p = d + "/" + w + "/final.json"
        if os.path.exists(p): return p
    return RUN + "/" + w + "/final.json"
def wkey(w):
    k, a, b = w.rsplit("_", 2); return k, int(a)
def isgt(o): return "root from GT" in str(o.get("src", "")) + str(o.get("pose_src", "")) or "GT" in str(o.get("provenance", ""))
def person_ok(o):
    return o.get("kind") == "human" and o.get("poses") and not o.get("wearer") and o.get("is_observer") not in (True, "True") and not isgt(o)
def load(p):
    s = json.load(open(p)); F = s["frames"]; fidx = {int(f["frame"]): i for i, f in enumerate(F)}
    C = np.array([f["c2w"] for f in F], float); K = np.array(F[0]["K"], float); return s, fidx, C, K, s["width"], s["height"]
def proj(J, c, K, W, H):
    p = (J - c[:3, 3]) @ c[:3, :3]; z = p[:, 2]; ok = z > .05; zz = np.maximum(z, 1e-6)
    u = K[0, 0] * p[:, 0] / zz + K[0, 2]; v = K[1, 1] * p[:, 1] / zz + K[1, 2]
    ins = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H); return z, u, v, ok, ins
def bscale(J): return float(sum(np.linalg.norm(J[a] - J[b]) for a, b in BONES))
def zmed(J, c): z = ((J - c[:3, 3]) @ c[:3, :3])[:, 2]; return float(np.median(z))
def persons(s, fidx):
    P = {}
    for o in s["objects"]:
        if not person_ok(o): continue
        pid = str(o.get("id_before") or o["id"]); hid = set(int(x) for x in (o.get("hide_frames") or []))
        for k, v in o["poses"].items():
            f = int(k)
            if v and f in fidx and f not in hid and len(v) >= 22: P.setdefault(pid, {})[f] = (np.array(v, float), o["id"])
    return P
def scan_win(w, path):
    return scan_scene(json.load(open(path)))
def scan_scene(s):
    F = s["frames"]; fidx = {int(f["frame"]): i for i, f in enumerate(F)}
    C = np.array([f["c2w"] for f in F], float); K = np.array(F[0]["K"], float); W, H = s["width"], s["height"]; P = persons(s, fidx); out = []
    for pid, D in P.items():
        fr = sorted(D); rec = {}
        for f in fr:
            J, oid = D[f]; c = C[fidx[f]]; z, u, v, ok, ins = proj(J, c, K, W, H)
            vis = bool(ok[9] and z[9] > .3 and ins.sum() >= 12)
            S = bscale(J); zm = float(np.median(z)); ph = float(v[ok].max() - v[ok].min()) if ok.sum() >= 6 else 0.
            rec[f] = dict(S=S, z=zm, vis=vis, ph=ph, oid=oid, a=np.log(S) - np.log(max(zm, .05)))
        ev = []; U = {}; US = {}; cu = 0.; cs = 0.; prev = None
        for f in fr:
            r = rec[f]
            if prev is not None and r["vis"] and rec[prev]["vis"] and f - prev <= 15:
                Jp = D[prev][0]; Jf = D[f][0]; cp = C[fidx[prev]]; cf = C[fidx[f]]
                zp_p = max(zmed(Jp, cp), .05); zp_f = max(zmed(Jp, cf), .05); zf_f = max(zmed(Jf, cf), .05)
                dcam = -(np.log(zp_f) - np.log(zp_p)); dmove = -(np.log(zf_f) - np.log(zp_f)); dS = np.log(r["S"]) - np.log(rec[prev]["S"])
                uu = dS + dmove; cu += uu; cs += dS; U[f] = cu; US[f] = cs
                kind = None; dz = abs(zf_f - zp_f); n = f - prev
                big = abs(uu) > JUMP and (abs(dS) > JUMP or dz > DZ + .10 * (n - 1))   # walking moves <= ~.1 m per frame: not a defect
                if big: kind = "gap" if n > 1 else "jump"
                if kind:
                    cause = "idswitch" if r["oid"] != rec[prev]["oid"] else ("gap" if kind == "gap" else ("scale" if abs(dS) >= abs(dmove) else "depth"))
                    ev.append(dict(f=f, k=kind, cause=cause, u=round(float(uu), 3), dS=round(float(dS), 3), dmove=round(float(dmove), 3), dcam=round(float(dcam), 3),
                                   z=round(r["z"], 2), ph0=round(rec[prev]["ph"]), ph1=round(r["ph"])))
            elif r["vis"]:
                U[f] = cu; US[f] = cs
            if r["vis"]: prev = f
            elif prev is not None and f - prev > 15: prev = None
        # spikes on cumulative unexplained log-size (out and back)
        uf = sorted(U); ua = np.array([U[f] for f in uf]); usa = np.array([US[f] for f in uf])
        for i, f in enumerate(uf):
            lo, hi = max(0, i - 7), min(len(uf), i + 8)
            if hi - lo < 9: continue
            d = ua[i] - np.median(ua[lo:hi])
            zl = np.array([rec[uf[j]]["z"] for j in range(lo, hi)]); dzm = abs(rec[f]["z"] - float(np.median(zl)))
            if abs(d) > SPIKE and (dzm > DZ or abs(usa[i] - np.median(usa[lo:hi])) > .5 * abs(d)) and not any(abs(e["f"] - f) <= 3 for e in ev):
                dsS = usa[i] - np.median(usa[lo:hi]); oids = set(rec[uf[j]]["oid"] for j in range(lo, hi))
                cz = "idswitch" if len(oids) > 1 else ("scale" if abs(dsS) >= .5 * abs(d) else "depth")
                r = rec[f]; ev.append(dict(f=f, k="spike", cause=cz, u=round(float(d), 3), dS=round(float(dsS), 3), z=round(r["z"], 2), ph1=round(r["ph"])))
        ev.sort(key=lambda e: e["f"]); evm = []
        for e in ev:
            if evm and e["f"] - evm[-1][-1]["f"] <= MERGE: evm[-1].append(e)
            else: evm.append([e])
        vf = [f for f in fr if rec[f]["vis"]]; lS = np.log([rec[f]["S"] for f in vf]) if vf else np.zeros(0)
        sd = float(1.4826 * np.median(np.abs(lS - np.median(lS)))) if len(lS) > 5 else 0.
        rng = float(np.percentile(lS, 95) - np.percentile(lS, 5)) if len(lS) > 5 else 0.
        first = next((f for f in fr if rec[f]["vis"]), None); last = next((f for f in fr[::-1] if rec[f]["vis"]), None)
        edge = {}
        for nm, f in (("first", first), ("last", last)):
            if f is not None:
                J = D[f][0]; edge[nm] = dict(f=f, S=round(rec[f]["S"], 4), c=[round(x, 4) for x in J.mean(0)], a=round(float(rec[f]["a"]), 4))
        out.append(dict(pid=pid, nvis=len(vf), nfr=len(fr), Smed=round(float(np.exp(np.median(lS))), 4) if len(lS) else None, scale_sd=round(sd, 4),
                        scale_rng=round(rng, 4), events=[dict(f0=g[0]["f"], f1=g[-1]["f"], n=len(g), umax=max(abs(e["u"]) for e in g),
                        causes=sorted(set(e["cause"] for e in g)), hits=g[:6]) for g in evm], edge=edge,
                        oids=sorted(set(rec[f]["oid"] for f in fr))))
    return out
def seams(key, wins, rows, paths):
    """same person across adjacent windows: unexplained size step from last visible frame of w to first of w+1"""
    res = []; ws = sorted(wins, key=lambda w: wkey(w)[1])
    for w0, w1 in zip(ws, ws[1:]):
        if wkey(w1)[1] - wkey(w0)[1] != 24: continue
        A = {p["pid"]: p for p in rows.get(w0, [])}; B = {p["pid"]: p for p in rows.get(w1, [])}
        for pid in set(A) & set(B):
            ea = A[pid]["edge"].get("last"); eb = B[pid]["edge"].get("first")
            if not ea or not eb or ea["f"] < 350 or eb["f"] > 9: continue
            s1, fi1, C1, K1, W1, H1 = load(paths[w1]); c1 = C1[fi1[eb["f"]]]
            s0, fi0, C0, K0, W0, H0 = load(paths[w0]); c0 = C0[fi0[ea["f"]]]
            ca = np.array(ea["c"]); cb = np.array(eb["c"])
            za0 = (ca - c0[:3, 3]) @ c0[:3, 2]; za1 = (ca - c1[:3, 3]) @ c1[:3, 2]; zb1 = (cb - c1[:3, 3]) @ c1[:3, 2]
            if za0 < .3 or za1 < .3 or zb1 < .3: continue
            u = np.log(eb["S"] / ea["S"]) - (np.log(zb1) - np.log(za1))
            res.append(dict(w0=w0, w1=w1, pid=pid, u=round(float(u), 3), dS=round(float(np.log(eb["S"] / ea["S"])), 3), dpos=round(float(np.linalg.norm(cb - ca)), 3)))
    return res
def do_key(arg):
    ver, key, wins, extra = arg; rows = {}; paths = {}; err = []
    for w in wins:
        p = scene_path(ver, w, extra); paths[w] = p
        try: rows[w] = scan_win(w, p)
        except Exception as e: err.append([w, repr(e)[:200]])
    try: sm = seams(key, wins, rows, paths)
    except Exception as e: sm = []; err.append(["seam", repr(e)[:200]])
    return dict(key=key, ver=ver, wins={w: dict(src=paths[w].replace(FIX + "/", ""), persons=rows.get(w)) for w in wins}, seams=sm, err=err)
if __name__ == "__main__":
    ver, kl, outp = sys.argv[1:4]; npr = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    extra = None
    if ver.startswith("dir:"): extra = [ver[4:]]
    if ver.startswith("fix:"): extra = [ver[4:]] + SRC["roll776"]
    if ver.startswith("dirs:"): extra = ver[5:].split(",")
    keys = [l.split()[0] for l in open(kl) if l.strip()]
    jobs = []
    for k in keys:
        wf = RD + "/roll776/wins/" + k + ".txt"
        if not os.path.exists(wf): wf = RD + "/wins810/" + k + ".txt"
        wins = [l.strip() for l in open(wf) if l.strip()]; jobs.append((ver if not extra else "site", k, wins, extra))
    with Pool(npr) as pool, open(outp, "w") as fo:
        for r in pool.imap_unordered(do_key, jobs):
            fo.write(json.dumps(r) + "\n"); fo.flush()
