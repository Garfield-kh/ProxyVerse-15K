"""runfix.py VER SCAN.jsonl WINLIST OUTDIR [NPROC] : run sizefix on the listed windows (scene source as sizescan VER), S* per person per recording
from SCAN.jsonl (median of per-window medians weighted by visible frames).  Writes OUTDIR/WIN/final.json only when changed, OUTDIR/WIN/log.json always;
OUTDIR/summary.jsonl one line per window."""
import sys, os, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sizescan as SZ, sizefix as FX
def wmed(v, w):
    o = np.argsort(v); v = np.array(v)[o]; w = np.array(w, float)[o]; c = np.cumsum(w); return float(v[np.searchsorted(c, c[-1] / 2)])
def sref(scan):
    R = {}
    for l in open(scan):
        r = json.loads(l); P = {}
        for w, d in r["wins"].items():
            for p in d["persons"] or []:
                if p["Smed"] and p["nvis"] >= 5: P.setdefault(p["pid"], []).append((p["Smed"], p["nvis"]))
        R[r["key"]] = {pid: wmed([a for a, b in v], [b for a, b in v]) for pid, v in P.items()}
    return R
def one(a):
    ver, w, out, sr = a; k = w.rsplit("_", 2)[0]; src = SZ.scene_path(ver, w); os.makedirs(out + "/" + w, exist_ok=True)
    rf = out + "/" + w + "/sref.json"; json.dump(sr.get(k, {}), open(rf, "w"))
    try:
        lg = FX.main(src, out + "/" + w + "/final.json", out + "/" + w + "/log.json", rf)
        segs = [g for p in lg["persons"] for g in p["segs"]]
        return dict(w=w, src=src, changed=lg["changed"], nseg=len(segs), ok=sum(1 for g in segs if g.get("ok")),
                    fails={x: sum(1 for g in segs if x in g["fail"]) for x in set(x for g in segs for x in g["fail"])})
    except Exception as e:
        return dict(w=w, src=src, err=repr(e)[:300])
if __name__ == "__main__":
    ver, scan, wl, out = sys.argv[1:5]; npr = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    SR = sref(scan); wins = [l.split()[-1] for l in open(wl) if l.strip()]; os.makedirs(out, exist_ok=True)
    with Pool(npr) as pool, open(out + "/summary.jsonl", "a") as fo:
        for r in pool.imap_unordered(one, [(ver, w, out, SR) for w in wins]):
            fo.write(json.dumps(r) + "\n"); fo.flush()
