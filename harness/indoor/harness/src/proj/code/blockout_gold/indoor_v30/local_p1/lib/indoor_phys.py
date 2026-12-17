"""indoor_phys.py (R8 night films): zero-token indoor physics check on e42w/n6f/WIN/scene.json (static layout + people).
Classes: A furniture-furniture interpenetration (oriented parts, sampled points; resting pairs excluded, see resting()), B furniture into wall, C floor furniture floating,
D furniture sunk into floor (floor polygon at the object's own storey, floor_level()), E person floating / inside non-seat furniture (humpen.hum_s).
  python indoor_phys.py OUT.tsv KEY [KEY ...]     (windows from R8/night/wins/KEY.txt)
  python indoor_phys.py --pencat OUT.tsv KEY ...   (per window, which furniture category each person penetrates)"""
import json, sys, os, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import humpen
N = os.environ["V2B_HV"] + "/help9/R8/night"; F = os.environ["V2B_HV"] + "/e42w/n6f"
SOLID = re.compile(r"^(sofa|couch|chair|armchair|table|desk|bed|cabinet|shelf|bookshelf|dresser|nightstand|stool|ottoman|bench|seat|counter|countertop|refrigerator|fridge|toilet|bathtub|sink|stove|oven|appliance|fireplace|radiator|display|tv|television|piano|washer|dryer|wardrobe)$")
FLOORSTAND = re.compile(r"^(sofa|couch|chair|armchair|table|desk|bed|dresser|nightstand|stool|ottoman|bench|seat|refrigerator|fridge|toilet|bathtub|wardrobe|piano|washer|dryer)$")
EMBED = re.compile(r"^(sink|stove|oven|appliance|countertop|dishwasher|washer|dryer|refrigerator|fridge|radiator)$")   # built into counters/cabinets by design
HOST = re.compile(r"^(counter|countertop|cabinet|shelf)$")
G = np.stack(np.meshgrid(*[np.linspace(-0.4, 0.4, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
cat = lambda o: str(o.get("category", "")).split("__")[0].strip().lower()
def parts(o):
    out = []
    for p in (o.get("parts") or o.get("boxes") or []):
        if not isinstance(p, dict) or "center" not in p or p.get("frame", -1) not in (-1, None): continue
        out.append((np.asarray(p["center"], float), np.asarray(p.get("R", np.eye(3)), float), np.asarray(p["size"], float)))
    return out
def inside(Q, ps):
    m = np.zeros(len(Q), bool)
    for c, R, s in ps: m |= np.all(np.abs((Q - c) @ R) < s / 2, 1)
    return m
def pts(ps):
    return np.concatenate([c + (G * s) @ R.T for c, R, s in ps]) if ps else np.zeros((0, 3))
def zrange(ps):
    return min((c - np.abs(R) @ (s / 2))[2] for c, R, s in ps), max((c + np.abs(R) @ (s / 2))[2] for c, R, s in ps)
SUP_TOL = 0.06
def resting(pa, pb, Pa, Pb):
    """physfix2: support relation, not interpenetration. The object whose bottom is higher is 'upper'; if every sample point of the
    overlap (both directions) lies within SUP_TOL (6 cm) above the upper object's bottom, the upper one rests on the lower one
    (TV on its cabinet, box on a shelf board) -> not class A."""
    ba, bb = zrange(pa)[0], zrange(pb)[0]; up = ba if ba >= bb else bb
    Z = np.concatenate([Pa[inside(Pa, pb)][:, 2], Pb[inside(Pb, pa)][:, 2]])
    return len(Z) > 0 and float(Z.max()) <= up + SUP_TOL
def _pip(poly, x, y, tol=0.3):
    """point in polygon (xy), or within tol metres of its boundary"""
    q = np.asarray(poly, float)[:, :2]; n = len(q); ins = False
    for i in range(n):
        x1, y1 = q[i]; x2, y2 = q[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1): ins = not ins
    if ins: return True
    a = q; b = np.roll(q, -1, 0); ab = b - a; t = np.clip(((np.array([x, y]) - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return float(np.min(np.linalg.norm(a + ab * t[:, None] - [x, y], axis=1))) <= tol
def floor_level(floors, xy, lo):
    """physfix2: floor under the object at its own storey: floor polygons containing xy (30 cm tolerance) with level <= bottom + .5,
    highest one. None if no polygon there, or the best one is > 1.5 m under the bottom (other storey without a floor polygon)."""
    zs = [z for poly, z in floors if z <= lo + 0.5 and _pip(poly, xy[0], xy[1])]
    if not zs: return None
    z = max(zs); return z if lo - z <= 1.5 else None
def scan(path):
    s = json.load(open(path)); O = [o for o in s["objects"] if o.get("kind") == "static"]
    floors = [(np.asarray(o["poly"], float), float(np.asarray(o["poly"], float)[:, 2].mean())) for o in s["objects"] if cat(o) == "floor" and "poly" in o]
    sol = [(o["id"], cat(o), parts(o)) for o in O if SOLID.match(cat(o))]; sol = [x for x in sol if x[2]]
    walls = [p for o in O if cat(o) == "wall" for p in parts(o)]
    A, B, C, D = [], [], [], []
    P = {i: pts(ps) for i, _, ps in sol}
    for a in range(len(sol)):
        ia, ca, pa = sol[a]
        for b in range(a + 1, len(sol)):
            ib, cb, pb = sol[b]
            if (EMBED.match(ca) and HOST.match(cb)) or (EMBED.match(cb) and HOST.match(ca)): continue
            fa, fb = inside(P[ia], pb).mean(), inside(P[ib], pa).mean()
            f = max(fa, fb)
            if f > 0.25 and not resting(pa, pb, P[ia], P[ib]): A.append((ia, ib, round(float(f), 2)))
        if walls and ca not in ("radiator", "shelf", "cabinet", "display", "tv", "television"):
            f = inside(P[ia], walls).mean()
            if f > 0.3: B.append((ia, round(float(f), 2)))
        if floors and FLOORSTAND.match(ca):
            lo = min((c - np.abs(R) @ (s / 2))[2] for c, R, s in pa)
            floor = floor_level(floors, np.mean([c for c, _, _ in pa], 0), lo)
            if floor is None: continue
            if lo < floor - 0.08: D.append((ia, round(lo - floor, 2)))
            elif lo > floor + 0.12:
                xy = np.mean([c for c, _, _ in pa], 0)
                sup = any(abs((c + np.abs(R) @ (s / 2))[2] - lo) < 0.12 and np.all(np.abs(((np.r_[xy[:2], c[2]]) - c) @ R)[:2] < s[:2] / 2)
                          for j, (jb, cj, pj) in enumerate(sol) if jb != ia for c, R, s in pj)
                if not sup: C.append((ia, round(lo - floor, 2)))
    h = humpen.hum_s(s)
    return A, B, C, D, h
# ---- physfix: which furniture category each person penetrates (same oriented test as humpen.hum_s, but per object) ----
SEATRE = re.compile(r"seat|sofa|chair|stool|bench|bed|couch|armchair", re.I)
def pen_detail(s):
    """per person-frame hits: list of (human_id, frame, category, obj_id, frac of the person's 80 % core grid inside the object's oriented parts).
    Same rule as humpen.hum_s (non-seat static, object AABB volume <= 8 m3, AABB overlap > 20 % of core box, oriented frac > 0.2)."""
    st = []
    for x in s["objects"]:
        if x.get("kind") != "static" or SEATRE.search(str(x.get("category", "")) + " " + str(x.get("id", ""))): continue
        ps = [p for p in (x.get("parts") or x.get("boxes") or []) if isinstance(p, dict) and "center" in p and "size" in p]
        if not ps: continue
        try: Pc = np.concatenate([humpen.corners(p) for p in ps])
        except Exception: continue
        lo, hi = Pc.min(0), Pc.max(0)
        if np.prod(hi - lo) > 8: continue
        st.append((x["id"], cat(x), lo, hi, [(np.asarray(p["center"], float), np.asarray(p.get("R", np.eye(3)), float), np.asarray(p["size"], float) / 2) for p in ps]))
    out = []
    for h in s["objects"]:
        if h.get("kind") != "human": continue
        for b in h.get("boxes", []):
            c = np.asarray(b["center"], float); sz = np.asarray(b["size"], float)
            lo = c - sz * 0.4; hi = c + sz * 0.4; vh = np.prod(hi - lo); Q = c + G * sz
            best = None
            for oid, oc, a, bb, obb in st:
                ov = np.minimum(hi, bb) - np.maximum(lo, a)
                if not (np.all(ov > 0) and np.prod(ov) > 0.2 * vh): continue
                m = np.zeros(len(Q), bool)
                for pc, R, hs in obb: m |= np.all(np.abs((Q - pc) @ R) < hs, 1)
                f = float(m.mean())
                if f > 0.2 and (best is None or f > best[4]): best = (h["id"], b.get("frame"), oc, oid, round(f, 2))
            if best: out.append(best)
    return out
def pencat_main(out_path, keys):
    out = open(out_path, "a")
    for K in keys:
        for w in open(f"{N}/wins/{K}.txt").read().split():
            p = f"{F}/{w}/scene.json"
            if not os.path.exists(p): continue
            try: d = pen_detail(json.load(open(p)))
            except Exception as e: out.write(f"{K}\t{w}\tERR\t{str(e)[:80]}\n"); continue
            cc = {}
            for hid, fr, oc, oid, f in d: cc.setdefault(oc, [0, set(), set()]); cc[oc][0] += 1; cc[oc][1].add(oid); cc[oc][2].add(hid)
            out.write("\t".join([K, w, str(len(d)), json.dumps({k: [v[0], sorted(v[1])[:4], sorted(v[2])] for k, v in cc.items()}, ensure_ascii=False)]) + "\n"); out.flush()

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--pencat":   # python indoor_phys.py --pencat OUT.tsv KEY ...
    pencat_main(sys.argv[2], sys.argv[3:]); sys.exit(0)
if __name__ == "__main__":
    out = open(sys.argv[1], "a")
    for K in sys.argv[2:]:
        for w in open(f"{N}/wins/{K}.txt").read().split():
            p = f"{F}/{w}/scene.json"
            if not os.path.exists(p): continue
            try: A, B, C, D, h = scan(p)
            except Exception as e: out.write(f"{K}\t{w}\tERR\t{str(e)[:80]}\n"); continue
            out.write("\t".join([K, w, str(len(A)), str(len(B)), str(len(C)), str(len(D)), str(h["person_frames"]), str(h["floating"]), str(h["penetrating"]),
                                 json.dumps(dict(A=A[:8], B=B[:8], C=C[:8], D=D[:8]), ensure_ascii=False)]) + "\n"); out.flush()
