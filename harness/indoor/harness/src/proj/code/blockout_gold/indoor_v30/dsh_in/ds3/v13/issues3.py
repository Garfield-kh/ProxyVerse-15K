#!/usr/bin/env python3
"""issues3.py KEY SCENE OUT.md [--gpu G] [--t1 S] [--novote]: detector report for the DeepSeek session.
 furn_state (rays, occlusion = unknown) + qwen votes on an outlined photo (3 frames, 2 agreeing votes count) -> what is missing / gone / moved / false structure."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_CONDA = _v2b_os.environ["V2B_CONDA"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
import sys, os, json, glob, re, subprocess, base64, urllib.request, argparse, concurrent.futures as cf
import numpy as np, cv2
HERE = (V2B_PROJ + "/code/blockout_gold/indoor_v30/dsh_in/ds3"); sys.path.insert(0, HERE); sys.path.insert(0, (V2B_PROJ + "/code/blockout_gold/indoor_v30/dsh_in/ds3/v13")); import dsfwd   # v13: qwen closed, photo votes go to deepseek-flash vision via forwarder
P = (V2B_PROJ); T = f"{P}/data/indoor_v30/dsh_in"; GOLD = f"{P}/data/indoor_v30/gold"; QWEN = os.environ.get("DD_QWEN", (V2B_QWEN_BASE + "/v1")); PY = (V2B_CONDA + "/envs/main/bin/python")
ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--gpu", default=""); ap.add_argument("--t1", type=float, default=1e9); ap.add_argument("--novote", action="store_true"); ap.add_argument("--maxv", type=int, default=30)
a = ap.parse_args(); key = a.key; pk = f"{GOLD}/_pkgs/{key}"; Sh = f"{T}/cands/ds3/examples/{key}/same_home"
pool = ",".join(sorted(glob.glob(f"{Sh}/*.json")) and [f for f in sorted(glob.glob(f"{Sh}/*.json")) if not re.search("removed_by_post", f)])
js = a.out + ".fs.json"; env = dict(os.environ, PYTHONNOUSERSITE="1", NUMPY_MADVISE_HUGEPAGE="0", OMP_NUM_THREADS="4")
if a.gpu != "": env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
r = subprocess.run([PY, f"{HERE}/furn_state.py", key, a.scene, "--pool", pool, "--out", js, "--t1", str(a.t1)], env=env, capture_output=True, text=True, timeout=600)
if r.returncode: print("furn_state failed", r.stderr[-400:]); sys.exit(1)
R = json.load(open(js))["rows"]; sc = json.load(open(a.scene)); byid = {str(o.get("id")): o for o in sc["objects"]}
for x in R:
    x["srcname"] = x["src"]
import importlib.util
def boxes_of(o):
    out = []
    for b in o.get("boxes") or []:
        if "center" in b and "size" in b: out.append((np.asarray(b["center"], float), np.abs(np.asarray(b["size"], float)) / 2, np.asarray(b.get("R") or np.eye(3), float)))
    return out
cam = json.load(open(f"{pk}/materials/cameras.json")); FR = [f for f in cam["frames"] if f.get("t", 0) <= a.t1]
pos = np.array([np.asarray(f["c2w"])[:3, 3] for f in FR])
def views(c, size, n=3):
    """frames where the object is in view, same storey, sensor depth not blocking; spread in time"""
    s = np.asarray(size, float); co = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * s + np.asarray(c, float); cand = []
    dist = np.linalg.norm(pos - np.asarray(c), axis=1); ok = np.nonzero((dist < 5.5) & (dist > .6) & (pos[:, 2] - c[2] < 2.4) & (pos[:, 2] - c[2] > -1.2))[0]
    for i in ok:
        f = FR[i]; K = np.asarray(f["K"]); w = np.linalg.inv(np.asarray(f["c2w"])); X = co @ w[:3, :3].T + w[:3, 3]
        if (X[:, 2] < .2).any(): continue
        u = X[:, 0] / X[:, 2] * K[0, 0] + K[0, 2]; v = X[:, 1] / X[:, 2] * K[1, 1] + K[1, 2]; x0, x1, y0, y1 = u.min(), u.max(), v.min(), v.max()
        ix0, ix1, iy0, iy1 = max(x0, 0), min(x1, 639), max(y0, 0), min(y1, 479)
        if ix1 - ix0 < 25 or iy1 - iy0 < 25: continue
        vis = (ix1 - ix0) * (iy1 - iy0) / max((x1 - x0) * (y1 - y0), 1)
        if vis < .55: continue
        dp = f"{pk}/materials/sensor_depth/{int(f['frame']):05d}.png"; blk = 0
        if os.path.exists(dp):
            d = cv2.imread(dp, -1)[int(iy0):int(iy1), int(ix0):int(ix1)].astype(np.float32) / 1000; m = d > 0
            if m.sum() > 20: blk = float((d[m] < X[:, 2].min() - .25).mean())
        if blk > .35: continue
        cand.append((min((ix1 - ix0) * (iy1 - iy0) / 3e5, 1) * vis - blk, int(f["frame"]), (int(ix0), int(iy0), int(ix1), int(iy1)), f.get("t", 0)))
    cand.sort(reverse=True); out = []
    for c_ in cand:
        if all(abs(c_[1] - o[1]) >= 6 for o in out): out.append(c_)
        if len(out) >= n: break
    return out
def ask(frame, box, cat):
    im = cv2.imread(f"{pk}/materials/frames_all/{frame:05d}.jpg")
    if im is None: return "unclear", ""
    x0, y0, x1, y1 = box; cv2.rectangle(im, (x0, y0), (x1, y1), (0, 255, 0), 2); ok, buf = cv2.imencode(".jpg", im, [1, 85])
    q = (f"Look at the green rectangle. Is a {str(cat).replace('_', ' ')} (furniture or fixture) really standing inside it in this photo? Ignore hands, arms and a phone held by the camera wearer. "
         'Answer with JSON only: {"answer":"yes"|"no"|"unclear","seen":"what is mainly inside, 1-3 words"}')
    body = dict(model="qwen3.8", temperature=0, max_tokens=80, chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())), dict(type="text", text=q)])])
    for _ in range(2):
        try:
            t = dsfwd.post(body, 120, "eye")["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", t, re.S); j = json.loads(m.group(0)); return str(j.get("answer", "unclear")).lower(), str(j.get("seen", ""))[:30]
        except Exception: pass
    return "unclear", ""
def vote(x):
    v = views(x["c"], x["size"]); res = [(f[3], *ask(f[1], f[2], x["cat"])) for f in v]
    y = sum(r[1] == "yes" for r in res); n = sum(r[1] == "no" for r in res)
    x["vote"] = "yes" if y >= 2 else "no" if n >= 2 else "unsure"; x["votes"] = f"yes{y}/no{n}/of{len(res)}"; x["seen"] = sorted({r[2] for r in res if r[2]})[:3]; x["at_s"] = [round(r[0]) for r in res]; return x
sc_f = [x for x in R if x["src"] == "scene" and not x["struct"]]; ca = [x for x in R if x["src"] != "scene"]; st = [x for x in R if x["struct"]]
gone = [x for x in sc_f if x["verdict"] == "absent"]; odd = [x for x in sc_f if x["verdict"] == "mixed" and x["thru"] >= 100]
new = sorted([x for x in ca if x["verdict"] in ("present", "mixed") and (x.get("new") or 0) >= 60 and x["ratio"] <= .6], key=lambda x: -(x.get("new") or 0)); pick = []
for x in new:
    if not any(np.linalg.norm(np.array(x["c"]) - np.array(y["c"])) < .7 for y in pick): pick.append(x)
pick = pick[:a.maxv]; wrong = sorted([x for x in st if x["thru"] >= 300 and x["n_thru_f"] >= 5 and x["ratio"] >= .3], key=lambda x: -x["thru"])[:10]
# fit: best xy shift of doubtful pieces against the recording's points
fitl = gone + odd + wrong
if fitl:
    json.dump([x["id"] for x in fitl], open(a.out + ".ids", "w"))
    r = subprocess.run([PY, f"{HERE}/furn_fit.py", key, a.scene, a.out + ".ids", a.out + ".fit.json"], env=env, capture_output=True, text=True, timeout=300)
    if r.returncode == 0:
        F = json.load(open(a.out + ".fit.json"))
        for x in fitl:
            q = F.get(str(x["id"]))
            if q and (abs(q["dx"]) + abs(q["dy"])) >= .08 and q["gain"] > .25: x["fit"] = q
if not a.novote:
    with cf.ThreadPoolExecutor(6) as ex: list(ex.map(vote, gone + odd + pick))
L = [f"# ISSUES for {key} (detectors; rays = this recording's sensor points, occluded or unseen is NOT evidence of absence; votes = qwen on an outlined photo, 2 agreeing count)", ""]
n_ok = sum(x["verdict"] == "present" for x in sc_f); n_unk = sum(x["verdict"] == "unknown" for x in sc_f)
L.append(f"Scene furniture: {n_ok} confirmed by rays, {n_unk} never seen in this recording (leave them alone), {len(gone)} gone, {len(odd)} doubtful.")
def ft(x): return f" FIT: --move {x['id']} {x['fit']['dx']} {x['fit']['dy']} (points on surface {x['fit']['s0']}->{x['fit']['s1']})" if "fit" in x else ""
def ln(x, extra=""): return f"- {x['id']} ({x['cat']}) c={x['c']} size={x['size']} rays hit {x['hit']} / behind {x['thru']}{extra}{ft(x)}" + (f" vote {x.get('vote')} {x.get('votes')} seen {x.get('seen')} at {x.get('at_s')} s" if "vote" in x else "")
if gone: L += ["", "## GONE: rays pass through it. Check the vote; if confirmed delete (or move, if a candidate of the same kind below is present)."] + [ln(x) for x in gone]
if odd: L += ["", "## DOUBTFUL: partly seen through (wrong place, too big, or moved during the recording). t_thru tells when."] + [ln(x, f" t_thru={x['t_thru']}") for x in odd]
if pick: L += ["", "## MISSING HERE: candidates from other gold scenes of this home, this recording's rays land on them and nothing in the scene explains those rays. Add with furn_edit.py --add SRC:ID when vote is yes."] + [f"- {x['src']}:{x['id']} ({x['cat']}) c={x['c']} size={x['size']} unexplained rays {x.get('new')} behind {x['thru']} {x['verdict']}" + (f" vote {x.get('vote')} {x.get('votes')} seen {x.get('seen')} at {x.get('at_s')} s" if "vote" in x else "") for x in pick]
if wrong: L += ["", "## FALSE STRUCTURE?: rays pass through this wall / floor / ceiling piece (door left open, wrong piece, or a real opening)."] + [f"- {x['id']} ({x['cat']}) c={x['c']} size={x['size']} rays behind {x['thru']} in {x['n_thru_f']} frames t={x['t_thru']}{ft(x)}" for x in wrong]
open(a.out, "w").write("\n".join(L) + "\n"); json.dump(dict(gone=gone, odd=odd, missing=pick, wrong=wrong, n_ok=n_ok, n_unk=n_unk), open(a.out + ".json", "w"), ensure_ascii=False)
print(key, "ok", n_ok, "unk", n_unk, "gone", len(gone), "odd", len(odd), "missing", len(pick), "wrong", len(wrong))
