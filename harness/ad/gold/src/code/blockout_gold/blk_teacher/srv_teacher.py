#!/usr/bin/env python
"""teacher mode tool server: one process serves the 3 scenes of one dataset session (same JSON-lines protocol as srv_v02, args has one extra stage).

  python srv_teacher.py --stages DIR1 DIR2 DIR3
request {"tool": "eval_scene", "args": {"stage": "<key>", "scene": {...}, "what": "check", ...}}

Differences from srv_v02 (only in this file):
  - no start scene: scene_init.json is read from referee/ as evaluation reference only; blk metrics no longer show scene_init numbers;
  - validator = r4 teacher check: first normalize the v0.3 form (format "v2b-blockout-0.3", template_lib_version may be {"base": "tmpl-0.2a", "ext": [...]}),
    runs all v0.2 hard checks, plus the few r4 checks that can be machine-checked (see r4_extra);
  - the final output can specify a version name (expert_final / replay / old_gold).
"""
import argparse, copy, json, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V02 = ((__import__("os").environ['V2B_PROJ'] + "/code/blockout_gold/blk_v02"))
sys.path.insert(0, HERE); sys.path.insert(0, V02)
OUT = sys.stdout; sys.stdout = sys.stderr
import srv_v02 as S
import v02_lib as L
import v02_render as VR

S.OUT = OUT
FORMATS = ("v2b-blockout-0.2", "v2b-blockout-0.3")


def normalize(sc):
    """v0.3 / r4 spellings -> what the v0.2 renderer + validator understand (a copy; the original is untouched)."""
    sc = copy.copy(sc); notes = []
    if sc.get("format") in FORMATS:
        sc["format"] = L.FORMAT
    tl = sc.get("template_lib_version")
    if isinstance(tl, dict):
        if tl.get("base") == L.TEMPLATE_LIB:
            sc["template_lib_version"] = L.TEMPLATE_LIB
        if tl.get("ext"):
            notes.append(f"template_lib ext {tl['ext']} declared: extension templates are not renderable; entities must use tmpl-0.2a templates")
    return sc, notes


def r4_extra(sc, ds, comp=None):
    """r4 hard checks the v0.2 validator does not have. Returns (hard, warn)."""
    H, W = [], []
    ents = sc.get("entities") or []
    byid = {str(e.get("id")): e for e in ents}
    if sc.get("format") not in FORMATS:
        H.append(f"r4: format must be one of {FORMATS}")
    if sc.get("scale_mode") == "relative":
        sr = sc.get("scale_ref")
        if not isinstance(sr, dict) or not isinstance(sr.get("value"), (int, float)) or not sr.get("how") and not sr.get("definition"):
            H.append("r4 §1: relative scene needs scale_ref {value, how|definition, why} (frozen scale reference with its source)")
    if ds == "oxspires" and not sc.get("modelled_scope"):
        H.append("r4 §1: this Oxford scene covers only a region of the sequence: top-level modelled_scope is required")
    # parent_id: exists, acyclic
    for e in ents:
        p = e.get("parent_id")
        if p is None:
            continue
        if str(p) not in byid:
            H.append(f"r4 §2.6: entity {e.get('id')} parent_id -> unknown entity {p!r}"); continue
        seen = {str(e.get("id"))}; cur = str(p)
        while cur is not None:
            if cur in seen:
                H.append(f"r4 §2.6: parent_id cycle through {e.get('id')}"); break
            seen.add(cur); nxt = byid.get(cur, {}).get("parent_id"); cur = str(nxt) if nxt is not None else None
    for k in ("front_axis",):
        for e in ents:
            if e.get(k) is not None and e[k] not in ("+x", "-x", "+y", "-y", "unknown"):
                H.append(f"r4 §1: entity {e.get('id')} {k} must be +x|-x|+y|-y|unknown")
    for e in ents:
        if e.get("verification") is not None and e["verification"] not in ("verified", "unverified", "failed"):
            H.append(f"r4 §2.1: entity {e.get('id')} verification must be verified|unverified|failed")
        for o in (e.get("openings") or []):
            if isinstance(o, dict) and o.get("kind") not in ("passage", "through", "recess"):
                H.append(f"r4 §2.8: entity {e.get('id')} opening kind must be passage|through|recess")
    # r4 ⑳ / §5.1-4: parent does not generate the child's geometry (child closed pose inside parent solid by > 2 cm)
    if comp is not None and any(e.get("parent_id") is not None for e in ents):
        per = {}
        for p in comp.static:
            per.setdefault(p["ent"], []).append(p)
        idx = {str(e.get("id")): i for i, e in enumerate(ents)}
        for i, e in enumerate(ents):
            if e.get("parent_id") is None or str(e["parent_id"]) not in idx:
                continue
            j = idx[str(e["parent_id"])]
            cps = per.get(i, []); pps = [p for p in per.get(j, []) if p.get("solid", True) and p["shape"] in ("box", "cyl", "ell")]
            if not cps or not pps:
                continue
            X = np.concatenate([L.sample(p) for p in cps]) if cps else np.zeros((0, 3))
            if not len(X):
                continue
            hit = np.zeros(len(X), bool)
            for p in pps:
                q = dict(p); q["size"] = np.maximum(np.asarray(p["size"], float) - 0.04, 1e-4)
                hit |= L.inside(q, X)
            if hit.mean() > 0.02:
                H.append(f"r4 ⑳: parent {e['parent_id']} generates geometry of child {e.get('id')} ({100 * hit.mean():.0f}% of child samples > 2 cm inside the parent's solid parts)")
    # soft r4 reminders
    nobs = sum(1 for e in ents if e.get("observations"))
    if ents and nobs == 0:
        W.append("r4 §2.8: no entity has observations[] (per-camera visibility); optional in this round, recommended")
    return H, W


class TServer(S.Server):
    def __init__(self, stage):
        a = argparse.Namespace(stage=stage, out=None)
        self.stage = stage; self.out = f"{stage}/server_out"; os.makedirs(self.out, exist_ok=True)
        self.F = json.load(open(f"{stage}/referee/frames.json")); self.M = f"{stage}/materials"
        self.key = self.F["key"]; self.ds = self.F["dataset"]; self.n = len(self.F["frames"])
        self.cams = dict(width=self.F["width"], height=self.F["height"], frames=self.F["frames"], outdoor=bool(self.F.get("outdoor")))
        self.ref_s = float(self.F["ref_scale"]); self.unit = float(self.F["sensor"]["unit"])
        self.R = VR.Renderer(); self._gd = {}; self._pts = None
        self.sc0 = json.load(open(f"{stage}/referee/scene_init.json"))
        self.cc = np.array([np.array(f["c2w"])[:3, 3] for f in self.F["frames"]])
        rng = np.random.default_rng(7); self.pal = rng.integers(60, 255, (100000, 3)).astype(np.uint8); self.pal[0] = 0
        self.g0 = None

    def t_check(self, sc):
        raw = sc; sc, notes = normalize(raw)
        rep = L.validate(sc, self.ctx(), tris_fn=VR.prims_to_tris)
        try:
            comp = L.Compiled(sc)
        except Exception:
            comp = None
        h4, w4 = r4_extra(raw, self.ds, comp)
        rep["hard"] = rep["hard"] + h4; rep["warn"] = rep["warn"] + w4 + notes
        rep["stats"]["hard"] = len(rep["hard"]); rep["stats"]["warn"] = len(rep["warn"])
        txt = (f"r4-teacher check: {len(rep['hard'])} HARD failures, {len(rep['warn'])} warnings. stats {json.dumps(rep['stats'])}\n" +
               "\n".join(f"HARD: {h}" for h in rep["hard"][:80]) + ("\n" if rep["hard"] else "") +
               "\n".join(f"warn: {w}" for w in rep["warn"][:40]) + (f"\n... ({len(rep['hard']) - 80} more hard)" if len(rep["hard"]) > 80 else ""))
        return txt, rep

    def t_eval_scene(self, scene, what, frame=0, mode="all", region=None, out=None):
        bad = self.basic(scene)
        if bad:
            return bad, []
        if what == "check":
            return self.t_check(scene)[0], []
        sc, _ = normalize(scene)
        if what == "view":
            return self.t_view(sc, frame, mode)
        if what == "top":
            return self.t_top(sc, region)
        if what == "list":
            return self.t_list(sc, frame)
        if what == "metrics":
            comp = L.Compiled(sc); g = self.metrics_of(sc, self.F["sets"]["referee"], comp=comp); c = self.counts(sc)
            _, rep = self.t_check(scene)
            pseudo = " (PSEUDO depth, dataset units: consistency hint only)" if self.ds in ("dl3dv", "spatialvid") else ""
            return (f"referee frames ({len(self.F['sets']['referee'])}){pseudo}: err_c {g['err_c']:.4f} absrel {g['absrel']:.4f} hole {g['hole']:.4f}\n"
                    f"entities {c['entities']} (structure {c['structure']}, objects {c['objects']}, moving {c['moving']}), parts {c['parts']}\n"
                    f"r4-teacher check: {len(rep['hard'])} hard failures, {len(rep['warn'])} warnings (blk check lists them)"), []
        return f"unknown command {what}", []

    def t_final(self, scene, out, name="expert_final"):
        """scene + metrics (final_test and referee) + check -> out/{name}_metrics.json, {name}_check.json."""
        os.makedirs(out, exist_ok=True)
        sc, _ = normalize(scene); ft = self.F["sets"]["final_test"]
        res = dict(key=self.key, version=name, final_test=self.metrics_of(sc, ft), referee=self.metrics_of(sc, self.F["sets"]["referee"]), **self.counts(sc))
        txt, rep = self.t_check(scene)
        res["check"] = dict(hard=len(rep["hard"]), warn=len(rep["warn"]), stats=rep["stats"], hard_examples=rep["hard"][:10])
        json.dump(rep, open(f"{out}/{name}_check.json", "w"), indent=1, ensure_ascii=False)
        json.dump(res, open(f"{out}/{name}_metrics.json", "w"), indent=1)
        return json.dumps(res), []


class Multi:
    def __init__(self, stages):
        self.S = {}
        for st in stages:
            s = TServer(st); self.S[s.key] = s

    def get(self, args):
        k = (args or {}).pop("stage", None)
        if k not in self.S:
            raise KeyError(f"unknown stage {k!r}; have {list(self.S)}")
        return self.S[k]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stages", nargs="+", required=True)
    a = ap.parse_args()
    S.mem_guard()
    t0 = time.time(); M = Multi(a.stages)
    print(f"ready {time.time() - t0:.0f}s stages {list(M.S)} device {next(iter(M.S.values())).R.dev}", flush=True)
    OUT.write(json.dumps(dict(ok=True, text="ready", images=[], stages=list(M.S))) + "\n"); OUT.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        t = time.time()
        try:
            q = json.loads(line); args = q.get("args") or {}; srv = M.get(args)
            fn = getattr(srv, "t_" + q["tool"], None)
            if fn is None:
                rep = dict(ok=False, text=f"unknown tool {q['tool']}", images=[])
            elif q["tool"] == "info":
                rep = dict(ok=True, text=json.dumps(fn()), images=[])
            else:
                txt, ims = fn(**args); rep = dict(ok=True, text=txt, images=ims[:2])
        except TypeError as e:
            traceback.print_exc(); rep = dict(ok=False, text=f"bad arguments: {e}", images=[])
        except Exception as e:
            traceback.print_exc(); rep = dict(ok=False, text=f"error: {type(e).__name__}: {str(e)[:300]}", images=[])
        rep["secs"] = round(time.time() - t, 1)
        OUT.write(json.dumps(rep) + "\n"); OUT.flush()


if __name__ == "__main__":
    main()
