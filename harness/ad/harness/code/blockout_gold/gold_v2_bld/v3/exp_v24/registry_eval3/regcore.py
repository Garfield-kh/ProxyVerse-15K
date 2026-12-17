"""registry helpers shared by registry_build / fixture_check / run_registry."""
import json, os, glob, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_v2_bld/exp_v24/registry_eval3')
PY = os.environ.get("PV_PY_MAIN", sys.executable)
GB = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20')
V = GB + "/gold_v2_bld"; DSL = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
KEY_RE = re.compile(r"(nuscenes_scene-\d{4}|waymo_\d+_\d+_\d+_\d+_\d+)")
VERSIONS = {   # label -> scene path pattern ({k} = key); used to locate fixture candidates
    "SNAP17": GB + "/gold_new/rounds/SNAP17/{k}/ty/scene.json", "base": GB + "/ad_smpl_v22/{k}/ad_smpl/scene.json",
    "r5mc": V + "/v3/_mc_fp2_3578623663b2/{k}/scene.json", "r6mc": V + "/v3/_mc_fp2_20ee4cd67c50/{k}/scene.json",
    "r7mc": V + "/v3/_mc_fp2_ae29a959fa08/{k}/scene.json", "r7final": V + "/v3_all121_fp2/{k}/final/scene.json",
    "r10mc": V + "/v3/_mc_fp2r10_40d538a9da17/{k}/scene.json", "e16": V + "/v3_all121_e16/{k}/final/scene.json",
    "e17c": V + "/v3_all121_e17c/{k}/final/scene.json", "e17d": V + "/v3_all121_e17d/{k}/final/scene.json",
    "v3first": V + "/v3_all121/{k}/final/scene.json", "e2": V + "/v3_all121_e2sw0/{k}/final/scene.json", "e3": V + "/v3_all121_e3sw1/{k}/final/scene.json",
    "R5SB3": DSL + "/aligned_g2/R5SB3/{k}/scene.json", "R9AB2": DSL + "/aligned_g2/R9AB2/{k}/scene.json",
    "vt_v4": GB + "/vehicle_tmpl/rollout121_v4/{k}/scene.json", "vt_v4b": GB + "/vehicle_tmpl/rollout121_v4b_v24/{k}/scene.json",
    "lightfix": GB + "/object_tmpl/rollout121_lightfix_v24/{k}/scene.json",
    "W1dev": GB + "/gold_new/rounds/FINAL121_v2/_dev/W1/{k}/scene.json",   # W1 FINAL121_v2 ground (m_ground_tri+edge)
    "W2dev": GB + "/gold_new/rounds/FINAL121_v2/_dev/W2/{k}/m_float_out/scene.json",   # W2 FINAL121_v2 float/slab (m_slab_thin -> m_float_out)
    "W3dev": GB + "/gold_new/rounds/FINAL121_v2/_dev/W3/{k}/scene.json", "F121f16t3": GB + "/gold_new/rounds/FINAL121_expertb/{k}/f16t3/scene.json",   # W3 FINAL121_v2 (m_lamp_attach -> m_veh_interpen -> m_traj_bld)
    "F121ty": GB + "/gold_new/rounds/FINAL121_expertb/{k}/ty/scene.json", "F121f16c": GB + "/gold_new/rounds/FINAL121_expertb/{k}/f16c/scene.json",
    "F121f16d": GB + "/gold_new/rounds/FINAL121_expertb/{k}/f16d/scene.json", "F16fix": GB + "/gold_new/rounds/FINAL16_fix/{k}/f16/scene.json",
}
SUBPATHS = ["{d}/{k}/ty/scene.json", "{d}/{k}/scene.json", "{d}/{k}/final/scene.json", "{d}/{k}/merge/scene.json", "{d}/{k}/ad_smpl/scene.json"]


def gold_of(k):
    g = json.load(open(f"{DSL}/gold121_g2.json"))
    return g[k]["gold"] if k in g else None


def resolve_version(d, keys=None):
    out = {}
    if os.path.isfile(d) and d.endswith(".json"):          # plan file {key: path}
        return {k: v for k, v in json.load(open(d)).items() if os.path.exists(v)}
    ks = keys or sorted({m.group(1) for x in os.listdir(d) for m in [KEY_RE.fullmatch(x)] if m})
    for k in ks:
        for s in SUBPATHS:
            p = s.format(d=d, k=k)
            if os.path.exists(p):
                out[k] = p; break
    return out


def probe_many(jobs, nproc=16, extra=()):
    """jobs: list of (scene, out_json); runs probe.py per scene in a subprocess (CPU, nice 8)."""
    def one(j):
        sc, out = j
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):
            try:
                if json.load(open(out)).get("sha") == sha16(sc) and not extra:
                    return sc, 0, "cached"
            except Exception:
                pass
        env = dict(os.environ, RE3_THREADS="3")
        r = subprocess.run(["nice", "-n", "8", PY, f"{HERE}/probe.py", "--scene", sc, "--out", out, *extra], capture_output=True, text=True, env=env)
        return sc, r.returncode, (r.stdout.strip().splitlines() or [""])[-1][-300:] + (r.stderr[-500:] if r.returncode else "")
    with ThreadPoolExecutor(nproc) as ex:
        return list(ex.map(one, jobs))


def sha16(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def case_count(case, det, sc, roi):
    """count of a case's detectors in roi. 'name:f1+f2' = sum of sub-count fields (whole scene)."""
    sys.path.insert(0, HERE)
    import reglib as RL
    tot = 0; parts = {}
    for dn in case["detector"]:
        if dn.startswith("meta:"):
            return None, {}
        name, _, fields = dn.partition(":")
        d = det.get(name)
        if d is None or d.get("n") is None:
            parts[dn] = None; continue
        if fields:
            c = sum(int(d.get(f, 0)) for f in fields.split("+"))
        else:
            c = RL.roi_count(d, sc, roi)
        parts[dn] = c; tot += c or 0
    return tot, parts

# SV FINAL121_SV cars: SV cars scene (sv_v25/sv_addcars.py)
VERSIONS["SVcars"] = GB + "/gold_new/rounds/FINAL121_SV/{k}/sv_cars/scene.json"

# SV FINAL121_SV fix: SV cars2 scene (sv_cars + barriers) and the SV fix scene (sv_v25/sv_fix.py)
VERSIONS["SVcars2"] = GB + "/gold_new/rounds/FINAL121_SV/{k}/sv_cars2/scene.json"
VERSIONS["SVfix"] = GB + "/gold_new/rounds/FINAL121_SV/{k}/sv_fix/scene.json"
# W7 FINAL121_v2: thin / slab-wall buildings + comb (m_thin_bld -> m_comb)
VERSIONS["W7dev"] = GB + "/gold_new/rounds/FINAL121_v2/_dev/W7/r6/{k}/m_comb/scene.json"

# W6 FINAL121_v2: per-scene patches (m_patch + fixlib_v2) on FINAL121 new
VERSIONS["V2R3"] = GB + "/gold_new/rounds/FINAL121_v2/R3/{k}/final/scene.json"
VERSIONS["V2R2"] = GB + "/gold_new/rounds/FINAL121_v2/R2/{k}/final/scene.json"
VERSIONS["GMedge"] = GB + "/gold_new/rounds/FINAL121_v2/GM/C/{k}/m_w1chain/scene.json"   # gold merge D73
VERSIONS["V2R4"] = GB + "/gold_new/rounds/FINAL121_v2/R4/{k}/m_float2/scene.json"
VERSIONS["GMfin"] = GB + "/gold_new/rounds/FINAL121_v2/GM/T/{k}/fin/scene.json"   # gold merge D74/D75
VERSIONS["GMcurb"] = GB + "/gold_new/rounds/FINAL121_v2/GM/A6d/{k}/scene.json"   # gold merge D72
VERSIONS["SVfinal"] = GB + "/gold_new/rounds/FINAL121_v2/GM/B/run/{k}/svbase/scene.json"   # GM B D76
VERSIONS["GMB360"] = GB + "/gold_new/rounds/FINAL121_v2/GM/B/run/{k}/final/scene.json"   # GM B D76
VERSIONS["W6dev"] = GB + "/gold_new/rounds/FINAL121_v2/_dev/W6/t12/{k}/scene.json"
