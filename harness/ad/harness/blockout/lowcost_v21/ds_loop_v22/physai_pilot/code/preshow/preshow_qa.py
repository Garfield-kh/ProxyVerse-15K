#!/usr/bin/env python3
"""preshow_qa.py: detector set and column table shared by the A5 / A7 layer gates (gate_r77.py, gate_a5_77.py, detcache.py).

  COLS     one row per problem class: (id, label, issue refs, main metric, aux metrics, note, gates.json key or None)
  GATES    upper limits of B_arm/cand_ad2w/gates.json ("max")
  flat()   reads the raw detector outputs of one scene (one_key.sh output dir) into a flat metric dict
  load_ref("GOLDv31b_REF")  reference rows for the gold upper limits: per-key files qa_preshow/GOLDv31b_REF/<key>.json
           when present, otherwise the shipped per-metric maximum over the 31 nuScenes / Waymo gold scenes (gold_ref_max.json)
usage (detectors on a list of finished scenes): python preshow_qa.py --run RUN --keys KEYFILE [--par 8]
  -> qa_preshow/RUN/<key>.json (metrics per class)"""
import argparse, glob, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

D = (os.environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22")
PP = f"{D}/physai_pilot"; H = f"{D}/harness_gold_v3"; Q = os.path.dirname(os.path.abspath(__file__))
OUTR = f"{PP}/qa_preshow"
GATES = json.load(open(f"{PP}/B_arm/cand_ad2w/gates.json"))["max"]

REG = "harness_gold_v3/gate/registry_eval3/detectors.py"
COLS = [
    ("B_thin", "building: sheet without thickness", "#1 #5 #21 #22", "reg.w7_thin.n", ["reg.w7_thin.THIN_SHEET_BLD", "reg.w7_thin.SLABWALL_BLD", "reg.thin_bld.n", "ca.THIN"],
     f"w7_thin ({REG}::w7_thin, = thin in the g check); aux: thin_bld, geom_checks/check_all.py THIN", "thin"),
    ("B_comb", "building: comb teeth / vertical fins", "#7 #10 #14", "reg.comb_fins.n_comb", ["reg.comb_fins.n_vstrip", "reg.w7_thin.COMB_TEETH", "rb.SLIVER_FACADE", "reg.stair_far.n_stair"],
     f"comb_fins (eval_v2.0 bldstrip, {REG}::comb_fins) main = comb facades (>= 5 parallel narrow strips); aux: vertical strips, w7 COMB_TEETH, g4/bldrb/det_rb.py SLIVER_FACADE", None),
    ("B_fslab", "building: floating slanted slab", "#8", "reg.bld_float.n", ["reg.slab_float.n", "reg.w2_float_slab.n"],
     f"bld_float ({REG}::bld_float, = bld_float in the g check); aux: slab_float (tilted + floating), w2_float_slab", "bld_float"),
    ("B_tilt", "building: whole building as a tilted thin slab", "#9 #19", "reg.tilt_slab.n", [], f"tilt_slab D09 ({REG}::tilt_slab, = tilted_slab in the g check)", "tilted_slab"),
    ("B_road", "building: blocks or covers the road", "#2", "reg.road_intrusion.n_bld", ["reg.block_ahead.n", "reg.road_intrusion.area_m2"],
     f"road_intrusion on the road = n_bld ({REG}::road_intrusion); aux: block_ahead (view blocked ahead, gold max 17)", "road_intrusion"),
    ("B_tree", "building: tree cuts into a building", "#20 #24", "reg.tree_bld.n", ["reg.tree_bld.n_notch", "reg.tree_bld.n_overlap"],
     f"tree_bld ({REG}::tree_bld: tree inside a building / building notched by a tree); tree_carve_ref needs a gold reference of the same clip, not used", None),
    ("G_frag", "ground: fragmented", "#3 #13 #17", "reg.gfrag.n", ["reg.ground_cc.n", "quick.D46"],
     f"gfrag (eval_v2.0 isolated fragments, {REG}::gfrag); aux: ground_cc ground components, quick D46 steep plates", None),
    ("G_hole", "ground: holes", "#3 #13 #17", "reg.ground_holes.n", ["ca.GROUND_HOLE", "ca.ROAD_HOLE", "quick.D42_74_n"],
     f"ground_holes ({REG}::ground_holes, closed holes >= 1 m2 within 30 m of the path); aux: check_all GROUND_HOLE / ROAD_HOLE, quick D42 / D74", None),
    ("G_break", "ground: road broken along the path", "#18", "reg.traj_support.n", ["reg.traj_support.p_miss", "reg.ground_broken.n"],
     f"traj_support ({REG}::traj_support: ground searched downwards every 1 m along the ego and dynamic-vehicle tracks, runs of >= 2 m missing); aux: missing share, ground_broken", None),
    ("G_sky", "ground: open sky below the horizon", "#17", "sky.sky_below_horizon.n", ["sky.sky_below_horizon.max", "sky.sky_below_horizon.mean"],
     f"sky_below_horizon ({REG}::sky_below_horizon: camera rays that should reach the ground within 60 m hit nothing; bad frames, every 8th frame)", None),
    ("G_abs", "ground: absolute items D42/45/46/74/POKE", "fixed rule", "quick.abs_total", ["quick.D42_74_n", "quick.D45", "quick.D46", "quick.poke"],
     "quick_chk_ds (harness_gold_v3/ds/gr5v3camgf4/mods/quick_chk_ds.py copied as preshow/quick_x.py, only D77 wrapped in try); D77 is not evaluated for physai (no official map)", None),
    ("V_v4", "vehicle: not a v4 template (split / patchwork car)", "#4 #23 #30", "veh.NOT_V4", ["veh.GENERIC", "reg.old_vehicle.n", "veh.n_veh"],
     "veh_chk2 NOT_V4 (harness_gold_v3/ds/veh/veh_chk2.py: no vehicle_tmpl_v4_v23c tag); aux: GENERIC, registry old_vehicle, vehicle count", None),
    ("L_conn", "lamp: head or arm not attached to the pole", "#15 #16 #31", "lamp.LIGHTFIX_conn", ["lamp.LIGHTFIX", "lamp.MOUNT_FLOAT", "reg.lampconn.n", "reg.light_assembly.n"],
     "fix_lights.analyze_s floating_arm + floating_head (called from preshow/lamp_x.py); aux: all lightfix items, m_lamp_attach MOUNT_FLOAT, registry lampconn / light_assembly", None),
    ("O_float", "object: floating", "#32 #33 #36 #38", "fc.float", ["reg.float_parts.n", "ca.SUP_FLOAT", "sign.n_floating"],
     "STATIC_FLOAT (g4/full/qa_fr/float_count_v1.py, same rule as the gold ground step: static non-building clusters > 0.2 m above the ground); aux: float_parts (= part_float in the g check, gold max 21), check_all SUP_FLOAT, floating signs", None),
    ("O_vbld", "vehicle: drives into a building", "#34", "w3x.TRAJ_BLD", ["w3x.TRAJ_BLD_nonego", "w3x.VEH_INTERPEN", "veh.VV_PEN"],
     "m_traj_bld.detect (GT tracks strictly through buildings, counted per building; preshow/w3x.py, ego rigid body added for physai); aux: without ego, vehicle-vehicle overlap m_veh_interpen, veh_chk2 VV_PEN", None),
    ("R_rider", "rider built as a pedestrian", "#37", "rider", ["veh.RIDER_GLYPH", "veh.RIDER_MISS"],
     "veh_chk2 RIDER_GLYPH (rider drawn as a plain pedestrian) + RIDER_MISS (C5 det_rider: GT two-wheeler without a rider)", None),
    ("X_block", "block in the middle of the road", "#25", "reg.road_intrusion.n_block", ["reg.block_ahead.n"],
     f"road_intrusion on the road = n_block ({REG}::road_intrusion: non-building solids on the drivable area); aux: block_ahead", None),
    ("X_end", "empty far end of the road, open sky", "#35", "sky.sky_below_horizon.n", ["reg.ground_gap.n", "reg.ground_gap.share"],
     "no own detector: same count as sky_below_horizon; aux: ground_gap (openings without ground within 30 m of the path)", None),
    ("T_blob", "shrub: huge grey ellipsoid", "#12", "reg.veg_blob.n", ["reg.veg_blob.n_untmpl", "reg.veg_blob.n_blob", "reg.veg_blob.n_env", "crown.BIGV", "d12b.D12b"],
     f"veg_blob (eval_v2.0.1 vegetation, {REG}::veg_blob: no template / grey ellipsoid / beyond the LiDAR envelope); aux: ev_crown BIGV, d12b crown top above the LiDAR", None),
    ("R45", "#45 jagged road / lane edges, road too narrow", "#45", "road45", [], "separate detector, physai_pilot/road45/counts_<RUN>.json", None),
]


def scenes(run, keyfile):
    ks = [l.split()[0] for l in open(keyfile) if l.strip() and not l.startswith("#")]
    out = []
    for k in ks:
        p = f"{H}/ds/runs/{run}/{k}/final/scene.json"
        if os.path.exists(p): out.append((k, os.path.realpath(p)))
        else: print(f"skip {k}: no scene {p}", flush=True)
    return out


def run_one(run, k, s):
    o = f"{OUTR}/{run}/_raw/{k}"; os.makedirs(o, exist_ok=True)
    t0 = time.time()
    subprocess.run(["bash", f"{Q}/one_key.sh", run, k, s, o], stdout=open(f"{o}/one_key.out", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    print(f"{run} {k} raw done {round(time.time() - t0)}s", flush=True)


def jline(p):
    for l in reversed(open(p).read().splitlines()):
        l = l.strip()
        if l.startswith("{"):
            return json.loads(l)
    raise ValueError("no json line")


def flat(run, k, o):
    M = {}; err = {}
    for t in ("reg", "regsv", "sky"):
        try:
            for det, v in json.load(open(f"{o}/{t}.json"))["det"].items():
                if v.get("error"): err[f"{t}.{det}"] = v["error"][-200:]; continue
                for a, b in v.items():
                    if a != "t" and isinstance(b, (int, float)) and not isinstance(b, bool): M[f"{t}.{det}.{a}"] = b
        except Exception as e:
            err[t] = repr(e)[:200]
    for t in ("veh", "crown", "d12b", "sign", "rb", "w3x", "lamp", "fc", "quick"):
        try:
            d = jline(f"{o}/{t}.json")
            for a, b in d.items():
                if isinstance(b, (int, float)) and not isinstance(b, bool): M[f"{t}.{a}"] = b
                elif b is None: M[f"{t}.{a}"] = None
            if t == "quick": M["quick.D77_status"] = d.get("D77_status")
        except Exception as e:
            err[t] = repr(e)[:200]
    try:
        c = json.load(open(f"{o}/ca/{run}/{k}.json"))["counts"]
        for a in ("THIN", "SLABWALL", "GROUND_HOLE", "ROAD_HOLE", "SUP_FLOAT", "SUP_PART", "SUP_NOGROUND", "OOB_ROAD", "TRAJ_HIT"):
            M[f"ca.{a}"] = c.get(a, 0)
    except Exception as e:
        err["ca"] = repr(e)[:200]
    if "veh.RIDER_GLYPH" in M and "veh.RIDER_MISS" in M and M["veh.RIDER_GLYPH"] is not None and M["veh.RIDER_MISS"] is not None:
        M["rider"] = M["veh.RIDER_GLYPH"] + M["veh.RIDER_MISS"]
    return M, err


def road45(run):
    p = f"{PP}/road45/counts_{run}.json"
    if not os.path.exists(p): return None
    try: J = json.load(open(p))
    except Exception: return None
    J = J.get("per_key", J.get("keys", J)) if isinstance(J, dict) else J
    out = {}
    if isinstance(J, dict):
        for k, v in J.items():
            if isinstance(v, (int, float)): out[k] = v
            elif isinstance(v, dict):
                for f in ("n", "total", "count", "n_total"):
                    if isinstance(v.get(f), (int, float)): out[k] = v[f]; break
    return out


def collect(run, keys):
    R45 = road45(run); rows = {}
    for k, s in keys:
        o = f"{OUTR}/{run}/_raw/{k}"
        M, err = flat(run, k, o)
        if R45 is not None and k in R45: M["road45"] = R45[k]
        cls = {c[0]: dict(name=c[1], value=M.get(c[3]), aux={a: M.get(a) for a in c[4]}) for c in COLS}
        rec = dict(run=run, key=k, classes=cls, metrics=M, errors=err)
        json.dump(rec, open(f"{OUTR}/{run}/{k}.json", "w"), indent=1, default=str)
        rows[k] = rec
    return rows


def load_ref(run):
    rows = {}
    for p in sorted(glob.glob(f"{OUTR}/{run}/*.json")):
        try: r = json.load(open(p)); rows[r["key"]] = r
        except Exception: pass
    if not rows and run == "GOLDv31b_REF" and os.path.exists(f"{Q}/gold_ref_max.json"):
        rows = {"gold_ref_max": dict(key="gold_ref_max", metrics=json.load(open(f"{Q}/gold_ref_max.json"))["max"])}
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--keys", required=True)
    ap.add_argument("--par", type=int, default=8); a = ap.parse_args()
    ks = scenes(a.run, a.keys); os.makedirs(f"{OUTR}/{a.run}", exist_ok=True)
    with ThreadPoolExecutor(a.par) as ex:
        list(ex.map(lambda x: run_one(a.run, x[0], x[1]), ks))
    rows = collect(a.run, ks)
    print(f"{a.run}: {len(rows)} scenes -> {OUTR}/{a.run}/<key>.json")
