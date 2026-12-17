import json, os, glob
R = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20')
GB = R + "/gold_v2_bld"
OUT = GB + "/exp_v24/geom_checks"
MAT = R + "/v2far/_staging/{}/materials"
G2J = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/gold121_g2.json')

def scenes_all():
    return sorted(os.path.basename(p) for p in glob.glob(GB + "/v3_all121_fp2r10/*_*") if os.path.isdir(p) and (os.path.basename(p).startswith("waymo") or os.path.basename(p).startswith("nuscenes")))

def version_paths():
    """version -> {scene: scene.json path}"""
    V = {}
    def by_glob(pat):
        d = {}
        for p in glob.glob(pat):
            s = p.split("/")[-3] if p.endswith("final/scene.json") or p.endswith("ty/scene.json") else p.split("/")[-2]
            d[s] = p
        return d
    V["FP2r10"] = by_glob(GB + "/v3_all121_fp2r10/*/final/scene.json")
    V["FP3c"] = by_glob(GB + "/v3_all121_fp3/*/final/scene.json")
    V["Expert"] = by_glob(GB + "/v3/expert_b_fp2r10/*/final/scene.json")
    V["SNAP17"] = by_glob(R + "/gold_new/rounds/SNAP17/*/ty/scene.json")
    V["FP3c_roofer"] = by_glob(OUT + "/roofer/FP3c_roofer/*/final/scene.json")
    V["Expert_roofer"] = by_glob(OUT + "/roofer/Expert_roofer/*/final/scene.json")
    g2 = json.load(open(G2J))
    V["G2"] = {k: v["gold"] for k, v in g2.items() if os.path.exists(v["gold"])}
    keys = set(scenes_all())
    for k in V: V[k] = {s: p for s, p in V[k].items() if s in keys}
    return V
