#!/usr/bin/env python
"""ground_fix_v21 common loaders: scene (delivered teacher version), adref (LiDAR ground, map lines, camera path),
official map layers in the scene frame (nuScenes map expansion polygons / Waymo map_v143 road_edge, driveway, lane...)."""
import glob, json, os
import numpy as np

P = os.environ["V2B_PROJ"]
G0 = f"{P}/blockout/gold_seqrun_v20"
V2 = f"{G0}/v2far"
OUT = f"{G0}/ground_fix_v21"
NUS = f"{P}/data/nuscenes/trainval"

GROUND_CATS = ("road", "drivable_area", "lane", "sidewalk", "walkway", "curb", "terrain", "grass", "ground", "parking", "carpark",
               "path", "crosswalk", "marking")
# objects re-grounded with the new ground (small static things standing on it); people / vehicles / buildings untouched
REGROUND_CATS = ("pole", "tree", "sign", "street lamp", "traffic light", "traffic_light", "railing", "vegetation", "hedge", "barrier",
                 "traffic_cone", "other_object", "bollard", "fire hydrant", "bench", "trash can", "bin", "bush", "planter")


def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d


def delivered(key):
    """latest delivered teacher scene = the one the page / eval_h use: <key>_fbfix/fb > <key>_fbroad/fb > <key>/std (batch40 > batch30)."""
    for b in ("batch40_v21", "batch30_v20"):
        for pat in (f"{key}_fbfix/fb", f"{key}_fbroad/fb", f"{key}/std"):
            c = sorted(glob.glob(f"{G0}/{b}/src-*/{pat}/scene.json"))
            if c:
                return c[0]
    raise FileNotFoundError(key)


def adref_dir(key):
    return f"{V2}/_adref/{key}"


def staging(key):
    return f"{V2}/_staging/{key}"


def meta_seq(key):
    return jl(sorted(glob.glob(f"{staging(key)}/materials/labels/*_seq/meta.json"))[0])


def map_layers(key):
    """official map in the scene frame (identity bridge for v2far; map xy - world_origin_offset).
    returns dict(kind, road=[poly xy], walkway=[poly], carpark=[poly], road_edge=[polyline xy], driveway=[poly], lanes=[polyline], lines=[polyline])"""
    ds = key.split("_")[0]; meta = meta_seq(key); off = np.array(meta["world_origin_offset"], float)
    T = np.array(jl(f"{staging(key)}/bridge/LABELS_TO_SCENE.json")["T_pkg_to_scene"], float)
    assert np.allclose(T, np.eye(4)), "non-identity bridge"
    out = dict(kind=ds, road=[], walkway=[], carpark=[], road_edge=[], driveway=[], lanes=[], lines=[], crosswalk=[])
    if ds == "waymo":
        seq = key.split("_", 1)[1]; mp = jl(f"{P}/data/waymo/map_v143/{seq}.map.json")
        f = lambda q: np.asarray(q, float)[:, :3] - off
        out["road_edge"] = [f(l["pts"]) for l in mp["road_edge"] if len(l["pts"]) >= 2]
        out["road_edge_type"] = [l.get("type") for l in mp["road_edge"] if len(l["pts"]) >= 2]
        out["driveway"] = [f(l["poly"]) for l in mp["driveway"]]
        out["crosswalk"] = [f(l["poly"]) for l in mp["crosswalk"]]
        out["lanes"] = [f(l["pts"]) for l in mp["lane"] if len(l["pts"]) >= 2]
        out["lines"] = [f(l["pts"]) for l in mp["road_line"] if len(l["pts"]) >= 2]
        return out
    sc = {s["name"]: s for s in jl(f"{NUS}/v1.0-trainval/scene.json")}[meta["seq"]]
    loc = {l["token"]: l for l in jl(f"{NUS}/v1.0-trainval/log.json")}[sc["log_token"]]["location"]
    Mx = jl(f"{NUS}/maps/expansion/{loc}.json"); node = {n["token"]: (n["x"], n["y"]) for n in Mx["node"]}
    poly = {p["token"]: p for p in Mx["polygon"]}; line = {l["token"]: l for l in Mx["line"]}
    cam = np.array([np.asarray(fr["c2w"], float)[:2, 3] for fr in jl(f"{staging(key)}/materials/cameras.json")["frames"]])
    lo = cam.min(0) - 250; hi = cam.max(0) + 250

    def ring(tok):
        p = poly[tok]; ext = np.array([node[t] for t in p["exterior_node_tokens"]], float) - off[:2]
        holes = [np.array([node[t] for t in h["node_tokens"]], float) - off[:2] for h in p.get("holes", [])]
        return ext, holes

    def keep(q):
        return not ((q.max(0) < lo).any() or (q.min(0) > hi).any())
    for layer, key2 in (("drivable_area", "road"), ("walkway", "walkway"), ("carpark_area", "carpark"), ("ped_crossing", "crosswalk")):
        for d in Mx[layer]:
            toks = d.get("polygon_tokens") or [d["polygon_token"]]
            for t in toks:
                e, h = ring(t)
                if keep(e):
                    out[key2].append((e, h))
    for layer in ("lane_divider", "road_divider"):
        for d in Mx[layer]:
            q = np.array([node[t] for t in line[d["line_token"]]["node_tokens"]], float) - off[:2]
            if keep(q):
                out["lines"].append(q)
    for d in Mx.get("road_segment", []):
        pass
    out["loc"] = loc
    return out


def cam_path(sc):
    return np.array([np.asarray(f["c2w"], float)[:3, 3] for f in sc["frames"]])
