"""people fix: unit-aware posed people for gpu_render (in-process monkeypatch, nothing else changes).
gpu_render.posed_person_parts uses bone widths / head radius in metres (0.16, 0.13, 0.22, >=0.09 ...). Scenes in relative
units (spatialvid: 1 unit = 7.2 m, dl3dv 0.85 m) would get bones several times too thick. For objects carrying
pose_units_to_m (metres per scene unit, written by fix_people.py) the ORIGINAL function is evaluated in metres (joints and box
centres x u) and every part matrix is mapped back by S(1/u). Objects without the field go through the original unchanged."""
import numpy as np


def install(GR):
    if getattr(GR, "_people_patch", False):
        return
    orig = GR.posed_person_parts; cache = {}

    def posed(o, f):
        u = float(o.get("pose_units_to_m") or 1.0)
        if abs(u - 1.0) < 1e-9:
            return orig(o, f)
        k = id(o)
        if k not in cache or cache[k][0] is not o:
            o2 = dict(o); o2["poses"] = {kk: (np.asarray(v, float) * u).tolist() for kk, v in o["poses"].items()}
            o2["boxes"] = [dict(b, center=(np.asarray(b["center"], float) * u).tolist()) for b in o["boxes"]]
            cache[k] = (o, o2)
        Si = GR.S((1.0 / u,) * 3)
        return [(t, Si @ M, c) for t, M, c in orig(cache[k][1], f)]

    GR.posed_person_parts = posed; GR._people_patch = True
