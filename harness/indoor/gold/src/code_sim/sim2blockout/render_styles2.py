

import colorsys, json, os, sys, zlib
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sage_adapter as A
import rendering as RD
import v02_lib as L
import v02_render as VR
import tmpl_ext
from render_compare import PALETTE, ffmpeg

GOLD = 0.6180339887

def h(s):
    return zlib.crc32(str(s).encode("utf-8")) / 2 ** 32

STRUCT_GRAY = {"floor": lambda e: 0.70, "ceiling": lambda e: 0.88, "door": lambda e: 0.76, "wall": lambda e: 0.80 + 0.08 * h(e["id"])}

def aabbs(sc):
    out = {}
    for i, e in enumerate(sc["entities"]):
        ps = L.compile_static(dict(e, render_status=None), i)
        if ps:
            out[e["id"]] = (np.min([L.prim_aabb(p)[0] for p in ps], 0), np.max([L.prim_aabb(p)[1] for p in ps], 0))
    return out

def gap(a, b):
    d = np.maximum(0, np.maximum(a[0] - b[1], b[0] - a[1]))
    return float(np.linalg.norm(d))

def colors(sc):
    ents = sc["entities"]; box = aabbs(sc)
    inst, cinst = {}, {}
    hue = {}
    objs = sorted([e for e in ents if e["layer"] == "object"], key=lambda e: e["id"])
    for e in objs:
        nb = [hue[o["id"]] for o in objs if o["id"] in hue and o["id"] in box and e["id"] in box and gap(box[e["id"]], box[o["id"]]) < 0.30]
        cand = [(h(e["id"]) + k * GOLD) % 1.0 for k in range(13)]
        md = lambda x: min([min(abs(x - y), 1 - abs(x - y)) for y in nb] or [1.0])
        hh = cand[0] if md(cand[0]) >= 0.10 else max(cand, key=md)
        hue[e["id"]] = hh
        inst[e["id"]] = colorsys.hsv_to_rgb(hh, 0.55 + 0.35 * h(e["id"] + "#s"), 0.70 + 0.25 * h(e["id"] + "#v"))
        ch, cs, cv = colorsys.rgb_to_hsv(*PALETTE.get(e["class"], (0.7, 0.7, 0.7)))
        cinst[e["id"]] = colorsys.hsv_to_rgb(ch, cs * (0.65 + 0.35 * h(e["id"] + "#s")), 0.45 + 0.50 * h(e["id"]))
    for e in ents:
        if e["layer"] == "structure":
            g = STRUCT_GRAY.get(e["class"], lambda e: 0.8)(e)
            inst[e["id"]] = cinst[e["id"]] = (g, g, g)
    return inst, cinst, hue

def main(out):
    tmpl_ext.register()
    sc = json.load(open(f"{out}/scene.json")); rd = f"{out}/render"
    inst, cinst, hue = colors(sc)
    json.dump(dict(rules=__doc__, hash="h(s)=zlib.crc32(s.encode('utf-8'))/2**32", class_palette=PALETTE,
                   instance={k: [round(x, 4) for x in v] for k, v in inst.items()},
                   class_instance={k: [round(x, 4) for x in v] for k, v in cinst.items()},
                   instance_hue_after_neighbour_fix={k: round(v, 4) for k, v in hue.items()},
                   hue_shifted=[k for k, v in hue.items() if abs(v - h(k)) > 1e-9]),
              open(f"{rd}/styles2_colors.json", "w"), indent=1, ensure_ascii=False)
    cl = A.load_clip(0); cams = RD.cams_of(cl); n = cl["n_frames"]
    orig = VR.ent_color
    for style, tab in (("instance", inst), ("classinst", cinst)):
        VR.ent_color = lambda e, tab=tab: tab.get(e.get("id"), (0.7, 0.7, 0.7))
        r = RD.BlockoutRenderer(sc).frames(cams, range(n), shade=True)
        d = f"{rd}/_frames_00_{style}"; os.makedirs(d, exist_ok=True)
        for f in range(n):
            cv2.imwrite(f"{d}/{f:04d}.png", cv2.cvtColor(r[f][2], cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"{rd}/style_{style}_f0120.jpg", cv2.imread(f"{d}/0120.png"))
        ffmpeg(f"{d}/%04d.png", f"{rd}/videos/clip_00_{style}.mp4", cl["fps"])
        for x in os.listdir(d):
            os.remove(f"{d}/{x}")
        os.rmdir(d)
    VR.ent_color = orig
    print("ok", len([k for k, v in hue.items() if abs(v - h(k)) > 1e-9]), "hues shifted")

if __name__ == "__main__":
    main(sys.argv[1])
