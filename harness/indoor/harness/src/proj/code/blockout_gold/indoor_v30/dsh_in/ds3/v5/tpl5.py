#!/usr/bin/env python3
"""tpl5.py: parametric furniture templates for DeepSeek's add / retemplate tools. No candidate needed: a kind + a box (centre xy, floor z, L W H, yaw). Local axes: x along L, y along W, front of a seat is -y... see FRONT. Every piece is whole parts, never a loose fragment (v2b rule: every thing is a real template).
build(kind, cx, cy, z0, L, W, H, yaw, id, category) -> scene object. KINDS: kind -> (category, one-line use), shown to DeepSeek."""
import math, numpy as np
T = .05
def _P(shape, c, s): return dict(shape=shape, c=c, s=s)
def _legs(L, W, h, t=.05):
    return [_P("box", (sx * (L / 2 - t), sy * (W / 2 - t), h / 2), (t, t, h)) for sx in (-1, 1) for sy in (-1, 1)]
def chair(L, W, H):
    sh = min(.46, .55 * H); return _legs(L, W, sh - .05) + [_P("box", (0, 0, sh - .03), (L, W, .07)), _P("box", (0, W / 2 - .03, (sh + H) / 2), (L, .06, H - sh))]
def armchair(L, W, H):
    sh = min(.42, .5 * H); return _legs(L, W, .1, .06) + [_P("box", (0, 0, (.1 + sh) / 2), (L, W, sh - .1)), _P("box", (0, W / 2 - .1, (sh + H) / 2), (L, .2, H - sh)), *[_P("box", (s * (L / 2 - .07), -.05, sh + .1), (.14, W - .1, .2)) for s in (-1, 1)]]
def stool(L, W, H): return _legs(L * .9, W * .9, H - .05, .04) + [_P("cyl", (0, 0, H - .03), (L, W, .06))]
def table(L, W, H): return _legs(L, W, H - .05) + [_P("box", (0, 0, H - .03), (L, W, .06))]
def round_table(L, W, H): return [_P("cyl", (0, 0, H - .03), (L, W, .06)), _P("cyl", (0, 0, (H - .06) / 2), (.1, .1, H - .06)), _P("cyl", (0, 0, .02), (.6 * L, .6 * W, .05))]
def side_table(L, W, H): return _legs(L, W, H - .05, .04) + [_P("box", (0, 0, H - .03), (L, W, .06)), _P("box", (0, 0, .35 * H), (L - .04, W - .04, .05))]
def box_unit(L, W, H): return [_P("box", (0, 0, H / 2), (L, W, H))]
def cabinet(L, W, H): return [_P("box", (0, 0, .05), (L - .04, W - .04, .1)), _P("box", (0, .01, (H + .1) / 2), (L, W - .02, H - .1)), _P("box", (0, -W / 2 + .01, (H + .1) / 2), (.01, .02, H - .14))]
def shelf_open(L, W, H):
    n = max(2, min(6, int(H / .38))); P = [_P("box", (s * (L / 2 - .02), 0, H / 2), (.04, W, H)) for s in (-1, 1)] + [_P("box", (0, W / 2 - .01, H / 2), (L, .02, H))]
    return P + [_P("box", (0, 0, .02 + i * (H - .04) / n), (L - .04, W - .02, .04)) for i in range(n + 1)]
def microwave(L, W, H): return [_P("box", (0, .01, H / 2), (L, W - .02, H)), _P("box", (-.1 * L, -W / 2 + .01, H / 2), (.62 * L, .02, .72 * H))]
def stove(L, W, H): return [_P("box", (0, 0, (H - .04) / 2), (L, W, H - .04)), _P("box", (0, 0, H - .02), (L, W, .04)), _P("box", (0, -W / 2 - .01, .45 * H), (.8 * L, .02, .5 * H))]
def fridge(L, W, H): return [_P("box", (0, .02, H / 2), (L, W - .04, H)), _P("box", (0, -W / 2 + .02, .75 * H), (L - .02, .04, .46 * H)), _P("box", (0, -W / 2 + .02, .24 * H), (L - .02, .04, .46 * H))]
def washer(L, W, H): return [_P("box", (0, 0, H / 2), (L, W, H)), _P("cyl", (0, -W / 2 - .005, .55 * H), (.6 * min(L, H), .01, .6 * min(L, H)))]
def bin_(L, W, H): return [_P("cyl", (0, 0, .46 * H), (.94 * L, .94 * W, .92 * H)), _P("cyl", (0, 0, .96 * H), (L, W, .08 * H))]
def mat(L, W, H): return [_P("box", (0, 0, .03), (L, W, .055))]
def rack(L, W, H):
    return [_P("box", (s * (L / 2 - .03), 0, H / 2), (.04, .04, H)) for s in (-1, 1)] + [_P("box", (s * (L / 2 - .03), 0, .02), (.06, W, .04)) for s in (-1, 1)] + [_P("box", (0, 0, H - .04), (L, .04, .04))]
def floor_lamp(L, W, H): return [_P("cyl", (0, 0, .02), (.3, .3, .04)), _P("cyl", (0, 0, H / 2), (.03, .03, H)), _P("cyl", (0, 0, H - .15), (L, W, .3))]
def plant(L, W, H): return [_P("cyl", (0, 0, .15 * H), (.45 * L, .45 * W, .3 * H)), _P("ell", (0, 0, .64 * H), (L, W, .72 * H))]
def sofa(L, W, H):
    return [_P("box", (0, 0, .24), (L, W, .34)), _P("box", (0, W / 2 - .12, (.4 + H) / 2), (L, .24, H - .4))] + [_P("box", (s * (L / 2 - .1), -.05, .5), (.2, W - .1, .3)) for s in (-1, 1)] + _legs(L, W, .07, .06)
def ottoman(L, W, H): return _legs(L, W, .08, .05) + [_P("box", (0, 0, (H + .08) / 2), (L, W, H - .08))]
def desk(L, W, H): return [_P("box", (0, 0, H - .03), (L, W, .06))] + [_P("box", (s * (L / 2 - .03), 0, (H - .06) / 2), (.05, W - .05, H - .06)) for s in (-1, 1)] + [_P("box", (0, W / 2 - .03, .6 * H), (L - .1, .03, .5 * H))]
def bed(L, W, H): return [_P("box", (0, 0, .15), (L, W, .3)), _P("box", (0, 0, .4), (L - .04, W - .04, .22)), _P("box", (0, W / 2 - .03, H / 2), (L, .06, H))]
def panel(L, W, H): return [_P("box", (0, 0, H / 2), (L, max(W, .04), H))]
KINDS = {
 "chair": ("chair", chair, "dining or desk chair with seat, back, four legs"), "armchair": ("armchair", armchair, "soft lounge chair with arms"), "stool": ("stool", stool, "backless seat, bar stool"),
 "table": ("table", table, "table on four legs"), "round_table": ("table", round_table, "round table on one column"), "side_table": ("table", side_table, "nightstand or end table, top, open lower shelf, legs"), "nightstand_closed": ("cabinet", cabinet, "closed small cabinet by a bed"), "desk": ("desk", desk, "desk on two side panels"),
 "cabinet": ("cabinet", cabinet, "closed cabinet, dresser, wardrobe"), "shelf_open": ("shelf", shelf_open, "open shelf unit or bookcase, no doors"), "box_unit": ("cabinet", box_unit, "plain closed box"),
 "microwave": ("microwave", microwave, "microwave on a counter"), "stove": ("stove", stove, "range: oven front with a flat cooktop"), "fridge": ("refrigerator", fridge, "fridge, two doors"), "washer": ("appliance", washer, "washing machine or dryer"),
 "bin": ("trash_can", bin_, "bin with lid"), "mat": ("rug", mat, "flat floor mat"), "rack": ("rack", rack, "coat rack or clothes rail"), "floor_lamp": ("lamp", floor_lamp, "standing lamp"), "plant": ("potted_plant", plant, "big plant in a pot"),
 "sofa": ("sofa", sofa, "sofa"), "ottoman": ("ottoman", ottoman, "low soft footstool"), "bed": ("bed", bed, "bed with headboard"),
}
def build(kind, cx, cy, z0, L, W, H, yaw, id_, category=None):
    cat, fn, _ = KINDS[kind]; ca, sa = math.cos(yaw), math.sin(yaw); R = [[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]; Rn = np.array(R); parts = []
    for p in fn(L, W, H):
        c = Rn @ np.array(p["c"], float) + [cx, cy, z0]; parts.append(dict(shape=p["shape"], center=c.tolist(), size=[max(float(x), .01) for x in p["s"]], R=R))
    return dict(id=id_, category=category or cat, kind="static", boxes=[dict(frame=-1, center=[cx, cy, z0 + H / 2], size=[L, W, H], R=R)], parts=parts, source=dict(tier="ds5_template", kind=kind))
def menu(): return {k: v[2] for k, v in KINDS.items()}
