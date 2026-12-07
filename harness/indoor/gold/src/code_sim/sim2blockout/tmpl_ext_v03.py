

import v02_lib as L
import tmpl_ext

EXT_VERSION = tmpl_ext.EXT_VERSION
B, C, BC = ("box",), ("cyl",), ("box", "cyl")
_so = L.TEMPLATES["shelf_open"]
EXT2 = {
    "shelf_open_v03": L._t(["shelf"], roles=dict(_so["roles"], divider=(B, None, True), brace=(BC, None, True)), zones=["cells"],
                           note=f"{EXT_VERSION}: shelf_open + divider (vertical partitions); repeated shelf/divider carry arrangement params"),
    "pallet": L._t(["other_object"], roles={"deck": (B, 1, True), "block": (BC, None, True), "stringer": (B, None, True), "runner": (B, None, True)},
                   note=f"{EXT_VERSION}: pallet = top deck + N x stringer + N x block + N x bottom runner; fork pockets stay open"),
}
EXT_ALL = dict(tmpl_ext.EXT, **EXT2)

def register():
    ids = tmpl_ext.register()
    for k, v in EXT2.items():
        if k in L.TEMPLATES and L.TEMPLATES[k] is not v:
            raise RuntimeError(f"template {k} already exists; do not shadow it")
        assert len(v["roles"]) <= 8, k
        L.TEMPLATES[k] = v
    return sorted(set(ids) | set(EXT2))
