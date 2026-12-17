"""Template library extension tmpl-0.3sim-draft second batch (SimReady / Infinigen): runtime registration only; does not modify shared library v02_lib.py or tmpl_ext.py (in use by SAGE).
- shelf_open_v03: shelf_open + divider role (vertical divider, appears in CellShelf 3x3 grid and bookshelf middle divider); brace has no cap (shelf end frame is a truss; diagonal / horizontal braces by observed count; original shelf_open cap of 4 braces would leave end frames empty). The _v03 name is because it cannot override shared library shelf_open;
  When merging into the shared library, add divider directly to shelf_open; this name is deprecated.
- pallet: pallet = deck (top plate, 1) + stringer N× (longitudinal beams / pads under the top plate) + block N× (support blocks) + runner N× (bottom plate). The SimReady shelf area has 90 pallets; the fork holes are spaces to leave empty.
Repeated parts (shelves, dividers) also write their count + arrangement parameters in the solid's arrangement field (§4.1 "state count and arrangement parameters")."""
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
