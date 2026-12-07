

import v02_lib as L

EXT_VERSION = "tmpl-0.3sim-draft"
B, C, BC = ("box",), ("cyl",), ("box", "cyl")
EXT = {

    "coat_stand": L._t(["other_object"], roles={"base": (BC, 1, True), "pole": (BC, 1, True), "hook": (BC, None, True)},
                       note=f"{EXT_VERSION}: coat stand = base + pole + N x hook; seen in SAGE conference room"),
}

def register():
    for k, v in EXT.items():
        if k in L.TEMPLATES and L.TEMPLATES[k] is not v:
            raise RuntimeError(f"template {k} already exists in {L.TEMPLATE_LIB}; do not shadow it")
        assert len(v["roles"]) <= 8, k
        L.TEMPLATES[k] = v
    return sorted(EXT)
