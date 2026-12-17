"""Template library extension tmpl-0.3sim-draft: does not modify shared library blk_v02/v02_lib.py; registers new templates into TEMPLATES only at runtime.
scene.json top level still writes template_lib_version = tmpl-0.2a (required by validator), and also writes template_lib_ext = tmpl-0.3sim-draft,
Entities using extension templates are noted in the template_ext field. Suggested changes to merge into the shared library are in README.md / report."""
import v02_lib as L

EXT_VERSION = "tmpl-0.3sim-draft"
B, C, BC = ("box",), ("cyl",), ("box", "cyl")
EXT = {
    # Coat stand: appears in real SAGE meeting room (coatstand). Base + pole + top hook group (hook group follows observed count, repeatable)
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
