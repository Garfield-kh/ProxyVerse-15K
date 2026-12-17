"""GT table of the P1 entry (rule "use GT when GT exists"): per dataset and layer, the ordered list of sources; the first one whose
files exist is used.  p1_l4 asks route(sid) for the human layer; gt_layers.py writes the result into gt_layers.json.
Env P1_NYMGT=0 switches the Nymeria GT adapter off (used for the before / after runs)."""
import os
from tcommon import *

TABLE = {
    "adt": dict(humans=[("start_gt", "ADT GT skeleton (start-chain GT conversion)")],
                hands=[("p1_hands_est", "photo person mask + apparent width (ADT MPS hand_tracking empty in the release)")]),
    "egobody": dict(humans=[("start_gt", "EgoBody interactee SMPL-X GT")], hands=[("none", "wearer SMPL-X adapter pending")]),
    "lamar": dict(humans=[("humans_fix_est", "PHMR estimate (humans_fix.json)")], hands=[("none", "no wearer")]),
    "nymeria": dict(humans=[("nymeria_gt", "pt2 XSens GT kept + observer MPS head GT + estimated SMPL (p1_nymgt.py)"),
                            ("humans_fix_est", "PHMR estimate (humans_fix.json)")],
                    hands=[("nymeria_wearer_gt", "wearer XSens GT body head-locked to the MPS camera (nym_wearer.py + p1_nymgt.py)"),
                           ("none", "no wearer body")]),
}


def _ok(src, sid):
    if src in ("start_gt", "humans_fix_est", "p1_hands_est", "none"):
        return True
    if src.startswith("nymeria"):
        if os.environ.get("P1_NYMGT", "1") == "0":
            return False
        import p1_nymgt
        av = p1_nymgt.avail(sid)
        return bool(av.get("wearer")) if src == "nymeria_wearer_gt" else bool(av.get("observer") or av.get("pt2"))
    return False


def route(sid, layer):
    for src, why in TABLE[ds_of(sid)].get(layer, [("none", "")]):
        if _ok(src, sid):
            return src, why
    return "none", ""
