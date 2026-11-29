"""Dataset adapters. A segment key is '<adapter>_<segment id>', e.g. pandaset_008 or av2_c865c156-0f26-411c-a16c-be985333f675.
Each adapter module provides prepare(seg_id, frames_dir, r=None) -> dict(n, c2w, K, t, src_size, scale, gt); see README.md."""
from . import pandaset, av2

ADAPTERS = {"pandaset": pandaset, "av2": av2}


def get(key):
    ds, sid = key.split("_", 1)
    assert ds in ADAPTERS, f"unknown dataset prefix '{ds}' in key {key}; known: {sorted(ADAPTERS)}"
    return ds, sid, ADAPTERS[ds]
