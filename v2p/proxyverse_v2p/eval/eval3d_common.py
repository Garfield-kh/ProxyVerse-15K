"""Shared helpers for the 3D box scorer. No torch import here."""
import csv, json, os, sys

TEST_SPLITS = {"test", "test_holdout"}


def read_items(path, allow_test=False, only_keys=None):
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    for r in rows:
        for k in ("key", "split", "frames_dir", "start", "n"):
            if k not in r:
                sys.exit(f"item table {path} lacks column {k}")
        r["start"] = int(r["start"]); r["n"] = int(r["n"])
    bad = [r["key"] for r in rows if r["split"] in TEST_SPLITS or str(r.get("is_gold", "")).lower() == "true"]
    if bad and not allow_test:
        sys.exit(f"REFUSE: item table has {len(bad)} test entries (e.g. {bad[:3]}); pass --allow_test to run. "
                 "Nothing was run.")
    if only_keys:
        want = set(only_keys.split(","))
        rows = [r for r in rows if r["key"] in want]
    return rows


def frame_path(frames_dir, idx):
    p = os.path.join(frames_dir, f"{idx:05d}.jpg")
    if os.path.isfile(p):
        return p
    p2 = os.path.join(frames_dir, f"{idx:05d}.png")
    return p2 if os.path.isfile(p2) else p


def load_cams(cams_json):
    """Return dict frame_index -> {'K': 3x3, 'c2w': 4x4} plus (width, height) the K refers to."""
    d = json.load(open(cams_json))
    out = {}
    for fr in d["frames"]:
        out[int(fr["frame"])] = {"K": fr["K"], "c2w": fr.get("c2w")}
    return out, (int(d["width"]), int(d["height"]))


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)
