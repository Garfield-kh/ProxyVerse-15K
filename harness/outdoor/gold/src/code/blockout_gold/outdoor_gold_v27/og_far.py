

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
AUTO_DS = {"dronescapes"}

def _keys():
    p = os.path.join(HERE, "og_far_auto_keys.txt")
    return {l.split()[0] for l in open(p) if l.strip() and not l.startswith("#")} if os.path.exists(p) else set()

def far_for(key=None, ds=None):
    e = os.environ.get("OG_FAR")
    if e:
        return None if e == "default" else e
    ds = ds or (key.split("_")[0] if key else None)
    if ds in AUTO_DS or (key and key in _keys()):
        return "auto"
    return None

def far_for_scene(sc):

    key = sc.get("seq") or sc.get("key"); ds = sc.get("dataset")
    if isinstance(key, str) and ds and not key.startswith(ds):
        key = f"{ds}_{key}"
    return far_for(key if isinstance(key, str) else None, ds)

if __name__ == "__main__":
    print(far_for(sys.argv[1]) or "")
