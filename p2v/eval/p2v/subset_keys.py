"""Print the keys of a key list that belong to one subset: python subset_keys.py <test index> <subset> <keys file>.
Subsets: physai, waymo, nuscenes, nymeria-unseen_home, nymeria-seen_home, outdoor."""
import sys, json
def subset_of(e): return f"nymeria-{e.get('test_tier')}" if e.get("domain") == "indoor" else e.get("subset") or e["key"].split("_")[0]
if __name__ == "__main__":
    man, s, kf = sys.argv[1:4]; E = {e["key"]: e for e in json.load(open(man))}
    print(",".join(k for k in (l.strip() for l in open(kf)) if k and subset_of(E[k]) == s))
