#!/usr/bin/env python3
"""prep3.py KEY: ds3 start + pack. start = gold help post/goldhelp.json; pack = whole-home gold + other recordings' gold of this home (same recording's single gold excluded, checked by seq).
 writes T/ds3/starts/KEY/{start.json,FROM,pool.txt}, T/ws/KEY/start.json, T/cands/ds3/examples/KEY/same_home/*, adds KEY to drv/starts_in.json (additive, same lock as prep_ghs)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import json, os, sys, glob, shutil, fcntl, re
P = (V2B_PROJ); T = f"{P}/data/indoor_v30/dsh_in"; DI = f"{P}/code/blockout_gold/indoor_v30/dsh_in"; D = os.environ.get("V2B_START_DIR") or f"{P}/data/indoor_v30/route_tpl/gold_help"; G = os.environ.get("HOME_PRIOR_DIR") or f"{P}/data/indoor_v30/gold"   # harness: prior inputs (indoor/README.md)
key = sys.argv[1]; ego = key.startswith("ego_")
if ego: O = f"{D}/_ego/{key}"
else:
    matches = []
    for file in sorted(glob.glob(f"{D}/_full/*/target.txt")):
        with open(file) as fh:
            if fh.read().split(maxsplit=1)[:1] == [key]:
                matches.append(os.path.dirname(file))
    if len(matches) != 1:
        sys.exit(f"Expected one target for {key} in {D}/_full/*/target.txt, found {len(matches)}. Set V2B_START_DIR to the prepared indoor priors. See indoor/README.md.")
    O = matches[0]
    required = [f"{O}/post/goldhelp.json", f"{O}/gh_log.json", f"{O}/goldhelp.json",
                f"{G}/_pkgs/{key}/MANIFEST.json", f"{D}/_home/switch_homes.json"]
    missing = [f for f in required if not os.path.isfile(f)]
    if missing:
        sys.exit("Missing indoor priors. Check V2B_START_DIR and HOME_PRIOR_DIR. Missing " + ", ".join(missing))
ver = open(f"{O}/post/VER").read().strip() if os.path.exists(f"{O}/post/VER") else "?"
src = f"{O}/post/goldhelp.json"; assert os.path.getsize(src) > 0
man = json.load(open(f"{G}/_pkgs/{key}/MANIFEST.json")); seq = man.get("seq"); loc = man.get("location") or ""
if ego: seq = json.load(open(f"{G}/_work_egobody/segs/{key}/seg.json"))["rec"]
def seq_of(name):
    if ego:   # EgoBody MANIFEST has no seq: the recording is in the seg (all other recordings were skipped as "same", pool came out empty)
        try: return json.load(open(G + "/_work_egobody/segs/" + re.sub("_fb$", "", name) + "/seg.json")).get("rec")
        except Exception: return None
    try: return json.load(open(f"{G}/_pkgs/{name}/MANIFEST.json")).get("seq")
    except Exception: return None
tail = "\0" if ego else (seq[-6:] if seq else key[-6:])
home = None
if not ego:
    sw = json.load(open(f"{D}/_home/switch_homes.json"))
    if loc in sw: home = sw[loc][1]
    elif loc == "Loc_26": home = f"{G}/src-ap/nym_Loc26_homeb_fb4/final/scene.json"
    else:   # w5: not in the switch table (Loc17): newest whole-home gold of this location
        c = sorted(glob.glob(f"{G}/src-*/nym_{loc.replace(chr(95), str())}_homeb*/final/scene.json"), key=os.path.getmtime); c = [x for x in c if "_fbh" not in x]; home = c[-1] if c else None
    pre = "nym_" + loc.replace("_", "")
else:
    pre = re.sub(r"_r\d+$", "", key)
    c = sorted(glob.glob(f"{G}/src-*/{pre}_homeb*/final/scene.json"), key=os.path.getmtime); c = [x for x in c if "_fbh" not in x]; home = c[-1] if c else None
# R8 houses: a round-8 repaired whole-home model (fbr8, teacher std output, same frame as the old home) wins over the switch table
HO = os.environ.get("HOME_PRIOR_REPAIRED") or (V2B_HV + "/help9/R8/houses/repaired_homes.json")   # harness: optional repaired-home index (prior input)   # mk_homes.py: newest finished fbrN of either run, Nymeria by location, EgoBody by prefix
if os.path.exists(HO):
    _ho = json.load(open(HO)).get(pre if ego else loc)
    if _ho and os.path.getsize(_ho) > 0: home = _ho
pool = []; skipped = []; seen = {}
for f in sorted(glob.glob(f"{G}/src-*/{pre}_*/final/scene.json"), key=os.path.getmtime):
    n = f.split("/")[-3]
    if "home" in n: continue
    s = seq_of(n)
    if s == seq or tail in n or n.endswith(key.split("_")[-1]): skipped.append(n); continue
    if not s: skipped.append(n + "?noseq"); continue
    seen[s] = f   # newest version per recording
pool = list(seen.values())
St = f"{T}/ds3/starts/{key}"; os.makedirs(St, exist_ok=True); shutil.copy(src, f"{St}/start.json"); os.makedirs(f"{T}/ws/{key}", exist_ok=True); shutil.copy(src, f"{T}/ws/{key}/start.json")
open(f"{St}/FROM", "w").write(f"ver={ver} src={src} home={home} skipped_same={skipped}\n"); open(f"{St}/pool.txt", "w").write("\n".join(([home] if home else []) + pool))
S = f"{DI}/drv/starts_in.json"
with open(S + ".lock_ghs", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX); st = json.load(open(S))
    if key not in st:
        st[key] = dict(scene=f"{St}/start.json", ver="ds3 start", smpl=True, dataset="EgoBody" if ego else "Nymeria", note=f"NOTE ({'EgoBody' if ego else 'Nymeria'}, location {loc or pre}, sequence {seq}): indoor recording from head-mounted glasses; people move through rooms.")
        json.dump(st, open(S + ".tmp", "w"), ensure_ascii=False, indent=1); os.replace(S + ".tmp", S)
Ex = f"{T}/cands/ds3/examples/{key}"; Sh = f"{Ex}/same_home"; os.makedirs(Sh, exist_ok=True)
if home:
    shutil.copy(home, f"{Sh}/home_gold.json")
    nf = os.path.join(os.path.dirname(home), "NOTES.md")
    if not os.path.exists(nf): nf = os.path.join(os.path.dirname(os.path.dirname(home)), "final", "expert_files", "NOTES.md")   # fbr8 std/scene.json
    if os.path.exists(nf): shutil.copy(nf, f"{Sh}/NOTES_home.md")
g = json.load(open(f"{O}/gh_log.json")); dn = g.get("donors") or []; bad = [d for d in dn if seq_of(d) == seq]
if not bad and os.path.exists(f"{O}/donor_ref.json"): shutil.copy(f"{O}/donor_ref.json", f"{Sh}/donor_gold.json")
post = json.load(open(src)); before = json.load(open(f"{O}/goldhelp.json")); have = {str(e["id"]) for e in post["objects"]}
removed = [dict(id=e["id"], category=e.get("category"), object=e) for e in before["objects"] if str(e["id"]) not in have and e.get("kind") != "human"]
json.dump(removed, open(f"{Sh}/removed_by_post.json", "w"), ensure_ascii=False)
print(key, "ver", ver, "home", (home or "NONE").split("/gold/")[-1], "pool", len(pool), "same_rec_skipped", skipped, "donors", dn, "donor_same_rec", bad, "removed", len(removed))
