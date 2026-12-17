"""mk_manifest.py [KEY ...] (clean_v43): build C/manifest.tsv (and C/order.txt) for the clean re-render from this work root.
cols: window recording n_input src_mp4 scene source pri note
Per window of the recording (R8/batch/wins/KEY.txt, or RF_WINS/KEY.txt) the clip that is current after steps 2-3:
  refine_v41/full/rend/W/final.mp4 (step 3 re-rendered it)  -> scene refine_v41/full/chain/W/final.json   source refine
  else full_v40/rend/W/final.mp4 (step 2, rendJ.sh)          -> scene full_v40/run/W/final.json          source full
n_input = number of photo frames in help9/pp10/W/frames. note: NOSCENE / NOMP4 / newer (scene modified after the clip).
No KEY: every recording with a wins file. Existing manifest rows of other recordings are kept."""
import os, sys
HV = os.environ["V2B_HV"]; H = HV + "/help9"; C = HV + "/clean_v43"
WN = os.environ.get("RF_WINS") or H + "/R8/batch/wins"
FD = H + "/R8/fix_v38/full_v40"; RF = H + "/R8/fix_v38/refine_v41/full"
keys = sys.argv[1:] or sorted(f[:-4] for f in os.listdir(WN) if f.endswith(".txt"))
os.makedirs(C, exist_ok=True); man = C + "/manifest.tsv"; HEAD = "window\trecording\tn_input\tsrc_mp4\tscene\tsource\tpri\tnote\n"
rows = {}
if os.path.isfile(man):
    for i, l in enumerate(open(man)):
        if i: rows[l.split("\t")[0]] = l
order, bad = [], 0
for k in keys:
    for w in [x.strip() for x in open(f"{WN}/{k}.txt") if x.strip()]:
        mp, sc, src = f"{RF}/rend/{w}/final.mp4", f"{RF}/chain/{w}/final.json", "refine"
        if not os.path.isfile(mp): mp, sc, src = f"{FD}/rend/{w}/final.mp4", f"{FD}/run/{w}/final.json", "full"
        fr = f"{H}/pp10/{w}/frames"; n = len(os.listdir(fr)) if os.path.isdir(fr) else 0
        note = []
        if not os.path.isfile(sc): note.append("NOSCENE"); bad += 1
        elif not os.path.isfile(mp): note.append("NOMP4"); bad += 1
        elif os.path.getmtime(sc) > os.path.getmtime(mp): note.append("newer")
        rows[w] = "\t".join([w, k, str(n), mp, sc, src, "2", ",".join(note) or "ok"]) + "\n"; order.append(w)
with open(man + ".tmp", "w") as f:
    f.write(HEAD); f.writelines(rows[w] for w in sorted(rows))
os.replace(man + ".tmp", man)
with open(C + "/order.txt", "w") as f: f.write("\n".join(order) + "\n")
print("windows", len(order), "bad", bad, "->", man)
