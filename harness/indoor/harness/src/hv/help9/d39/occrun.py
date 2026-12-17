# occrun.py THR OUT.json : W391 split strict R1b wall runs into frames whose photo (wrong-ray cells) has edge density >= THR ("photo shows an open view")
#  and frames below ("lens covered / flat surface right in front": photo agrees something is close -> no evidence to cut). New runs = contiguous kept frames (gap <= .4 s), n >= 3.
import json, glob, sys
thr = float(sys.argv[1]); R = {}
for f in glob.glob('occ/*.json'):
    for r in json.load(open(f)): R.setdefault((r['key'], r['id']), []).append(r)
out = []; summ = []
for (k, i), rs in sorted(R.items()):
    if not rs[0]['wall']: continue
    rs.sort(key=lambda r: r['t']); keep = [r for r in rs if r['m']['edge'] >= thr]; runs = []
    for r in keep:
        if runs and r['t'] - runs[-1]['t1'] <= .4: runs[-1]['t1'] = r['t']; runs[-1]['n'] += 1
        else: runs.append(dict(key=k, id=i, t0=r['t'], t1=r['t'], n=1, frac=1, near=0, ref=9))
    runs = [x for x in runs if x["n"] >= 3 and x["t1"] - x["t0"] >= .5]; out += runs
    summ.append((k[4:], i, len(rs), len(keep), [(x['t0'], x['t1']) for x in runs]))
json.dump(out, open(sys.argv[2], 'w'), indent=0)
for s in summ: print(*s)
