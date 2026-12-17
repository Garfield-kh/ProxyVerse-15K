#!/bin/bash
source $V2B_PROJ/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/lanes/lane_common.sh LAMP_TMPL "$1" "$2" "$3"
run_variant lt $GPY $H/ds/pole/m_lamp_tmpl_ds.py --in $IN --out $OUT/lt --key $KEY --mode all
run_variant lc $GPY $H/ds/pole/m_lamp_tmpl_ds.py --in $IN --out $OUT/lc --key $KEY --mode conv
$GPY - "$OUT" "$IN" <<'PY'
import json, sys, os, hashlib
out, inp = sys.argv[1], sys.argv[2]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
seen = {sha(inp)}; vs = []
for v in ('lt', 'lc'):
    p, lg = f'{out}/{v}/scene.json', f'{out}/{v}/m_lamp_tmpl_log.json'
    if os.path.exists(p) and os.path.exists(lg) and json.load(open(lg))['lamps']:
        h = sha(p)
        if h not in seen:
            seen.add(h); vs.append(v)
open(f'{out}/variants.txt', 'w').write(''.join(v + '\n' for v in vs))
print('LAMP_TMPL', vs)
PY
exit 0
