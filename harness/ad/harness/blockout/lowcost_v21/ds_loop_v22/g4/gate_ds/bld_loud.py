#!/usr/bin/env python
"""FREEZE6 bld_loud.py: NON-BLOCKING building LOUD reporter for the BLD_RB2 stage (LOUD only, human review queue, never reject).
  python bld_loud.py KEY IN_SCENE CAND_SCENE OUTDIR  -> OUTDIR/bld_loud.json ; prints one line per LOUD ("LOUD_NB <tag> ..."); exit 0 always.
  1 FP_MISSING  : no public building footprint for the key (Waymo: g4/bldb/wgeo/<key>.json missing/empty; nuScenes: OSM load failed or empty -- the
                  OSM branch in w7lib.load_osm swallows exceptions, osm_info['error'] is surfaced here). READINESS finding.
  2 BLD_LOST    : gate_ds/bldlost.py (LiDAR-supported IN houses not retained in CAND) lost/n_supported > LOST_FRAC (p90 of gold rows in bldlost_calib.tsv)
  3 BLD_COVDROP : gate_ds/bldcov.py LiDAR building-point coverage IN - CAND > 0.25
DS evidence only (mat_fp bld_pts, public footprints); no gold scene data as input (gold only used offline for the LOST_FRAC calibration)."""
import sys, os, json, subprocess
G = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds')
GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
COVDROP = 0.25


def lost_frac_cap():
    r = []
    for l in open(f'{G}/bldlost_calib.tsv'):
        f = l.split('\t')
        try:
            n, g = int(f[1]), int(f[2])
            if n > 0: r.append(g / n)
        except Exception: pass
    r.sort(); return r[int(0.9 * (len(r) - 1))] if r else 0.67


def runj(args, tag, out):
    try:
        p = subprocess.run([GPY] + args, capture_output=True, text=True, timeout=1200)
        open(f'{out}/{tag}.err', 'w').write(p.stderr[-4000:])
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:
        return dict(error=repr(e)[:200])


def main():
    K, IN, C, O = sys.argv[1:5]; os.makedirs(O, exist_ok=True); loud = []; res = dict(key=K, inp=IN, cand=C)
    # 1 public footprints (same inputs as BLD_RB2 load_fps / houselib.map_fps)
    try:
        if K.startswith('waymo'):
            f = f'{os.environ["V2B_PROJ"]}/blockout/lowcost_v21/ds_loop_v22/g4/bldb/wgeo/{K}.json'
            n = len([p for p in (json.load(open(f)).get('polys') or []) if len(p) >= 3]) if os.path.exists(f) else 0
            res['fp'] = dict(src='wgeo', n=n, file_exists=os.path.exists(f))
        else:
            code = ("import sys,json;sys.path.insert(0,'" + os.environ["V2B_PROJ"] + "/code/blockout_gold/gold_v2_bld/v3');"
                    "sys.path.insert(0,'" + os.environ["V2B_PROJ"] + "/blockout/lowcost_v21/ds_loop_v22/g4/house');import houselib as B2;"
                    f"S=json.load(open('{IN}'));Ld,GR,SC,E=B2.analyse(S,'{K}');fp=B2.map_fps(SC,'{K}');"
                    "print(json.dumps(dict(src='osm',n=len(fp),osm_info=getattr(SC,'osm_info',None)),default=str))")
            p = subprocess.run([GPY, '-c', code], capture_output=True, text=True, timeout=900, cwd='/tmp')
            open(f'{O}/fp.err', 'w').write(p.stderr[-4000:])
            res['fp'] = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else dict(src='osm', n=0, error='probe failed (see fp.err)')
        if not res['fp'].get('n'): loud.append(f"FP_MISSING no public building footprint ({json.dumps(res['fp'],default=str)[:200]})")
    except Exception as e:
        res['fp'] = dict(error=repr(e)[:200]); loud.append(f'FP_MISSING probe error {e!r}'[:200])
    # 2 per-house loss
    cap = lost_frac_cap(); bl = runj([f'{G}/bldlost.py', K, IN, C], 'bldlost', O); res['bldlost'] = bl; res['lost_frac_cap'] = round(cap, 3)
    b = bl.get(C) or next((v for k, v in bl.items() if isinstance(v, dict)), None) if isinstance(bl, dict) else None
    if isinstance(b, dict) and b.get('n_supported'):
        fr = b['lost'] / b['n_supported']; res['lost_frac'] = round(fr, 3)
        if fr > cap: loud.append(f"BLD_LOST {b['lost']}/{b['n_supported']} LiDAR-supported houses lost (frac {fr:.2f} > gold p90 {cap:.2f}) ids {b.get('lost_ids')[:10]}")
    elif isinstance(bl, dict) and bl.get('error'): loud.append(f"BLD_LOST check error {bl['error']}"[:200])
    # 3 LiDAR building coverage drop
    bc = runj([f'{G}/bldcov.py', K, IN, C], 'bldcov', O); res['bldcov'] = bc
    try:
        ci, cc = bc[IN]['cov'], bc[C]['cov']; res['covdrop'] = round(ci - cc, 3)
        if ci - cc > COVDROP: loud.append(f'BLD_COVDROP LiDAR bld coverage {ci:.2f}->{cc:.2f} (drop > {COVDROP})')
    except Exception as e:
        loud.append(f'BLD_COVDROP check error {e!r} {str(bc)[:120]}'[:200])
    res['LOUD'] = loud
    json.dump(res, open(f'{O}/bld_loud.json', 'w'), indent=1, default=str)
    for x in loud: print(f'LOUD_NB {K} {x}')
    if not loud: print(f'BLD_LOUD_OK {K}')


if __name__ == '__main__':
    try: main()
    except Exception as e: print(f'LOUD_NB {sys.argv[1] if len(sys.argv) > 1 else "?"} bld_loud crashed {e!r}'[:300])
    sys.exit(0)
