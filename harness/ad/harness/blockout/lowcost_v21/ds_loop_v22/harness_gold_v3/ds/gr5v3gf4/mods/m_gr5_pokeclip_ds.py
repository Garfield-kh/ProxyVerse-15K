#!/usr/bin/env python
"""m_gr5_pokeclip_ds (G14-gr5; generic, no scene ids).  Residue step for ground slabs that poke up through a street slab
(EDGE_POKE), typically old DS ground kept outside the GR5 working region overlapping road: the poking slab is cut to the part NOT under
street slabs (the street covers that area anyway), pieces keep the slab's own rendered surface z.  Algorithm = the accepted DS poke clip
g4/code/modules_ds/_poke_clip_core_ds.clip (imported unchanged).  Street slabs are never touched.
  python m_gr5_pokeclip_ds.py --in IN/scene.json --out OUTDIR"""
import argparse, json, os, sys
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'))
import _poke_clip_core_ds as PC


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.inp)); n0 = len(S['objects'])
    nclip, npc = PC.clip(S)
    json.dump(S, open(f'{a.out}/scene.json', 'w'))
    log = dict(clipped=nclip, pieces=npc, objects_before=n0, objects_after=len(S['objects']))
    json.dump(log, open(f'{a.out}/m_gr5_pokeclip_log.json', 'w'), indent=1); print(json.dumps(log))


if __name__ == '__main__':
    import sys as _ds_boundary_sys
    _ds_boundary_sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
    main()
