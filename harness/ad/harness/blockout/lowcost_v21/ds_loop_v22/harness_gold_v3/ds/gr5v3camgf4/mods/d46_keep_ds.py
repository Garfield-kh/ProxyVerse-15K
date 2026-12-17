"""d46_keep_ds.py SCENE KEY OUT.json (G14-gr5): DS copy of gold GR5/d46_keep.py (logic unchanged): footprints of rebuilt (gr1_*) pieces
the D46 rule still flags -> keep-old list for m_gr5_rebuild_ds (env GR5_KEEPOLD; gold w11/w12/w14 second pass).  Runs under the DS boundary;
reads only SCENE (the lane's own first-pass output) and staging LiDAR (m_slab_thin.lidar)."""
import os
import json, sys
H = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3')
sys.path.insert(0, f'{H}/gate/final121_v2/modules')
import m_slab_thin as ST


def main():
    S = json.load(open(sys.argv[1])); L = ST.lidar(sys.argv[2])
    sub = dict(S, objects=[o for o in S['objects'] if str(o.get('id', '')).startswith('gr1_')])
    hs = ST.steep_ground(sub, L)
    polys = [[[v[0], v[1]] for v in (json.loads(sub['objects'][h['i']]['poly']) if isinstance(sub['objects'][h['i']]['poly'], str) else sub['objects'][h['i']]['poly'])] for h in hs]
    json.dump(dict(ids=[h['id'] for h in hs], polys=polys), open(sys.argv[3], 'w'))
    print(len(polys))


if __name__ == '__main__':
    sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
    main()
