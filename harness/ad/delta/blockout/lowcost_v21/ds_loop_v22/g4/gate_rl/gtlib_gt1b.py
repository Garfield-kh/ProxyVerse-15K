"""gtlib_gt1b.py (GT1b GROUND-2: ground_counts candidate mode = candidate-created pieces only; else = gtlib.py GATE-RELAND GT1): measures + decision of the DS gate wrapper accept_gt.py (frozen eval code untouched, wrapped).
Regression checks (a gate is never stricter than gold):
  TALLY items (per-key count <= gold's count on that key; non-gold keys: gold-distribution threshold, see caps.json 'nongold'):
    D15  lamp_float instances whose entity was touched by the candidate (geometry changed, or ground support moved > 0.1 m) and that
         were not already flagged on the same entity in BASE (inherited instances are not the candidate's),
         minus gold-template lamp mounting gaps (lampconn near_shaft_unconnected, category seen in gold, gap d <= gold max d of that category)
    D32  f16 STATIC_FLOAT instances of touched entities, not already flagged on the same entity in BASE
    D44  GROUND_HOLE + GROUND_BAY instances not present in BASE (no base item within 3 m) = holes the candidate made
    D42_74 / D45 / D46 / EDGE_POKE / D77 : hits on REBUILT ground pieces only (new or changed vs BASE, or gold rebuilt-id pattern);
         hits on preserved old pieces must not exceed BASE (= the old ACCEPT_TALLY=gold rule, now default).  The registry copies of these
         detectors (reg D42 D74 D45 D46 D73 D77 D44) leave the regression check.
  REWRITTEN measures (still regression vs BASE, like every other item):
    D02b = registry road_intrusion bld_on_road + block_on_road items  +  check_all TRAJ_HIT (ego swept box 4.6 x 1.9 m, parts lower than
           2.5 m above ground; vegetation counted by trunk) -- the fixed 4.5 m corridor line and crowns above the sweep box are gone.
    D12n = untmpl + blob (eval v2.0.1)  +  D12b v2 (g4/treecrown/d12b_v2_frozen: LiDAR judges only what it saw through, camera bounds the rest)
    D69b = sv_crown360 CROWN_OVER360 ids that D12b v2 also flags (same principle; LiDAR-unobserved crown parts are not judged by LiDAR)
  Not changed: gates (check_all sum), traj, hard, every other registry case = v2_eval worse().  No absolute 'debt list' gate.
  No fixed crown clearance (4.5 m road / 2.5 m sidewalk), no env_guard, no crown width/height caps anywhere in this wrapper."""
import json, os, numpy as np
GT_VERSION = 'GT1b'
RO = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_v2_bld/exp_v24/registry_eval3')
TALLY_REG_DROP = {'D15', 'D32', 'D44', 'D42', 'D74', 'D45', 'D46', 'D73', 'D77', 'D02', 'D12', 'D69'}
GROUND = ('D42_74', 'D45', 'D46', 'EDGE_POKE', 'D77')
GR_PAT = lambda i: str(i).startswith(('gr1_', 'gr3_')) or any(t in str(i) for t in ('~t', '~rc', '~md', '~mk'))


def ids_of(it):
    x = it.get('ids') or ([it['id']] if it.get('id') is not None else [])
    return [str(i) for i in x]


def reg_det(evdir, lab, key):
    L = open(f'{evdir}/reglabel_{lab}.txt').read().strip()
    return json.load(open(f'{RO}/runs/{L}/scenes/{key}.json'))['det']


def ca_viol(evdir, lab, key):
    try:
        return json.load(open(f'{evdir}/ca/{lab}/{key}.json'))['violations']
    except Exception:
        return None


def whitelisted(it, wl):
    return it.get('rule') == 'near_shaft_unconnected' and it.get('cat') in wl and float(it.get('d', 1e9)) <= wl[it['cat']] + 1e-6


def measures(det, viol, d12b_ids, wl, touched=None, base_det=None):
    """per-item counts; touched=None -> every entity counts (absolute mode, used for gold)"""
    T = None if touched is None else set(touched)
    m = {}
    def inb(dn, filt):   # entity ids already flagged for this item in BASE (inherited, not made by the candidate)
        if base_det is None: return set()
        return {i for it in base_det.get(dn, {}).get('items') or [] if filt is None or it.get('cls') == filt for i in ids_of(it)}
    bl, bs = inb('lamp_float', None), inb('f16_classes', 'STATIC_FLOAT')
    new = lambda it, B: not B or not set(ids_of(it)) <= B
    lf = det.get('lamp_float', {}).get('items') or []
    m['D15'] = sum(1 for it in lf if not whitelisted(it, wl) and (T is None or set(ids_of(it)) & T) and new(it, bl))
    m['D15_wl'] = sum(1 for it in lf if whitelisted(it, wl))
    sf = [it for it in det.get('f16_classes', {}).get('items') or [] if it.get('cls') == 'STATIC_FLOAT']
    m['D32'] = sum(1 for it in sf if (T is None or set(ids_of(it)) & T) and new(it, bs))
    gh = [it for it in det.get('w1_ground', {}).get('items') or [] if it.get('cls') in ('GROUND_HOLE', 'GROUND_BAY')]
    if base_det is not None:
        bh = [np.asarray(it['at'][:2], float) for it in base_det.get('w1_ground', {}).get('items') or [] if it.get('cls') in ('GROUND_HOLE', 'GROUND_BAY') and it.get('at')]
        gh = [it for it in gh if not it.get('at') or not any(np.linalg.norm(np.asarray(it['at'][:2], float) - b) < 3.0 for b in bh)]
    m['D44'] = len(gh)
    ri = det.get('road_intrusion', {}).get('items') or []
    th = None if viol is None else sum(1 for v in viol if v.get('check') == 'TRAJ_HIT')
    m['D02b_road'] = sum(1 for it in ri if it.get('kind') in ('bld_on_road', 'block_on_road'))
    m['D02b_sweep'] = th
    m['D02b'] = None if th is None else m['D02b_road'] + th
    vb = det.get('veg_blob', {})
    flat = None if d12b_ids is None else {i for t in d12b_ids for i in t}
    m['D12n'] = (vb.get('n_untmpl', 0) + vb.get('n_blob', 0) + len(d12b_ids)) if d12b_ids is not None else None
    c3 = [str(it.get('id')) for it in det.get('sv_crown360', {}).get('items') or []]
    m['D69b'] = None if flat is None else sum(1 for i in c3 if i in flat)
    return m


def ground_counts(g, rebuilt):
    """g = gt_extra g_<lab> dict; rebuilt = set of rebuilt ground ids (None -> gold pattern only)"""
    # GT1b (GROUND-2): candidate mode counts ONLY pieces the candidate created or changed (gt_extra rebuilt = new / geometry
    # changed vs BASE).  GT1 also counted every id matching the gold rebuilt-id pattern (~t ~rc ~md ~mk gr1_ gr3_), so pieces the BASE
    # (2g gfill ~t) already had were charged to the candidate.  Inherited pieces fall under the old rule (cand old <= base total).
    # Gold / absolute mode (rebuilt None) unchanged: gold pattern.
    mine = (lambda i: str(i) in rebuilt) if rebuilt is not None else GR_PAT
    out = {}
    for f in ('D42_74', 'D45', 'D46'):
        ids = g.get(f) or []
        out[f] = (sum(1 for i in ids if mine(i)), sum(1 for i in ids if not mine(i)))
    pr = g.get('EDGE_POKE_pairs') or []
    sl = {str(x) for p in pr for x in p}
    out['EDGE_POKE'] = (sum(1 for i in sl if mine(i)), sum(1 for i in sl if not mine(i))) if pr else (0, 0)
    d = g.get('D77')
    out['D77'] = (None, None) if d is None else (sum(1 for i in d if mine(i)), sum(1 for i in d if not mine(i)))
    return out
