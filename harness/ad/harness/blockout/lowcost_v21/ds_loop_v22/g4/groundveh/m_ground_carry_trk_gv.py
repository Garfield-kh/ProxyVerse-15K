#!/usr/bin/env python
"""m_ground_carry_trk_gv (GROUNDVEH): track-box rule for the ground carry modules (m_ground_carry_ds / m_ground_carry3_ds).
Defect class VEH_SUNK (nuScenes 0399 f75: cars behind the island buried to the roof).  Root cause (measured): the carry
step shifts every GT-track box by (new ground - old ground) and KEEPS the old sink depth.  Where the old (lane input) ground is not the
vehicle's contact surface -- far / occluded parts of the 2g base surface ramp up to +5 m at 80 m on 0399 (road LiDAR there: -0.4 m) --
a box that sat correctly on the road (2g box bottom = road LiDAR = gold box bottom) was 'sunk' 1..6 m in the old ground, and carry
pushed it down by that much under the new (LiDAR-correct) ground.
Rule (generic, no scene ids):
  contact   = old ground under the box centre within CONTACT_TOL of the box bottom (bot - a0 >= -CONTACT_TOL): unchanged gold rule
              (same height above the local ground, hovering capped at TRACK_FLOAT).
  no contact= old ground more than CONTACT_TOL above the box bottom: the old surface is not where the vehicle stands, so it carries no
              information about its height -> the box keeps its own (sensor/track) height; only hovering over the NEW ground is landed to
              TRACK_FLOAT (as the gold rule does).  Never moves a box down for the old ground, never lifts it above its measured height.
Everything that is not a GT track is carried by the original module, unchanged (the track branch of the original is independent)."""
import numpy as np
CONTACT_TOL = 0.30     # = VEH_SUNK per-box sink threshold (about a wheel radius)


def wrap(GC):
    orig = GC.carry

    def carry(S, ref):
        G, FG = GC.G, GC.FG
        tr = [o for o in S['objects'] if FG.track(o) and not G.is_flat_poly(o)]
        keep = {id(o): [list(b['center']) for b in (o.get('boxes') or []) if 'center' in b] for o in tr}
        log = orig(S, ref)                                   # original module (non-track entities + its own track shift)
        Rn, Ro = GC.ground(S), GC.ground(ref)
        n_c = n_nc = n_land = 0; n_mv = 0
        for o in tr:
            bs = [b for b in o.get('boxes') or [] if 'center' in b]
            if not bs:
                continue
            for b, c0 in zip(bs, keep[id(o)]):
                b['center'] = list(c0)                           # undo the original track shift, redo by the rule above
            C = np.array([b['center'][:2] for b in bs], float); go, gn = Ro.ground_z(C), Rn.ground_z(C)
            for b, a0, a1 in zip(bs, go, gn):
                if not (np.isfinite(a0) and np.isfinite(a1)) or abs(a1 - a0) > GC.MAX_DZ:
                    continue
                bot = b['center'][2] - abs(float(b['size'][2])) / 2 if 'size' in b else None
                gap = (bot - a0) if bot is not None else 0.0
                if bot is None or gap >= -CONTACT_TOL:
                    dz = float(a1 - a0) - max(0.0, gap - GC.TRACK_FLOAT); n_c += 1
                else:
                    gnw = bot - a1; dz = -max(0.0, gnw - GC.TRACK_FLOAT); n_nc += 1; n_land += dz < -0.005
                if abs(dz) > 0.005:
                    b['center'] = [b['center'][0], b['center'][1], b['center'][2] + dz]; n_mv += 1
        log['track_boxes'] = n_mv
        log['gv_track'] = dict(rule='GROUNDVEH contact/no-contact', contact_tol=CONTACT_TOL, contact=n_c, no_contact=n_nc, no_contact_landed=int(n_land))
        return log
    return carry
