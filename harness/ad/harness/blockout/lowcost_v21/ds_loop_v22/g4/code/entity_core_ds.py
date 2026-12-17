
import copy
from collections import Counter
import numpy as np
from reg_ds.io_ds import objects, module_of
from reg_ds.regcore_ds import incidence

def bbox(obj):
    if obj is None:
        return None
    vertices = []
    if obj.get('poly'):
        p = np.asarray(obj['poly'], float)
        if p.ndim == 2 and p.shape[1] == 3:
            vertices.extend([p - [0, 0, float(obj.get('thickness') or 0)],
                             p + [0, 0, float(obj.get('height') or 0)]])

    for part in (obj.get('parts') or []) + (obj.get('boxes') or []):
        if 'center' not in part or 'size' not in part:
            continue
        c, s = np.asarray(part['center'], float), np.asarray(part['size'], float)
        r = np.asarray(part.get('R') or np.eye(3), float)
        e = np.abs(r) @ (np.abs(s) / 2)
        vertices.append(np.array([c - e, c + e]))
    if not vertices:
        return None
    v = np.concatenate(vertices)
    if not np.isfinite(v).all():
        return None
    return v.min(0), v.max(0)

def near(a, b, tolerance=0.3):
    return a is not None and b is not None and bool(np.all(a[0] - tolerance <= b[1]) and np.all(b[0] - tolerance <= a[1]))

def all_rows(view, gate_cases):
    return [item for cid, c in view['cases'].items() if cid in gate_cases for item in c['items']] + view.get('gates', [])

def revert_once(base, candidate, base_rows, candidate_rows, provenance=None):

    baseline, current = objects(base), objects(candidate)
    base_groups, current_groups = {}, {}
    for identity, obj in baseline.items():
        base_groups.setdefault(str(obj['id']), []).append(identity)
    for identity, obj in current.items():
        current_groups.setdefault(str(obj['id']), []).append(identity)
    bcounts, counts = incidence(base_rows), incidence(candidate_rows)
    bad = {pair for pair, n in counts.items() if n > bcounts[pair]}
    drop, restore, events = set(), set(), []
    provenance = provenance or {}
    removed_boxes = {i: bbox(o) for i, o in baseline.items() if i not in current}
    anchors = {i: bbox(current.get(i) or baseline.get(i)) for _, i in bad if i is not None}
    processed = set()
    def record(action, oid, case, trigger):
        obj = current.get(oid) or baseline.get(oid)
        events.append(dict(action=action, entity=oid, case=case, trigger=trigger,
                           module=provenance.get(oid, module_of(obj)),
                           src=(obj or {}).get('src'), provenance=(obj or {}).get('provenance')))
    for row in candidate_rows:
        for oid in row['entities'] or [None]:
            if (row['case'], oid) not in bad:
                continue
            if oid is not None:
                if (row['case'], oid) in processed:
                    continue
                processed.add((row['case'], oid))
            if oid is not None and oid in current and oid not in baseline:
                raw = str(current[oid]['id'])
                if raw in base_groups and (len(base_groups[raw]) > 1 or len(current_groups[raw]) > 1):
                    drop.update(current_groups[raw])
                    restore.update(base_groups[raw])
                    for member in base_groups[raw]:
                        record('restore_ambiguous_group', member, row['case'], oid)
                else:
                    drop.add(oid)
                    record('drop', oid, row['case'], oid)
            elif oid is not None and oid in baseline and current.get(oid) != baseline[oid]:
                restore.add(oid)
                record('restore', oid, row['case'], oid)

            anchor = anchors.get(oid)
            if anchor is None and row.get('at') is not None:
                point = np.asarray(row['at'], float)
                if len(point) >= 2 and np.isfinite(point[:2]).all():

                    anchor = (point[:2], point[:2]) if len(point) == 2 else (point[:3], point[:3])
            if anchor is not None:
                for removed, bb in removed_boxes.items():
                    if bb is not None and len(anchor[0]) == 2:
                        bb = (bb[0][:2], bb[1][:2])
                    if near(anchor, bb):
                        restore.add(removed)
                        record('restore_support', removed, row['case'], oid)
    if not drop and not restore:
        return copy.deepcopy(candidate), []
    out = copy.deepcopy(candidate)
    out['objects'] = [copy.deepcopy(baseline[oid]) if oid in restore else copy.deepcopy(obj)
                      for oid, obj in current.items() if oid not in drop]
    out['objects'].extend(copy.deepcopy(o) for oid, o in baseline.items() if oid in restore and (oid not in current or oid in drop))
    seen = set()
    unique = []
    for event in events:
        sig = (event['action'], event['entity'], event['case'], event['trigger'])
        if sig not in seen:
            seen.add(sig)
            unique.append(event)
    return out, unique

def retention(base, before, after):
    b, f, a = objects(base), objects(before), objects(after)
    added = {i for i in f if i not in b}
    modified = {i for i in f if i in b and f[i] != b[i]}
    removed = set(b) - set(f)
    kept_new = sum(i in a and a[i] == f[i] for i in added)
    changed = added | modified
    kept = sum(i in a and a[i] == f[i] for i in changed)
    return dict(non_base_entities=len(changed), non_base_entities_kept=kept,
                non_base_kept_pct=100 * kept / len(changed) if changed else None,
                added=len(added), added_kept=kept_new, modified=len(modified),
                removed=len(removed), removals_kept=len(removed - set(a)))
