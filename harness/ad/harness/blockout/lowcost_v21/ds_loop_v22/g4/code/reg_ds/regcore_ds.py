

from collections import Counter
from .io_ds import objects, module_of

def entity_ids(item, scene, detector='', by_string=None):
    if by_string is None:
        by_string = {str(i): i for i in objects(scene)}

    reference_id = detector in ('arm_miss_ref', 'wall_to_bld_ref', 'sv_side')
    candidates = []
    for field in ('entity_ids', 'ids', 'bld', 'blds', 'other', 'a', 'b'):
        value = item.get(field)
        if value is not None:
            candidates.extend(value if isinstance(value, (list, tuple)) else [value])
    if not reference_id and item.get('id') is not None:
        candidates.append(item['id'])
    if isinstance(item.get('oid'), int):
        i = item['oid']
        if 0 <= i < len(scene.get('objects', [])):
            candidates.append(scene['objects'][i].get('id'))
    if isinstance(item.get('src'), str) and item['src'].startswith('veh:'):
        candidates.append(item['src'][4:])
    found = []
    for value in candidates:
        if isinstance(value, (str, int)) and str(value) in by_string:
            oid = by_string[str(value)]
            if oid not in found:
                found.append(oid)
    return found

KIND_FIELDS = {
    'tree_bld': {'n_overlap': 'overlap', 'n_notch': 'notch'},
    'road_intrusion': {'n_bld': 'bld_on_road', 'n_block': 'block_on_road', 'n_ego': 'on_ego_path'},
    'veg_blob': {'n_untmpl': 'untmpl', 'n_blob': 'blob', 'n_env': 'env'},
}

def select_items(detector, result, field):
    items = result.get('entity_items', result.get('items', [])) or []
    if not field:
        return items
    if field in (result.get('entity_fields') or {}):
        return result['entity_fields'][field]
    if field.endswith('_AREA') and items:
        ids = []
        for item in items:
            for key in ('id', 'ids', 'entity_ids', 'other', 'a', 'b', 'blds'):
                value = item.get(key)
                if value is not None:
                    ids.extend(value if isinstance(value, (list, tuple)) else [value])
        if ids:
            return [dict(entity_ids=ids, _ds_weight=int(result.get(field, 0)), aggregate=field)]
    if field == 'n_entities':

        unique = {}
        for item in result.get('items', []):
            unique.setdefault(item.get('id'), item)
        return list(unique.values())
    kind = KIND_FIELDS.get(detector, {}).get(field)
    if kind:
        return [x for x in items if x.get('kind') == kind]
    tagged = [x for x in items if field in str(x.get('cls', x.get('code', ''))).split('+')]
    if tagged:
        return tagged

    if field.upper() == detector.upper() and result.get(field) == result.get('n'):
        return items

    return []

def case_view(case, det, scene, original_count):
    names = case.get('detector', [])
    if isinstance(names, dict):
        names = names.get('names', [])
    count, parts = original_count(dict(detector=names), det, scene, None)
    rows = []
    identity = {str(i): i for i in objects(scene)}
    for spec in names:
        name, _, fields = spec.partition(':')
        result = det.get(name) or {}
        if name.startswith('meta:') or result.get('n') is None:
            continue
        for field in fields.split('+') if fields else ['']:
            expected = int(result.get(field, 0)) if field else int(result['n'])
            selected = select_items(name, result, field)

            remaining = expected
            for item in selected:
                if remaining <= 0:
                    break
                weight = min(remaining, int(item.get('_ds_weight', 1)))
                if weight <= 0:
                    continue
                remaining -= weight
                ent = entity_ids(item, scene, name, identity)
                rows.append(dict(case=case['id'], detector=spec, field=field or None,
                                 entity=ent[0] if len(ent) == 1 else (ent or None),
                                 entities=ent, count=weight,
                                 at=None if name in ('arm_miss_ref', 'wall_to_bld_ref', 'road_break_ref') else item.get('at', item.get('xy')),
                                 evidence=item))
            residual = remaining
            if residual:
                rows.append(dict(case=case['id'], detector=spec, field=field or None,
                                 entity=None, entities=[], count=residual, at=None,
                                 reason='aggregate_or_unavailable_item_detail'))
    if count is not None and sum(x['count'] for x in rows) != count:
        raise ValueError('entity weights do not reproduce original case_count: ' + case['id'])
    return dict(count=count, parts=parts, severity=case.get('severity'), items=rows,
                missing_detectors=[s for s in names if not s.startswith('meta:') and
                                   (det.get(s.split(':')[0]) or {}).get('n') is None])

def gate_view(report, scene):
    rows = []
    identity = {str(i): i for i in objects(scene)}
    for item in report.get('violations', []):
        if item.get('severity') != 'gate':
            continue
        ent = entity_ids(item, scene, by_string=identity)
        rows.append(dict(case='gate:' + item['check'], entity=ent[0] if len(ent) == 1 else (ent or None),
                         entities=ent, count=1, at=(item.get('detail') or {}).get('xy'), evidence=item))
    counts = Counter()
    for row in rows:
        counts[row['case'][5:]] += row['count']
    if dict(counts) != {k: v for k, v in report.get('gates', {}).items() if v}:
        raise ValueError('check_all gate details/counts disagree')
    return rows

def incidence(rows):
    out = Counter()
    for row in rows:
        for entity in row['entities'] or [None]:
            out[(row['case'], entity)] += row['count']
    return out

def annotate(raw, scene, cases, original_count, gates=None):
    view = {c['id']: case_view(c, raw['det'], scene, original_count) for c in cases}
    return dict(scene=raw.get('scene'), sha=raw.get('sha'), cases=view,
                gates=gate_view(gates, scene) if gates is not None else [],
                modules={str(i): module_of(o) for i, o in objects(scene).items()})
