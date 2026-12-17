
from _ds_input_policy import is_allowed_ds_input, default_ds_staging
import json
from pathlib import Path
import sys

def ds_file(path, root=None):
    p = Path(path).resolve(strict=True)
    if not is_allowed_ds_input(path):
        raise ValueError('GOLD data is forbidden: supply DS input')
    if root is not None and Path(root).resolve() not in p.parents:
        raise ValueError('evidence escapes DS materials directory')
    return p

def materials(staging, key):
    if staging is None:
        staging = default_ds_staging()
    if not staging:
        raise ValueError('--staging or DS_STAGING is required')
    if not key or Path(key).name != key or key in ('.', '..'):
        raise ValueError('key must be a single path component')
    root = ds_file(staging)
    return ds_file(root / key / 'materials', root)

def label_files(staging, key):
    mat = materials(staging, key)
    labels = ds_file(mat / 'labels', mat)
    paths = [ds_file(p, mat) for p in sorted(labels.glob('*/objects_gt.json'))]
    if not paths:
        raise FileNotFoundError('DS label evidence unavailable')
    return paths

def entity_view(scene, hits, code):

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from reg_ds.regcore_ds import entity_ids, incidence
    rows = []
    for hit in hits:
        ids = entity_ids(hit, scene)
        rows.append(dict(case=code, detector=code, field=None,
                         entity=ids[0] if len(ids) == 1 else (ids or None),
                         entities=ids, count=1, at=hit.get('at', hit.get('xy')), evidence=hit))
    return dict(items=rows, item_count=len(hits),
                incidence=[dict(case=c, entity=e, count=n) for (c, e), n in incidence(rows).items()])

def write_entities(out, module, before, after, before_hits, after_hits, code, changes):
    from reg_ds.io_ds import objects, module_of
    from entity_core_ds import retention
    b, a = objects(before), objects(after)
    changed = [i for i in dict.fromkeys([*b, *a]) if b.get(i) != a.get(i)]
    result = dict(module=module, code=code, observational=True,
                  before=entity_view(before, before_hits, code),
                  after=entity_view(after, after_hits, code),
                  changed_entities=[dict(entity=i, module=module,
                       source_module=module_of(b.get(i) or a.get(i)),
                       action='add' if i not in b else 'remove' if i not in a else 'modify') for i in changed],
                  retention=retention(before, after, after), changes=changes)
    with (Path(out) / (module + '_entities.json')).open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def preserve_source_entities(source, original, result):

    if original == result:
        return source
    assert {k: v for k, v in original.items() if k != 'objects'} == {k: v for k, v in result.items() if k != 'objects'}
    dec = json.JSONDecoder()

    def ws(i):
        while i < len(source) and source[i].isspace():
            i += 1
        return i
    i = ws(0) + 1
    while True:
        key, end = dec.raw_decode(source, ws(i))
        i = ws(end)
        assert source[i] == ':'
        start = ws(i + 1)
        if key == 'objects':
            break
        _, i = dec.raw_decode(source, start)
        i = ws(i)
        assert source[i] == ','
        i += 1
    assert source[start] == '['
    i = ws(start + 1)
    raw = {}
    while source[i] != ']':
        obj, end = dec.raw_decode(source, i)
        raw.setdefault(obj.get('id'), []).append((obj, source[i:end]))
        i = ws(end)
        if source[i] == ',':
            i = ws(i + 1)
        else:
            assert source[i] == ']'
    end = i + 1
    encoded = []
    for obj in result['objects']:
        choices = raw.get(obj.get('id'), [])
        match = next((j for j, old in enumerate(choices) if old[0] == obj), None)
        encoded.append(choices.pop(match)[1] if match is not None else json.dumps(obj, separators=(',', ':'), ensure_ascii=False, allow_nan=False))
    return source[:start] + '[' + ','.join(encoded) + ']' + source[end:]

def tag_changes(before, after, module):

    from reg_ds.io_ds import objects
    old = objects(before)
    result = []
    for identity, obj in objects(after).items():
        if old.get(identity) == obj:
            result.append(obj)
        else:
            updated = dict(obj, src=module)
            if obj.get('src') and obj['src'] != module:
                updated['ds_previous_src'] = obj['src']
            result.append(updated)
    return dict(after, objects=result)
