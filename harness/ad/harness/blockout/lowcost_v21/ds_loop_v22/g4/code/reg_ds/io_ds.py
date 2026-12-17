
import json
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path

def stamp():
    return datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

def backup(path):
    path = Path(path)
    if path.exists():
        suffix = datetime.now().strftime('%H%M')
        target = Path(str(path) + '.bak_g9_' + suffix)
        n = 1
        while target.exists():
            target = Path(str(path) + '.bak_g9_' + suffix + '.' + str(n))
            n += 1
        shutil.copy2(path, target)

def write_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup(path)
    path.write_text(value, encoding='utf-8')

def dump(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, default=_scalar) + '\n')

def _scalar(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    raise TypeError(type(value).__name__)

def read(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def copy_file(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    backup(dst)
    shutil.copy2(src, dst)

def objects(scene):

    from collections import Counter
    import hashlib
    rows=scene.get('objects', [])
    for obj in rows:
        oid=obj.get('id')
        if oid is not None and not isinstance(oid,(str,int)):
            raise ValueError('object id must be a string or integer')
    counts=Counter(str(o['id']) for o in rows if o.get('id') is not None)
    reserved=set(counts)
    repeated=Counter()
    out={}
    for obj in rows:
        oid=obj.get('id')
        if oid is None:
            continue
        if counts[str(oid)]==1:
            token=oid
        else:
            digest=hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]
            repeated[digest]+=1
            token='__ds_ambiguous_'+digest+'_'+str(repeated[digest])
            while token in reserved or token in out:
                token+='_'
        out[token]=obj
    return out

def module_of(obj):
    if obj is None:
        return 'unknown'
    if obj.get('src'):
        return str(obj['src'])
    p = obj.get('provenance')
    if isinstance(p, dict):
        for name in ('module', 'src', 'source'):
            if p.get(name):
                return str(p[name])
    return 'unknown'
