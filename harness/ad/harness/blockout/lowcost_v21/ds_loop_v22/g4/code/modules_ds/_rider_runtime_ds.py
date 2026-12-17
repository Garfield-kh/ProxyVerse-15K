

from _ds_input_policy import (is_allowed_ds_input, default_ds_staging,
                              is_ds_code_path)
import argparse
import json
import ast
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import sys
from _class_io_ds import ds_file, materials, label_files

_STAGING_TOKENS = ('gold_seqrun', 'gold_new', 'blockout_gold')

def legacy_staging_path(value):
    return isinstance(value, str) and any(x in value.lower() for x in _STAGING_TOKENS)

def staging_value(value, staging):
    if legacy_staging_path(value) and '/_staging' in value:
        return str(staging) + value.split('/_staging', 1)[1]
    return value

def attribute_votes(rows):

    votes = {}
    for obj in rows:
        sid = str(obj.get('src_id') or obj.get('id'))
        by_frame = votes.setdefault(sid, {})
        for track in obj.get('track', []):
            attrs = set(track.get('attr', []))
            if attrs.intersection(('cycle.with_rider', 'cycle.without_rider')):
                by_frame.setdefault(str(track['f']), set()).update(attrs)
    return {sid: {'with_rider': sum('cycle.with_rider' in a for a in frames.values()),
                  'without_rider': sum('cycle.without_rider' in a for a in frames.values())}
            for sid, frames in votes.items() if frames}

def write_attribute_cache(staging, key, output):
    paths = label_files(staging, key)
    rows = [obj for path in paths for obj in json.loads(path.read_text())]
    cache = Path(output).parent / 'ds_rider_attributes.json'
    with cache.open('x') as stream:
        json.dump(attribute_votes(rows), stream)
    return str(cache)

class BindStaging(ast.NodeTransformer):
    def visit_Assign(self, node):
        self.generic_visit(node)
        node.value = ast.Call(ast.Name('_ds_bind_staging', ast.Load()), [node.value], [])
        return node

    def visit_AnnAssign(self, node):
        self.generic_visit(node)
        if node.value is not None:
            node.value = ast.Call(ast.Name('_ds_bind_staging', ast.Load()), [node.value], [])
        return node

def compile_bound(source, filename):
    tree = BindStaging().visit(ast.parse(source, filename=filename))
    return compile(ast.fix_missing_locations(tree), filename, 'exec')

class BoundLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname, path, bind):
        super().__init__(fullname, path)
        self.bind = bind

    def get_code(self, fullname):
        return compile_bound(self.get_data(self.path), self.path)

    def exec_module(self, module):
        module.__dict__['_ds_bind_staging'] = self.bind
        super().exec_module(module)

class BoundFinder(importlib.abc.MetaPathFinder):
    def __init__(self, bind, script):
        self.bind, self.script = bind, script

    def find_spec(self, fullname, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            origin = spec.origin or ''
            if '/code/blockout_gold/' in origin or Path(origin).parent == self.script.parent:
                spec.loader = BoundLoader(fullname, origin, self.bind)
                return spec
        return None

def guard(event, args):
    if event in ('subprocess.Popen', 'os.system', 'os.posix_spawn', 'os.fork'):
        raise PermissionError('rider worker may not start unaudited subprocesses')
    if event not in ('open', 'os.listdir', 'os.scandir', 'glob.glob', 'glob.glob/2') or not args:
        return
    raw = args[0]
    if not isinstance(raw, (str, bytes, os.PathLike)):
        return
    code = is_ds_code_path(raw, ('.py', '.pyc', '.so'))
    if event == 'open' and code:
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        if not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            return
    elif is_allowed_ds_input(raw):
        return
    if event in ('os.listdir', 'os.scandir') and is_ds_code_path(Path(os.fsdecode(raw)) / '__init__.py'):
        return
    raise PermissionError('rider worker blocked GOLD data access')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--script', required=True)
    ap.add_argument('--staging', default=default_ds_staging())
    ap.add_argument('--key', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    staging = ds_file(a.staging)
    materials(staging, a.key)
    base = ds_file(a.base)
    script = Path(a.script).resolve(strict=True)
    if script.suffix != '.py' or not is_allowed_ds_input(a.script):
        raise ValueError('rider dependency must be CODE, never GOLD scene data')
    source = script.read_bytes()
    attribute_cache = write_attribute_cache(staging, a.key, a.out)
    def bind(value):
        if isinstance(value, str) and legacy_staging_path(value) and Path(value).name == 'nus_cycle_attr.json':
            return attribute_cache
        if isinstance(value, str) and legacy_staging_path(value) and Path(value).name == 'rider_h_ref.json':
            cache = Path(__file__).resolve().parents[2] / 'g11/ds_rider_height_dev.json'
            return str(ds_file(cache))
        return staging_value(value, staging)
    sys.dont_write_bytecode = True
    sys.meta_path.insert(0, BoundFinder(bind, script))
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), '--key', a.key, '--base', str(base), '--out', a.out, '--select', 'all']
    sys.addaudithook(guard)
    exec(compile_bound(source, str(script)), dict(__name__='__main__', __file__=str(script),
         __package__=None, _ds_bind_staging=bind))

if __name__ == '__main__':
    main()
