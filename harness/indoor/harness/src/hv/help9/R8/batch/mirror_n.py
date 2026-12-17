import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
# mirror_n.py WINLIST OUT.json : R8 batch = R8/mirror42.py (W404, logic unchanged) with the base of a window = e18w/WIN (batch windows have scene.json, no row.mp4), output e42w/n6m.
import sys, os, types
H = (V2B_HV)
m = types.ModuleType('base41'); m.base = lambda w: f'{H}/e18w/{w}' if os.path.exists(f'{H}/e18w/{w}/scene.json') else None
sys.modules['base41'] = m; os.environ['M42_OUT'] = f'{H}/e42w/n6m'
exec(compile(open(f'{H}/help9/R8/mirror42.py').read(), f'{H}/help9/R8/mirror42.py', 'exec'))
