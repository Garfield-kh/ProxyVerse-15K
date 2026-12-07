

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import blk_srv_gv_in as GV
M = GV.M; PA, S, OC = M.PA, M.S, M.OC
MESH = ("adt", "lamar", "crocodl", "nym", "ego")
PA.OUTDOOR = dict(PA.OUTDOOR, **{d: False for d in MESH})
M.DS = tuple(M.DS) + MESH
_hard = os.environ.get("GVM_HARD")
for d in MESH:
    S.C.ADAPTERS[d] = type(f"GVM_{d}", (PA.PkgAdapter,), dict(ds=d))
    OC.HARD[d] = _hard.split(",") if _hard else list(OC.HARD["spatialvid"])

def _geo_hook():
    import json, subprocess, hashlib, tempfile
    A = f"{M.P}/code/blockout_gold/indoor_v30/add60"; PY = ((__import__('os').environ.get('PV_PY_RGBD') or 'python')); K = OC.O6Check
    _i, _c, _t = K.__init__, K.check, K.text
    def init(self, pkg, *a, **k):
        self._geo_key = os.path.basename(str(pkg).rstrip("/")); self._geo_sc = None; self._geo_cache = {}; _i(self, pkg, *a, **k)
    def check(self, sc, *a, **k):
        self._geo_sc = sc; return _c(self, sc, *a, **k)
    def text(self, r):
        t = _t(self, r)
        if os.environ.get("GEO_R", "1") == "0": return t
        try:
            sc = self._geo_sc; sc = json.load(open(sc)) if isinstance(sc, str) else sc; b = json.dumps(sc, default=S.jdef); h = hashlib.md5(b.encode()).hexdigest()
            if h not in self._geo_cache:
                with tempfile.NamedTemporaryFile("w", suffix=".json", dir=f"{A}/logs", delete=False) as f: f.write(b)
                try:
                    p = subprocess.run([PY if os.path.exists(PY) else sys.executable, f"{A}/geo_items.py", f.name, self._geo_key], capture_output=True, text=True, timeout=180, cwd=A)
                    self._geo_cache[h] = p.stdout.strip() if p.returncode == 0 else f"GEOMETRY HINTS: check failed: {p.stderr.strip()[-200:]}"
                finally: os.unlink(f.name)
            return t + "\n" + self._geo_cache[h]
        except Exception as e:
            return t + f"\nGEOMETRY HINTS: check failed ({type(e).__name__}: {str(e)[:200]})"
    K.__init__, K.check, K.text = init, check, text
_geo_hook()

if __name__ == "__main__":
    GV.G2.S.main()
