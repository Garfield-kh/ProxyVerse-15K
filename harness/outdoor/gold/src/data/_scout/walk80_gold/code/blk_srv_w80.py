

import os, sys
SRV = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/outdoor_gold_v27/srv_og2")
sys.path.insert(0, SRV); os.chdir(SRV)
import blk_srv_og2 as G2
import blk_srv_o6 as M
D = (__import__('os').environ['V2B_PROJ'] + "/data/_scout/walk80_gold/teacher")
M.O6 = D
G2.X.PA.ST = f"{D}/_staging"; M.PA.ST = f"{D}/_staging"
M._HD = (__import__('os').environ['V2B_PROJ'] + "/data/_scout/walk80_gold/code/gpu_render_o6_serve_w138.py")
assert M.PA.ST.endswith("walk80_gold/teacher/_staging")

import json as _j, subprocess as _sp, tempfile as _tf
_R30 = (__import__('os').environ['V2B_PROJ'] + "/data/_scout/walk80_gold/code/cov60.py"); _PYO = ((__import__('os').environ.get('PV_PY_MAIN') or 'python')); _SU = (__import__('os').environ['V2B_PROJ'] + "/data/_scout/walk_scaleup/up:" + __import__('os').environ['V2B_PROJ'] + "/data/_downloads/outdoor5000_sample/lt/up:" + __import__('os').environ['V2B_PROJ'] + "/data/_scout/walk5min/up")

import socket as _so, time as _ti
class _NoBld(Exception): pass
_DG = (__import__('os').environ['V2B_PROJ'] + "/data/_scout/walk80_gold/q60/_diag")
def _best_gpu():
    try:
        cards = _j.load(open(f"{_DG}/cov_cards.json")).get(_so.gethostname())
        if not cards: return None
        rows = [x.split(",") for x in _sp.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()]
        return str(max(((int(a), int(b)) for a, b in rows if int(a) in cards), key=lambda x: x[1])[0])
    except Exception as e:
        print(f"[cov] card pick failed, using inherited card: {type(e).__name__}: {e}", file=sys.stderr, flush=True); return None
def _chk(self, name, script, sc_path, env):
    t = self.key.split("skt-")[-1]; why = ""
    for attempt in (1, 2):
        e = dict(env); g = _best_gpu()
        if g is not None: e["CUDA_VISIBLE_DEVICES"] = g
        r = _sp.run([_PYO, script, sc_path, t], capture_output=True, text=True, timeout=180, env=e)
        L = (r.stdout or "").strip().splitlines()
        if r.returncode == 0 and L:
            try: return _j.loads(L[-1])
            except ValueError as x: why = f"bad json: {x}"
        else: why = f"rc={r.returncode}"
        os.makedirs(f"{_DG}/cov_err", exist_ok=True); ep = f"{_DG}/cov_err/{t}_{name}_{int(_ti.time())}_{attempt}.err"
        with open(ep, "w") as f: f.write(f"card={e.get('CUDA_VISIBLE_DEVICES')} {why}\n--- stdout\n{(r.stdout or '')[-2000:]}\n--- stderr\n{r.stderr or ''}")
        S = [x for x in (r.stderr or "").strip().splitlines() if x.strip()]
        why = f"{why}, card {e.get('CUDA_VISIBLE_DEVICES')}, {S[-1][:140] if S else 'no stderr'}; stderr {os.path.basename(ep)}"
    raise RuntimeError(why)
def _cov(self, sc):
    with _tf.NamedTemporaryFile("w", suffix=".json", delete=False) as f: _j.dump(sc, f)
    try:
        return _chk(self, "r30", _R30, f.name, dict(os.environ, SD_T_ROOTS=_SU, PYTHONDONTWRITEBYTECODE="1"))
    finally: os.remove(f.name)

_R3X = (__import__('os').environ['V2B_PROJ'] + "/data/_scout/walk80_gold/code/cov60b.py"); _RV = (__import__('os').environ['V2B_PROJ'] + "/data/_scout/walk80_gold/q60/r_items/road_vlm")
def _r3x(self, sc):
    t = self.key.split("skt-")[-1]
    with _tf.NamedTemporaryFile("w", suffix=".json", delete=False) as f: _j.dump(sc, f)
    try:
        c = _chk(self, "r3x", _R3X, f.name, dict(os.environ, SD_T_ROOTS=_SU, PYTHONDONTWRITEBYTECODE="1"))
    finally: os.remove(f.name)
    L = []
    if c.get("r31a") is not None and c["r31a_nf"] >= 5: L.append(f"R31 road: {c['r31a'] * 100:.0f}% of the photo's road pixels are not rendered as road or pavement (earlier gold: median 7%, P90 26%). Worst frames: {c['r31a_f']}.")
    rv = f"{_RV}/{t}.json"
    if c.get("r31b") and c["road_px"] < 0.02 and os.path.exists(rv) and _j.load(open(rv)).get("road"): L.append(f"R31 road (snow or unmarked): the camera travels along a road, but under the camera the scene is not road or pavement in {c['r31b'] * 100:.0f}% of the road frames, e.g. {c['r31b_f']}. If the photo shows a drivable lane, build it as category road with its real edges and curve.")
    L.append(f"R32 skyline: on average the scene's top edge is {c['r32s'] * 100:.1f}% of the image height below the photo's skyline (earlier gold: median 1.5%, P90 5.1%). Worst frames: {c['r32s_f']}. Compare with the photo: distant hills, tree lines and buildings behind the street belong in the scene as closed, named geometry.")
    if c.get("r33_max") and c["r33_max"] > 0.05: L.append(f"R33 near structure: up to {c['r33_max'] * 100:.0f}% of an image is a building or wall nearer than 25 m in the photo but terrain, vegetation or nothing in the scene (earlier gold: P90 14%). Frames: {[x['f'] for x in c['r33_worst']]}. Build the real structure (garage, wall, stairs) there.")
    return "\n" + " ".join(L) + " (report, not a gate)"
_ev0 = M.S.Server.t_eval_scene
def _ev(self, scene, what, frame=0, mode="all", region=None, out=None):
    txt, ims = _ev0(self, scene, what, frame, mode, region, out)
    if what != "ad" or str(txt).startswith(("schema", "scene must")): return txt, ims
    try:
        if not hasattr(self, "_cov0"): self._cov0 = _cov(self, self.sc0)
        if self._cov0.get("miss_mean") is None: raise _NoBld
        c = _cov(self, scene); w = "; ".join(f"f{x['frame']} {x['miss'] * 100:.0f}% (columns {', '.join(str(i) for i, v in enumerate(x['cols']) if v >= 0.08) or 'spread'})" for x in c["worst"])
        txt += (f"\nR30 building coverage (report, not a gate): {c['miss_mean'] * 100:.0f}% of the photo's building pixels are not rendered as a building (start {self._cov0['miss_mean'] * 100:.0f}%; earlier gold: median 17%, P90 65%). "
                f"Worst frames: {w} (image columns 0-9). Compare those frames with the photo and build what is missing as closed blocks, or say why it is not a building.")
    except _NoBld: pass
    except Exception as e: txt += f"\nR30 check failed: {type(e).__name__}: {str(e)[:240]}"
    try: txt += _r3x(self, scene)
    except Exception as e: txt += f"\nR31-33 check failed: {type(e).__name__}: {str(e)[:240]}"

    try:
        _t = self.key.split('skt-')[-1]; _pmd = (__import__("os").environ["V2B_PROJ"] + '/data/_scout/people_miss_v33')
        if os.path.exists(f'{_pmd}/tile/{_t}.npz'):
            with _tf.NamedTemporaryFile('w', suffix='.json', delete=False) as f: _j.dump(scene, f)
            try: _r = _sp.run([((__import__("os").environ.get("PV_PY_RGBD") or "python")), f'{_pmd}/code/pm_det.py', f.name, _t], capture_output=True, text=True, timeout=120, env=dict(os.environ, OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')); c = _j.loads(_r.stdout.strip().splitlines()[-1])
            finally: os.remove(f.name)
            b = c['by']; w = '; '.join(f"f{x['frame']} {x['hit']}/{x['photo']}" for x in c['worst'])
            txt += (f"\nR34 people coverage (report, not a gate): {c['miss'] * 100:.0f}% of the photo's people are not rendered as a person (taller than 40 px: {c['miss40'] * 100:.0f}%; earlier gold: median 25%, P90 65%). near {b['near'][0]}/{b['near'][1]}, mid {b['mid'][0]}/{b['mid'][1]}, far {b['far'][0]}/{b['far'][1]}, tiny {b['tiny'][0]}/{b['tiny'][1]}; low poses {c['low'][0]}/{c['low'][1]}. Worst frames (rendered/photo): {w}. Never delete a person who is in the photo.")
    except Exception as e: txt += f"\nR34 people coverage: check failed ({type(e).__name__})"

    try:
        if os.path.exists(f'{_pmd}/tile_v/{_t}.npz'):
            with _tf.NamedTemporaryFile('w', suffix='.json', delete=False) as f: _j.dump(scene, f)
            try: _r = _sp.run([((__import__("os").environ.get("PV_PY_RGBD") or "python")), f'{_pmd}/code/veh_det.py', f.name, _t], capture_output=True, text=True, timeout=120, env=dict(os.environ, OMP_NUM_THREADS='2', SD_T_ROOTS=_SU, PYTHONDONTWRITEBYTECODE='1')); c = _j.loads(_r.stdout.strip().splitlines()[-1])
            finally: os.remove(f.name)
            if c['photo']:
                b = c['by']; w = '; '.join(f"f{x['frame']} {x['hit']}/{x['photo']}" for x in c['worst'])
                txt += (f"\nR35 vehicle coverage (report, not a gate): {c['miss'] * 100:.0f}% of the photo's cars / buses / trucks are not rendered as a vehicle (earlier gold: median 16%, P90 59%). near {b['near'][0]}/{b['near'][1]}, mid {b['mid'][0]}/{b['mid'][1]}, far {b['far'][0]}/{b['far'][1]}. Worst frames: {w}. Other way: {c['unsupported'] * 100 if c['unsupported'] is not None else 0:.0f}% of the visible model vehicle frames have no vehicle in the photo there (earlier gold: median 13%, P90 36%); phantom tracks: {[x[0] for x in c['phantoms']]}.")
    except Exception as e: txt += f"\nR35 vehicle coverage: check failed ({type(e).__name__})"
    return txt, ims
M.S.Server.t_eval_scene = _ev

if __name__ == "__main__":
    G2.S.main()
