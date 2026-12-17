

import json, os, shutil, subprocess, sys, tempfile, uuid
import numpy as np, cv2
P = (__import__('os').environ['V2B_PROJ'])
V2C = f"{P}/code/blockout_gold/gold_seqrun_v20/v2far"; ORB = f"{P}/code/blockout_gold/gold_seqrun_v20/gold_new/render_gn_v2.py"
CHK = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/gold/rc/chk/blk_checks.py")
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
import pkg_adapter as PA
import blk_srv_free as S
import blk_srv_strictad2 as AD2
PA.OUTDOOR = dict(PA.OUTDOOR, physai=True)
S.C.ADAPTERS["physai"] = PA.make("physai")
_i2 = S.Server.__init__

def _init_physai(self, a):
    _i2(self, a)
    if self.adc is None and self.ds == "physai" and os.path.exists(f"{AD2.REF}/{self.key}/adref.json"):
        self.adc = AD2.AD.ADCheck(f"{AD2.REF}/{self.key}"); self.adc.set_init(self.sc0)
        self.ad0 = self.adc.check(self.sc0)[0]

S.Server.__init__ = _init_physai
_ev = S.Server.t_eval_scene

def _frames(scene_path, key, d, n, elev):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "B40_AUDIT_LOG")}
    r = subprocess.run([sys.executable, ORB, "--mode", "orbit", "--key", key, "--new", scene_path, "--out", d, "--n", str(n), "--elev", str(elev), "--new_name", f"elev {elev:g}"],
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, timeout=600)
    if r.returncode != 0 or not os.path.exists(f"{d}/orbit.mp4"):
        raise RuntimeError("orbit render failed: " + r.stdout[-400:])
    c = cv2.VideoCapture(f"{d}/orbit.mp4"); out = []
    for _ in range(n):
        ok, f = c.read()
        if not ok:
            break
        out.append(f)
    c.release(); return out

def _hints(self, scene):

    d = tempfile.mkdtemp(prefix=f"rch_{self.key}_", dir=os.environ.get("PV_LOCAL_DIR") or None)
    try:
        json.dump(scene, open(f"{d}/s.json", "w")); json.dump(self.sc0, open(f"{d}/s0.json", "w"))
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "B40_AUDIT_LOG")}; env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
        r = subprocess.run([((__import__('os').environ.get('PV_PY_MAIN') or 'python')), CHK, self.key, f"{d}/s.json", "--start", f"{d}/s0.json", "--tmp", f"{d}/p.json"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, timeout=180)
        txt = r.stdout.strip() if r.returncode == 0 else "GEOMETRY HINTS unavailable for this call"
        try:
            r2 = subprocess.run([((__import__('os').environ.get('PV_PY_MAIN') or 'python')), CHK.replace("gold/rc/chk/blk_checks.py", "gold/rfix/hints/blk_checks_v3.py"), self.key, f"{d}/s.json", "--start", f"{d}/s0.json", "--lean", "--tmp", f"{d}/p2.json"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, timeout=240)
            if r2.returncode == 0 and r2.stdout.strip():
                txt += "\n" + r2.stdout.strip()
        except Exception:
            pass
        return txt
    except Exception:
        return "GEOMETRY HINTS unavailable for this call"
    finally:
        shutil.rmtree(d, ignore_errors=True)

def t_eval_scene(self, scene, what, frame=0, mode="all", region=None, out=None):
    if what == "ad":
        txt, ims = _ev(self, scene, what, frame, mode, region, out)
        if not txt.startswith(("schema", "scene must")):
            txt += "\n" + _hints(self, scene)
        return txt, ims
    if what not in ("orbit", "solidtop"):
        return _ev(self, scene, what, frame, mode, region, out)
    if len(scene.get("frames", [])) != len(self.ref.sc["frames"]):
        return f"scene must keep the {len(self.ref.sc['frames'])} frames of the original scene.json unchanged", []
    bad = S.SCH.validate(scene)
    if bad:
        return f"schema problems: {bad[:5]}", []
    d = tempfile.mkdtemp(prefix=f"rc_{self.key}_", dir=os.environ.get("PV_LOCAL_DIR") or None)
    try:
        sp = f"{d}/scene.json"; json.dump(scene, open(sp, "w"))
        if what == "orbit":
            fs = _frames(sp, self.key, d, 4, 50.0)
            im = np.vstack([np.hstack(fs[:2]), np.hstack(fs[2:4])])
            txt = "orbit: 4 oblique views of the whole scene from 4 sides, solid shaded, people hidden, moving objects frozen mid-track"
        else:
            im = _frames(sp, self.key, d, 1, 85.0)[0]
            txt = "solidtop: near-vertical solid view of the whole scene, people hidden, moving objects frozen mid-track"
        return txt, [AD2.enc_wide(im, w=1920)]
    finally:
        shutil.rmtree(d, ignore_errors=True)

S.Server.t_eval_scene = t_eval_scene
sys.argv[0] = f"{V2C}/blk_srv_far.py"
import runpy
runpy.run_path(f"{V2C}/blk_srv_far.py", run_name="__main__")
