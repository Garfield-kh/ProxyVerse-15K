

import json, os, sys, time
P = (__import__('os').environ['V2B_PROJ'])
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
import blk_srv_strictad2 as AD2
import blk_srv_free as S
import pkg_adapter as PA
sys.path.insert(0, HERE)
import o6_check as OC

O6 = f"{P}/blockout/gold_seqrun_v20/other6_v22"
PA.ST = f"{O6}/_staging"
PA.OUTDOOR = dict(PA.OUTDOOR, dronescapes=True, spatialvid=True, dl3dv=False)
DS = ("dronescapes", "spatialvid", "dl3dv")
for ds in DS:
    S.C.ADAPTERS[ds] = type(f"O6_{ds}", (PA.PkgAdapter,), dict(ds=ds))

_init1 = S.Server.__init__
_eval1 = S.Server.t_eval_scene

def __init__(self, a):
    _init1(self, a)
    if self.ds in DS:
        self.adc = OC.O6Check(f"{O6}/_staging/{self.key}", self.ds); self.adc.set_init(self.sc0); self.ad0 = self.adc.r0
        self.oc_fast = (self.adc.secs0 or 99) < 20
        print(f"[o6] {self.key}: start checks {self.adc.line(self.ad0)} ({self.adc.secs0:.1f} s, metrics line {'on' if self.oc_fast else 'off'})",
              file=sys.stderr, flush=True)

def t_eval_scene(self, scene, what, frame=0, mode="all", region=None, out=None):
    if self.ds in DS and what == "ad":
        if len(scene.get("frames", [])) != len(self.ref.sc["frames"]):
            return f"scene must keep the {len(self.ref.sc['frames'])} frames of the original scene.json unchanged", []
        bad = S.SCH.validate(scene)
        if bad:
            return f"schema problems: {bad[:5]}", []
        r, img = self.adc.check(scene, image=True)
        return (self.adc.text(r) + "\n[start: " + self.adc.line(self.ad0)[4:] + "]\n" + OC.LEGEND), [AD2.enc_wide(img)]
    if self.ds in DS and what == "metrics":
        adc, self.adc = self.adc, None
        try:
            txt, ims = _eval1(self, scene, what, frame, mode, region, out)
        finally:
            self.adc = adc
        if not txt.startswith(("schema", "scene must", "object ")):
            if self.oc_fast:
                try:
                    txt += "\n" + adc.line(adc.check(scene)[0])
                except Exception as e:
                    txt += f"\nOC: check failed ({type(e).__name__}: {str(e)[:200]})"
            else:
                txt += "\nOC: (outdoor checks are slow on this scene: run ./blk ad scene.json)"
        return txt, ims
    return _eval1(self, scene, what, frame, mode, region, out)

def t_ad_eval(self, scene=None, path=None):
    sc = scene if scene is not None else (json.load(open(path)) if path else self.sc0)
    r = self.adc.check(sc)[0]
    return json.dumps(dict(r, th=self.adc.th, text=self.adc.text(r)), default=S.jdef), []

S.Server.__init__ = __init__
S.Server.t_eval_scene = t_eval_scene
S.Server.t_ad_eval = t_ad_eval

if os.environ.get("V2B_HD", "1") == "1":
    import json as _json, subprocess as _sp, tempfile as _tf, threading as _th
    import numpy as _np
    C = S.C; _HD = os.path.join(HERE, "gpu_render_o6_serve.py")
    _W = {"p": None, "lock": _th.Lock()}; _RGB = {}

    def _hd_render(sc, frames, scale, nproc=1, threads=8, tag="r"):
        frames = sorted(set(int(f) for f in frames))
        if not frames:
            return {}
        tmp = _tf.mkdtemp(prefix=f"hg_{tag}_", dir="/tmp"); sp = f"{tmp}/scene.json"; _json.dump(sc, open(sp, "w"))
        with _W["lock"]:
            p = _W["p"]
            if p is None or p.poll() is not None:
                gl = [g for g in os.environ.get("HG_TORCH_GPUS", "0").split(",") if g.strip()]
                e = dict(os.environ, CUDA_VISIBLE_DEVICES=gl[os.getpid() % len(gl)], OMP_NUM_THREADS="2")
                p = _W["p"] = _sp.Popen([C.TORCH_PY, _HD], stdin=_sp.PIPE, stdout=_sp.PIPE, stderr=open(f"/tmp/hg_hd_{os.getpid()}.log", "a"), text=True, env=e)
            p.stdin.write(_json.dumps(dict(scene=sp, out=tmp, scale=scale, frames=frames)) + "\n"); p.stdin.flush()
            r = p.stdout.readline().strip()
        if r != "ok":
            raise RuntimeError(f"hd render worker failed: {r[:400]}")
        out = {}
        for f in frames:
            z = _np.load(f"{tmp}/{f:04d}.npz"); d = _np.abs(z["depth"]); out[f] = (d, z["idx"])
            _RGB[id(d)] = (d, z["rgb"][..., ::-1].copy())
        while len(_RGB) > 48:
            _RGB.pop(next(iter(_RGB)))
        _sp.run(["rm", "-rf", tmp])
        return out

    C.render_passes = _hd_render
    _shade0 = S.Server.shade

    def _shade(self, dep, idx, fr, scale, by_id=False):
        hit = _RGB.get(id(dep))
        if not by_id and hit is not None and hit[0] is dep and hit[1].shape[:2] == dep.shape:
            return hit[1].copy()
        return _shade0(self, dep, idx, fr, scale, by_id)

    S.Server.shade = _shade

if __name__ == "__main__":
    S.main()
