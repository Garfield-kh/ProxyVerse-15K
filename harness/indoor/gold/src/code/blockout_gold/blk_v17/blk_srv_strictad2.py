

import base64, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blk_srv_strict
import blk_srv_free as S
import ad_check2 as AD

REF = f"{S.P}/blockout/gold/blk_v17_strictAD2/_adref"
_init0 = S.Server.__init__
_eval0 = S.Server.t_eval_scene

def enc_wide(im, w=1600, q=85):
    if im.shape[1] > w:
        im = cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()).decode()

def __init__(self, a):
    _init0(self, a)
    self.adc = None
    if self.ds in ("waymo", "nuscenes") and os.path.exists(f"{REF}/{self.key}/adref.json"):
        self.adc = AD.ADCheck(f"{REF}/{self.key}"); self.adc.set_init(self.sc0)
        self.ad0 = self.adc.check(self.sc0)[0]

def t_eval_scene(self, scene, what, frame=0, mode="all", region=None, out=None):
    if what == "ad":
        if self.adc is None:
            return "blk ad: not a driving scene (no AD reference)", []
        if len(scene.get("frames", [])) != len(self.ref.sc["frames"]):
            return f"scene must keep the {len(self.ref.sc['frames'])} frames of the original scene.json unchanged", []
        bad = S.SCH.validate(scene)
        if bad:
            return f"schema problems: {bad[:5]}", []
        r, img = self.adc.check(scene, image=True)
        return (self.adc.text(r) + "\n[start: " + self.adc.line(self.ad0)[4:] + "]\n" + AD.LEGEND), [enc_wide(img)]
    txt, ims = _eval0(self, scene, what, frame, mode, region, out)
    if what == "metrics" and self.adc is not None and not txt.startswith(("schema", "scene must", "object ")):
        try:
            txt += "\n" + self.adc.line(self.adc.check(scene)[0])
        except Exception as e:
            txt += f"\nAD: check failed ({type(e).__name__}: {str(e)[:200]})"
    return txt, ims

def t_ad_eval(self, scene=None, path=None):
    if self.adc is None:
        return json.dumps(None), []
    sc = scene if scene is not None else (json.load(open(path)) if path else self.sc0)
    r = self.adc.check(sc)[0]
    return json.dumps(dict(r, th=self.adc.th, text=self.adc.text(r)), default=S.jdef), []

S.Server.__init__ = __init__
S.Server.t_eval_scene = t_eval_scene
S.Server.t_ad_eval = t_ad_eval

if __name__ == "__main__":
    S.main()
