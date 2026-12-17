

import argparse, json, os, sys, time, glob
import numpy as np, cv2, torch
P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/blockout_gold/gold_v2_bld/v3/exp_v24/photo_consistency")
import photo_check as PC
def _seq_dir(ds, c, P=None):   # sequence label pack: labels/<ds>/<seq> (production layout) or $PV_SEQ_LABELS (default labels/_seqrun_v19)/<ds>/<seq>
    P = P or os.environ['V2B_PROJ']; a = f"{P}/labels/{ds}/{c}"
    return a if os.path.isdir(a) else (os.environ.get('PV_SEQ_LABELS') or f"{P}/labels/_seqrun_v19") + f"/{ds}/{c}"
GR = PC.GR
R = f"{P}/blockout/gold_seqrun_v20/gold_new/rounds"; MV = f"{P}/labels/_multiview_v24"
SEG = (__import__('os').environ['PV_CKPT'] + "/segformer-b5-cityscapes")
N_FR = 8; MISS_M2 = 100.0; ORI_ANG, ORI_PX = 30.0, 5000; D_REF = 0.05

def scene_of(k):
    for f in (f"{R}/FINAL121_SV/{k}/inputs_sv.json", f"{R}/FINAL121_teacherb/{k}/inputs.json"):
        if os.path.exists(f) and json.load(open(f)).get("new"):
            return json.load(open(f))["new"]
    raise FileNotFoundError(k)

class PhotoSV:
    def __init__(self):
        self.moge = None; self.seg = None

    def load(self):
        if self.moge is None:
            from moge.model.v2 import MoGeModel
            from transformers import SegformerForSemanticSegmentation
            self.moge = MoGeModel.from_pretrained(PC.CKPT).to("cuda").eval()
            self.seg = SegformerForSemanticSegmentation.from_pretrained(SEG).to("cuda").eval().half()

    def segment(self, im):
        H, W = im.shape[:2]; x = torch.from_numpy(im).cuda().permute(2, 0, 1)[None].float() / 255
        x = (x - torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
        s = 2048 / W; x = torch.nn.functional.interpolate(x, (int(round(H * s / 32) * 32), 2048), mode="bilinear", align_corners=False).half()
        with torch.no_grad():
            lg = self.seg(pixel_values=x).logits.float().softmax(1) + self.seg(pixel_values=x.flip(3)).logits.float().softmax(1).flip(3)
            lg = torch.nn.functional.interpolate(lg, (H, W), mode="bilinear", align_corners=False)
        return lg.argmax(1)[0].byte().cpu().numpy()

    def get(self, k, ch, c, cache):
        cp = f"{cache}/{k}/{ch}.npz"
        if os.path.exists(cp):
            z = np.load(cp, allow_pickle=True); return {kk: z[kk] for kk in z.files}
        self.load(); ds, clip = k.split("_", 1); fr = c["frames"]
        cand = [x["f"] for x in fr if abs(x.get("dt_s", 0)) <= 0.05 and not x.get("missing")] or [x["f"] for x in fr]
        best = {}
        for f in cand:
            kk = fr[f].get("token") or fr[f].get("cam_ts") or ("f", f)
            if kk not in best or abs(fr[f].get("dt_s", 0)) < abs(fr[best[kk]].get("dt_s", 0)):
                best[kk] = f
        cand = sorted(best.values()); frames = [cand[i] for i in np.unique(np.round(np.linspace(0, len(cand) - 1, min(N_FR, len(cand)))).astype(int))]
        W0, H0 = c["W"], c["H"]; K = np.array(c["K"], float); Wt = PC.WORK_W; Ht = round(H0 * Wt / W0); sx, sy = Wt / W0, Ht / H0
        D, N, S, L, FIT, MSK = [], [], [], [], [], []
        for f in frames:
            im = cv2.imread(f"{MV}/{ds}/{clip}/cams/{ch}/{f:05d}.jpg")[:, :, ::-1].copy(); assert im.shape[:2] == (H0, W0), (im.shape, W0, H0)
            fov = float(np.degrees(2 * np.arctan(W0 / 2 / K[0, 0])))
            with torch.no_grad():
                o = self.moge.infer(torch.from_numpy(im).cuda().permute(2, 0, 1).float() / 255, fov_x=fov)
            d = o["depth"].float().cpu().numpy(); m = o["mask"].cpu().numpy().astype(bool) & np.isfinite(d); nrm = o["normal"].float().cpu().numpy()
            d = cv2.resize(np.where(m, d, 0).astype(np.float32), (Wt, Ht), interpolation=cv2.INTER_NEAREST)
            m = cv2.resize(m.astype(np.uint8), (Wt, Ht), interpolation=cv2.INTER_NEAREST).astype(bool)
            nrm = cv2.resize(nrm, (Wt, Ht), interpolation=cv2.INTER_AREA); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True).clip(1e-6)
            seg = cv2.resize(self.segment(im), (Wt, Ht), interpolation=cv2.INTER_NEAREST)
            z = np.load(f"{_seq_dir(ds, clip, P)}/points/{f:05d}.npz"); X = z["xyz_cm"].astype(np.float64) / 100 + z["origin"]
            w2c = np.linalg.inv(np.array(fr[f]["c2w"], float)); Xc = X @ w2c[:3, :3].T + w2c[:3, 3]; Xc = Xc[(Xc[:, 2] > 0.5) & (Xc[:, 2] < 65)]
            uv = Xc @ K.T; u = uv[:, 0] / uv[:, 2] * sx; v = uv[:, 1] / uv[:, 2] * sy
            ok = (u >= 0) & (u < Wt) & (v >= 0) & (v < Ht); u, v, dz = u[ok].astype(int), v[ok].astype(int), Xc[ok, 2]
            lid = np.zeros((Ht, Wt), np.float32); o_ = np.argsort(-dz); lid[v[o_], u[o_]] = dz[o_]
            a, b, st = PC.fit_scale_shift(d, lid, m); d = np.where(m, a * d + b, 0).astype(np.float32)
            D.append(d); N.append(nrm.astype(np.float16)); S.append(seg.astype(np.uint8)); L.append(lid); MSK.append(m); FIT.append([a, b, *st])
        out = dict(frames=np.array(frames), depth=np.stack(D), normal=np.stack(N), seg=np.stack(S), lidar=np.stack(L), mask=np.stack(MSK),
                   fit=np.array(FIT, np.float64), W=Wt, H=Ht)
        os.makedirs(os.path.dirname(cp), exist_ok=True); np.savez_compressed(cp, **out); return out

def run_key(k, label, scene, ref, phs, raster, cache):
    t0 = time.time(); ds, clip = k.split("_", 1); OUT = f"{R}/FINAL121_SV/render/{label}/photo"; os.makedirs(OUT, exist_ok=True)
    sc0 = json.load(open(scene)); cm = json.load(open(f"{MV}/{ds}/{clip}/cameras_mv.json")); sd = os.path.dirname(scene)
    rj = f"{R}/FINAL121_SV/render/{ref}/photo/{k}.json" if ref else ""; RF = json.load(open(rj)) if rj and os.path.exists(rj) else None
    res = dict(key=k, label=label, scene=scene, ref=ref if RF else None, cams={}, alarms=[], notes=[])
    for ch, c in cm["cams"].items():
        if any(x.get("missing") for x in c["frames"]):
            continue
        ph = phs.get(k, ch, c, cache)
        sc = dict(sc0, width=c["W"], height=c["H"]); sc["frames"] = [dict(frame=i, t=sc0["frames"][i].get("t", i), K=c["K"], c2w=x["c2w"]) for i, x in enumerate(c["frames"])]
        fr = [int(f) for f in ph["frames"]]; rend = PC.render(sc, fr, ph["W"] / sc["width"], raster, sd); r = PC.compare(sc, ph, rend); r.pop("_pts", None)
        ori = [dict(id=e["id"], ang=e["ang_med"], px=e["support"]) for e in r["entities"] if e.get("cat") in ("building", "house") and (e.get("ang_med") or 0) > ORI_ANG and (e.get("support") or 0) > ORI_PX]
        big = [m for m in r["missing_clusters"] if m["area_m2"] >= MISS_M2]
        notes = [f"{ch}: entity {e['id']} bad {e['ratio']:.2f} ({e['support']} px)" for e in r["flagged"]]
        al = [f"{ch}: building {e['id']} wrong orientation {e['ang']} deg ({e['px']} px)" for e in ori]
        al += [f"{ch}: missing building cluster {m['area_m2']:.0f} m2 at {m['xy']} frames {m['frames'][:4]}" for m in big]
        s = r["scene"]; d = None
        if RF and ch in RF["cams"] and RF["cams"][ch]["scene"].get("incons") is not None and s.get("incons") is not None:
            d = round(s["incons"] - RF["cams"][ch]["scene"]["incons"], 4)
            if d > D_REF:
                al.append(f"{ch}: incons {s['incons']:.3f} up {d:+.3f} vs {ref}")
        res["cams"][ch] = dict(scene=s, frames=fr, fit_med_rel_err=[round(float(x[4]), 3) if np.isfinite(x[4]) else None for x in ph["fit"]],
                               flagged=r["flagged"], wrong_orient=ori, big_missing=big, d_incons_vs_ref=d, alarms=al, notes=notes)
        res["alarms"] += al; res["notes"] += notes
    res["n_alarms"] = len(res["alarms"]); res["n_notes"] = len(res["notes"]); res["sec"] = round(time.time() - t0)
    json.dump(res, open(f"{OUT}/{k}.json", "w"), indent=1)
    print(f"[pcsv] {label} {k[:40]} cams={len(res['cams'])} alarms={res['n_alarms']} " +
          " ".join(f"{c}:{v['scene']['incons']}" for c, v in res["cams"].items()) + f" t={res['sec']}s", flush=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--label", required=True); ap.add_argument("--keys", required=True); ap.add_argument("--ref", default="")
    ap.add_argument("--scene", default=""); ap.add_argument("--cache", default=f"{R}/FINAL121_SV/render/_photo_cache"); a = ap.parse_args()
    phs = PhotoSV(); raster = GR.Raster("cuda")
    for k in a.keys.split(","):
        try:
            run_key(k, a.label, a.scene or scene_of(k), a.ref, phs, raster, a.cache)
        except Exception as e:
            import traceback; traceback.print_exc(); print("[pcsv] FAIL", k, repr(e)[:200], flush=True)

if __name__ == "__main__":
    main()
