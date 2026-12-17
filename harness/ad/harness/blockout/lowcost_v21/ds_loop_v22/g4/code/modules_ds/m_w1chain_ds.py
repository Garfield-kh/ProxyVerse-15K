

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0,(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import argparse, json, os, subprocess, sys, time
M = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules"); MDS = os.path.dirname(os.path.abspath(__file__))
STEPS = [("m_ground_z", "_z"), ("m_ground_tri", "_tri"), ("m_ground_edge_ds", "_edge"), ("m_ground_z", "_z2"), ("m_slab_thin", "_d46"), ("m_ground_reland", "_reland"), ("m_overlay_guard_ds", "_ovg"),
         ("m_lamp_attach", "_lamp")]

PY_OF = {"m_lamp_attach": ((__import__('os').environ.get('PV_PY_MAIN') or 'python'))}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--frozen", action="store_true"); ap.add_argument("--detect-only", action="store_true")
    a = ap.parse_args()
    if os.path.exists(f"{a.out}/scene.json"):
        sys.exit(f"refuse: {a.out}/scene.json exists")
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); prev = a.inp; log = dict(module="m_w1chain_ds", key=a.key, inp=a.inp, frozen=a.frozen, steps=[])
    fz = ["--frozen"] if a.frozen else []
    for name, sub in STEPS:
        out = f"{a.out}/{sub}"
        if not os.path.exists(f"{out}/scene.json"):
            extra = ["--ref", a.inp] if name in ("m_ground_reland", "m_overlay_guard_ds") else (["--only", "D46"] if name == "m_slab_thin" else [])
            cmd = [PY_OF.get(name, sys.executable), (f"{MDS}/{name}.py" if name.endswith("_ds") else f"{M}/{name}.py"), "--in", prev, "--out", out, "--key", a.key] + fz + extra
            r = subprocess.run(cmd, capture_output=True, text=True)
            open(f"{a.out}/{sub}.log", "w").write(r.stdout[-20000:] + r.stderr[-20000:])
            if r.returncode or not os.path.exists(f"{out}/scene.json"):
                log["steps"].append(dict(step=name, sub=sub, rc=r.returncode, fail=True)); log["secs"] = round(time.time() - t0, 1)
                json.dump(log, open(f"{a.out}/m_w1chain_ds_log.json", "w"), indent=1); sys.exit(f"w1chain step {name} failed rc={r.returncode}")
        log["steps"].append(dict(step=name, sub=sub, out=out)); prev = f"{out}/scene.json"
    import shutil
    shutil.copy(prev, f"{a.out}/scene.json.tmp"); os.replace(f"{a.out}/scene.json.tmp", f"{a.out}/scene.json")
    log["secs"] = round(time.time() - t0, 1); json.dump(log, open(f"{a.out}/m_w1chain_ds_log.json", "w"), indent=1)
    print(json.dumps(dict(key=a.key, secs=log["secs"])))

if __name__ == "__main__":
    main()
