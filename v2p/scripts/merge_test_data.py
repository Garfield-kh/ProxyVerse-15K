#!/usr/bin/env python3
"""Merge several outdoor / indoor test groups into one test-data directory for scripts/test_oi_gpu.sh / test_oi_cpu.sh.

Each --group gives the four inputs of one group: LABELS (<key>.npz + <key>.json), GROUND (ground labels of the same keys),
BEV (the directory holding the BEV records <key>.pkl, i.e. the "test" folder) and TIMES (frame-time npz, key -> seconds).
Output (files are symlinks to the inputs unless --copy; nothing is changed in the inputs):
  <OUT>/labels_<dom>_test/  <OUT>/ground_<dom>_test/  <OUT>/bev_test/test/  <OUT>/times_test.npz (all keys of all groups, arrays copied as is)
Only files whose name starts with "<dom>_" are taken from LABELS / GROUND.  A file name or time key present in two groups is an error
unless both point to identical content.  The paper's indoor unseen-home set (309 windows) is the union of two groups (43 + 266):
  python scripts/merge_test_data.py --out T_in309 --domain indoor \\
      --group <g43>/labels <g43>/ground <g43>/bev/test <g43>/times.npz --group <g266>/labels <g266>/ground <g266>/bev/test <g266>/times.npz
then: python scripts/eval_ref_cache.py T_in309/labels_indoor_test T_in309/fcache_indoor 8, and test_oi_gpu.sh / test_oi_cpu.sh on T_in309.
"""
import argparse, filecmp, os, shutil, sys
import numpy as np


def put(src, dst, copy):
    if os.path.lexists(dst):
        if os.path.realpath(dst) == os.path.realpath(src) or filecmp.cmp(dst, src, shallow=False): return 0
        sys.exit(f"CONFLICT {os.path.basename(dst)}: {src} differs from the file already merged ({os.path.realpath(dst)})")
    if copy: shutil.copy2(src, dst)
    else: os.symlink(os.path.abspath(src), dst)
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--domain", required=True, choices=["outdoor", "indoor"])
    ap.add_argument("--group", nargs=4, action="append", required=True, metavar=("LABELS", "GROUND", "BEV", "TIMES"))
    ap.add_argument("--copy", action="store_true", help="copy files instead of symlinking them")
    a = ap.parse_args()
    dom = a.domain; pre = dom + "_"
    dl, dg, db = (os.path.join(a.out, x) for x in (f"labels_{dom}_test", f"ground_{dom}_test", os.path.join("bev_test", "test")))
    for d in (dl, dg, db): os.makedirs(d, exist_ok=True)
    tp = os.path.join(a.out, "times_test.npz")
    if os.path.exists(tp): sys.exit(f"{tp} exists: use a new --out")
    times = {}; n = dict(labels=0, ground=0, bev=0)
    for L, G, B, T in a.group:
        keys = sorted(f[:-4] for f in os.listdir(L) if f.startswith(pre) and f.endswith(".npz"))
        for f in sorted(os.listdir(L)):
            if f.startswith(pre) and f.endswith((".npz", ".json")): n["labels"] += put(os.path.join(L, f), os.path.join(dl, f), a.copy)
        for f in sorted(os.listdir(G)):
            if f.startswith(pre): n["ground"] += put(os.path.join(G, f), os.path.join(dg, f), a.copy)
        for f in sorted(os.listdir(B)):
            if f.endswith(".pkl"): n["bev"] += put(os.path.join(B, f), os.path.join(db, f), a.copy)
        z = np.load(T)
        for k in z.files:
            if k in times and not np.array_equal(times[k], z[k]): sys.exit(f"CONFLICT time key {k} differs between groups")
            times[k] = z[k]
        miss = [k for k in keys if k not in z.files]
        if miss: sys.exit(f"{T} has no frame times for {len(miss)} label keys, e.g. {miss[:3]}")
        print("group", L, "segments", len(keys), "time keys", len(z.files), flush=True)
    np.savez(tp, **times)
    nk = len([f for f in os.listdir(dl) if f.endswith(".npz")])
    print("MERGE_DONE segments", nk, "files", n, "time keys", len(times), "->", a.out)


if __name__ == "__main__":
    main()
