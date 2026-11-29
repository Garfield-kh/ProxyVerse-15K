"""Contact sheets (CPU).
  cands : candidate segments, 3 source frames each, one row per segment
          python check/sheet.py cands <pandaset seqs comma> <av2 logs comma> <out.jpg> [--pandaset_root DIR] [--av2_root DIR]
  edits : one segment, rows = orig + edits, cols = window frames 0,8,..,48 of the torch renders (src render) or of the p2v outputs (src gen)
          python check/sheet.py edits <W> <key> <window start> <out.jpg> <render|gen> [--edits orig,cutin,turn,brake,aggr]"""
import sys, os, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def cands(a):
    from adapters import pandaset as PSA, av2 as AVA
    tiles = []
    for s in [x for x in a.ps.split(",") if x]:
        im = PSA.thumbs_src(s, a.pandaset_root)
        row = [cv2.resize(cv2.imread(im[i]), (384, 216)) for i in (5, 40, 75)]
        t = np.concatenate(row, 1); cv2.putText(t, "ps " + s, (5, 25), 0, 0.8, (0, 255, 255), 2); tiles.append(t)
    for s in [x for x in a.av.split(",") if x]:
        im = AVA.thumbs_src(s, a.av2_root)
        row = []
        for i in (10, 150, 300):
            x = cv2.imread(im[min(i, len(im) - 1)]); c = 1023; x = x[c - 436:c + 436]; row.append(cv2.resize(x, (384, 216)))
        t = np.concatenate(row, 1); cv2.putText(t, "av " + s[:8], (5, 25), 0, 0.8, (0, 255, 255), 2); tiles.append(t)
    cv2.imwrite(a.out, np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 70])


def edits(a):
    W, k, s0, out, src = a.W, a.key, a.start, a.out, a.src
    cols = [0, 8, 16, 24, 32, 40, 48]; rows = []
    for e in a.edits.split(","):
        p = f"{W}/render/{k}__{e}.mp4" if src == "render" else f"{W}/p2v/gen/{k}__{e}.mp4"
        cap = cv2.VideoCapture(p); fr = []
        while True:
            ok, im = cap.read()
            if not ok: break
            fr.append(im)
        off = s0 if src == "render" else 0
        if not fr: continue
        r = np.concatenate([cv2.resize(fr[min(len(fr) - 1, off + c)], (320, 180)) for c in cols], 1); cv2.putText(r, e, (5, 20), 0, 0.6, (0, 0, 255), 2); rows.append(r)
    cv2.imwrite(out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cands"); c.add_argument("ps"); c.add_argument("av"); c.add_argument("out"); c.add_argument("--pandaset_root"); c.add_argument("--av2_root")
    e = sp.add_parser("edits"); e.add_argument("W"); e.add_argument("key"); e.add_argument("start", type=int); e.add_argument("out"); e.add_argument("src", choices=["render", "gen"])
    e.add_argument("--edits", default="orig,cutin,turn,brake,aggr")
    a = ap.parse_args(); (cands if a.cmd == "cands" else edits)(a)
