

import glob, json, os, struct, sys

D = (__import__('os').environ['V2B_PROJ'] + "/data/waymo/map_v143")
URL = "Waymo Open Dataset v1.4.3 (https://waymo.com/open/) segment-{}_with_camera_labels.tfrecord"
ROAD_LINE = {0: "UNKNOWN", 1: "BROKEN_SINGLE_WHITE", 2: "SOLID_SINGLE_WHITE", 3: "SOLID_DOUBLE_WHITE",
             4: "BROKEN_SINGLE_YELLOW", 5: "BROKEN_DOUBLE_YELLOW", 6: "SOLID_SINGLE_YELLOW",
             7: "SOLID_DOUBLE_YELLOW", 8: "PASSING_DOUBLE_YELLOW"}
ROAD_EDGE = {0: "UNKNOWN", 1: "BOUNDARY", 2: "MEDIAN"}

def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return r, i

def fields(b):

    i, n = 0, len(b)
    while i < n:
        k, i = varint(b, i); f, w = k >> 3, k & 7
        if w == 0:
            v, i = varint(b, i)
        elif w == 1:
            v = b[i:i + 8]; i += 8
        elif w == 2:
            L, i = varint(b, i); v = b[i:i + L]; i += L
        elif w == 5:
            v = b[i:i + 4]; i += 4
        else:
            raise ValueError(f"wire type {w}")
        yield f, w, v

def point(b):
    p = [0.0, 0.0, 0.0]
    for f, w, v in fields(b):
        if w == 1 and f <= 3:
            p[f - 1] = struct.unpack("<d", v)[0]
    return p

def polyline(b, typemap, pfield):
    t, pts = 0, []
    for f, w, v in fields(b):
        if f == 1 and w == 0:
            t = v
        elif f == pfield and w == 2:
            pts.append(point(v))
    return dict(type=typemap.get(t, str(t)) if typemap else t, pts=pts)

def polygon(b):
    return [point(v) for f, w, v in fields(b) if f == 1 and w == 2]

def parse(frame):
    out = dict(road_line=[], road_edge=[], crosswalk=[], speed_bump=[], driveway=[], stop_sign=[], lane=[])
    off = None
    for f, w, v in fields(frame):
        if f == 11 and w == 2:
            off = point(v)
        if f != 10 or w != 2:
            continue
        fid = None
        for g, w2, u in fields(v):
            if g == 1 and w2 == 0:
                fid = u
            elif g == 3:
                ty, pts = 0, []
                for h, w3, x in fields(u):
                    if h == 2 and w3 == 0:
                        ty = x
                    elif h == 8 and w3 == 2:
                        pts.append(point(x))
                out["lane"].append(dict(id=fid, type=ty, pts=pts))
            elif g == 4:
                out["road_line"].append(dict(id=fid, **polyline(u, ROAD_LINE, 2)))
            elif g == 5:
                out["road_edge"].append(dict(id=fid, **polyline(u, ROAD_EDGE, 2)))
            elif g == 7:
                ss = [point(x) for h, w3, x in fields(u) if h == 2 and w3 == 2]
                out["stop_sign"].append(dict(id=fid, pos=ss[0] if ss else None))
            elif g in (8, 9, 10):
                out[{8: "crosswalk", 9: "speed_bump", 10: "driveway"}[g]].append(dict(id=fid, poly=polygon(u)))
    out["map_pose_offset"] = off
    return out

def main():
    segs = sys.argv[1:] or [os.path.basename(p)[:-len(".frame0.pb")] for p in sorted(glob.glob(f"{D}/*.frame0.pb"))]
    for s in segs:
        fr = open(f"{D}/{s}.frame0.pb", "rb").read()
        m = parse(fr); m["source"] = URL.format(s) + " (frame 0)"
        json.dump(m, open(f"{D}/{s}.map.json", "w"))
        from collections import Counter
        print(s, {k: len(v) for k, v in m.items() if isinstance(v, list)},
              Counter(r["type"] for r in m["road_line"]), "offset", m["map_pose_offset"])

if __name__ == "__main__":
    main()
