"""projection check: dataset 3D boxes (green: people, yellow: vehicles) and v2p scene boxes (red: people, blue: vehicles) drawn on the real
frames with the converted cameras; right column = 50/50 blend of the real frame and the torch render. Checks the adapter conventions
(K, c2w, axes, origin) and the v2p scene at once. usage: python check/projcheck.py <W> <key> <render.mp4> <out.jpg> [frames, default 0,20,40,60]"""
import sys, json, os, subprocess
import numpy as np, cv2
W, key, mp4, out = sys.argv[1:5]; fr = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0,20,40,60").split(",")]
cams = json.load(open(f"{W}/v2p_in/cams/{key}.json"))["frames"]
gt = json.load(open(f"{W}/data/{key}/gt_boxes.json"))
sc = json.load(open(f"{W}/scene/{key}/ctl/{key}/scene_cam.json"))
FF = os.environ.get("FFMPEG", "ffmpeg")
raw = subprocess.run([FF, "-nostdin", "-v", "error", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
V = np.frombuffer(raw, np.uint8).reshape(-1, 576, 1024, 3)
E = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
def corners(c, sz, R):
    l, w, h = sz; o = np.array([[sx*l/2, sy*w/2, sz_*h/2] for sz_ in (-1, 1) for sx, sy in ((1,1),(1,-1),(-1,-1),(-1,1))])
    return o @ np.asarray(R).T + np.asarray(c)
def rz(y): c, s = np.cos(y), np.sin(y); return [[c,-s,0],[s,c,0],[0,0,1]]
def draw(im, P, c2w, K, col, th=1):
    w2c = np.linalg.inv(np.asarray(c2w)); Pc = P @ w2c[:3,:3].T + w2c[:3,3]
    if (Pc[:,2] < 0.5).any() or Pc[:,2].mean() > 50: return
    uv = (Pc[:,:2]/Pc[:,2:3]) @ np.diag([K[0][0], K[1][1]]) + [K[0][2], K[1][2]]
    for a, b in E: cv2.line(im, tuple(map(int, uv[a])), tuple(map(int, uv[b])), col, th, cv2.LINE_AA)
PED = ("Pedestrian", "PEDESTRIAN", "Pedestrian with Object")
VEHG = ("Car", "Pickup Truck", "Medium-sized Truck", "Semi-truck", "Bus", "REGULAR_VEHICLE", "LARGE_VEHICLE", "BUS", "BOX_TRUCK", "TRUCK", "Other Vehicle - Uncommon")
rows = []
for f in fr:
    im = cv2.imread(f"{W}/data/{key}/frames/{f:05d}.jpg"); c = cams[f]; K = c["K"]
    for g in gt:
        if g["frame"] != f: continue
        col = (0,255,0) if g["label"] in PED else ((0,255,255) if g["label"] in VEHG else None)
        if col: draw(im, corners(g["center"], g["size"], rz(g["yaw"])), c["c2w"], K, col, 1)
    for o in sc["objects"]:
        cat = o["category"]; col = (0,0,255) if cat == "pedestrian" else ((255,128,0) if "lparts" in o else None)
        if not col or not o.get("boxes"): continue
        b = [x for x in o["boxes"] if x["frame"] in (f, -1)]
        if b: draw(im, corners(b[0]["center"], b[0]["size"], b[0]["R"]), sc["frames"][f]["c2w"], K, col, 2)
    bl = cv2.addWeighted(cv2.imread(f"{W}/data/{key}/frames/{f:05d}.jpg"), 0.5, V[f], 0.5, 0)
    cv2.putText(im, f"{key} f{f}  GT ped green / veh yellow;  v2p ped red / veh blue", (8, 22), 0, 0.6, (255,255,255), 2)
    rows.append(np.concatenate([im, bl], 1))
cv2.imwrite(out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 80]); print("PROJ_OK", out)
