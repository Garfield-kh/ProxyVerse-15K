

import numpy as np, cv2
from scipy import ndimage as ndi
import structure as ST
import v02_lib as L

RES = 0.01

def _tri_geom(V, F):
    A = V[F]; n = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]); ar = np.linalg.norm(n, axis=1) / 2
    n = n / np.maximum(2 * ar[:, None], 1e-12)
    return A, n, ar, A.mean(1)

def vertical_planes(V, F, ang_bin=2.0, off_tol=0.02, min_area=0.02):

    A, n, ar, c = _tri_geom(V, F)
    sel = np.nonzero((np.abs(n[:, 2]) < 0.2) & (ar > 1e-8))[0]
    th = np.degrees(np.arctan2(n[sel, 1], n[sel, 0]))
    out = []
    bins = np.round(th / ang_bin).astype(int) % int(round(360 / ang_bin))
    for b in np.unique(bins):
        idx = sel[bins == b]
        nn = (n[idx, :2] * ar[idx, None]).sum(0); nn /= np.linalg.norm(nn)
        d = c[idx, :2] @ nn
        o = np.argsort(d); ds = d[o]; cuts = np.nonzero(np.diff(ds) > off_tol)[0] + 1
        for g in np.split(np.arange(len(o)), cuts):
            ii = idx[o[g]]
            a = float(ar[ii].sum())
            if a < min_area:
                continue
            out.append(dict(n=nn, d=float(np.average(c[ii, :2] @ nn, weights=ar[ii])), tri=ii, area=a))
    return out

def _udir(n):
    return np.array([n[1], -n[0]])

def _intervals(s0, s1, gap=0.05):
    o = np.argsort(s0); iv = []
    for a, b in zip(s0[o], s1[o]):
        if iv and a <= iv[-1][1] + gap:
            iv[-1][1] = max(iv[-1][1], b)
        else:
            iv.append([a, b])
    return iv

def _sub(iv, cut):
    out = []
    for a, b in iv:
        segs = [[a, b]]
        for c0, c1 in cut:
            nxt = []
            for x0, x1 in segs:
                if c1 <= x0 or c0 >= x1:
                    nxt.append([x0, x1]); continue
                if c0 > x0:
                    nxt.append([x0, c0])
                if c1 < x1:
                    nxt.append([c1, x1])
            segs = nxt
        out += segs
    return out

def wall_faces(room, V, F, floor_outer):

    A, n3, ar, c = _tri_geom(V, F)
    out = []
    poly = np.asarray(floor_outer)
    for pl in vertical_planes(V, F):
        nn = pl["n"]; u = _udir(nn); ii = pl["tri"]
        s = A[ii][:, :, :2] @ u
        cen = c[ii, :2]; mid = np.average(cen, axis=0, weights=ar[ii])
        if not L.point_in_poly(np.array([mid + 0.25 * nn]), poly)[0]:
            continue
        if L.point_in_poly(np.array([mid - 0.25 * nn]), poly)[0]:
            continue
        ivs = _intervals(s.min(1), s.max(1))
        for a, b in ivs:
            if b - a < 0.4:
                continue
            m = (s.min(1) >= a - 1e-6) & (s.max(1) <= b + 1e-6)
            out.append(dict(room=room, n=nn, d=pl["d"], u=u, s0=float(a), s1=float(b), tri=ii[m], V=V, F=F,
                            z0=float(A[ii[m]][:, :, 2].min()), z1=float(A[ii[m]][:, :, 2].max()), area=float(ar[ii[m]].sum())))
    return out

def back_planes(V, F):
    A, n3, ar, c = _tri_geom(V, F)
    out = []
    for pl in vertical_planes(V, F):
        u = _udir(pl["n"]); s = A[pl["tri"]][:, :, :2] @ u
        for a, b in _intervals(s.min(1), s.max(1)):
            out.append(dict(n=pl["n"], d=pl["d"], s0=float(a), s1=float(b), kind="exterior"))
    return out

def behind(face, cands, s0, s1, lo=0.03, hi=0.6):

    best = None
    for g in cands:
        if g is face or float(face["n"] @ g["n"]) > -0.995:
            continue
        gap = face["d"] + g["d"]
        if not (lo <= gap <= hi):
            continue
        a, b = -g["s1"], -g["s0"]
        o0, o1 = max(s0, a), min(s1, b)
        if o1 - o0 < 0.1:
            continue
        if best is None or gap < best[0]:
            best = (gap, g, (o0, o1))
    return best

def face_to_wall(face, s0, s1, thick):
    nn = face["n"]; u = face["u"]
    A = face["V"][face["F"][face["tri"]]]
    s = A[:, :, :2] @ u
    m = (s.max(1) > s0 + 1e-6) & (s.min(1) < s1 - 1e-6)
    A = A[m]
    z0, z1 = float(A[:, :, 2].min()), float(A[:, :, 2].max())
    p0 = nn * face["d"]
    a = p0 + u * s0; b = p0 + u * s1
    Lw, H = s1 - s0, z1 - z0
    shape = (int(np.ceil(Lw / RES)) + 1, int(np.ceil(H / RES)) + 1)
    P2 = np.stack([(A[:, :, :2] @ u).ravel() - s0, A[:, :, 2].ravel() - z0], 1)
    Fi = np.arange(len(P2)).reshape(-1, 3)
    mk = ST._raster_tris(P2, Fi, np.array([0.0, 0.0]), shape)
    mk = ndi.binary_closing(mk, iterations=1) | mk
    lab, k = ndi.label(~mk)
    ops = []
    for i in range(1, k + 1):
        w = np.argwhere(lab == i)
        if len(w) * RES * RES < 0.05:
            continue
        (q0, r0), (q1, r1) = w.min(0), w.max(0) + 1
        if q0 <= 1 and q1 >= shape[0] - 1:
            continue
        ops.append(dict(u0=round(float(q0 * RES), 4), z0=round(float(z0 + r0 * RES), 4), width=round(float((q1 - q0) * RES), 4),
                        height=round(float(min((r1 - r0) * RES, H)), 4)))
    geom = dict(type="wall", a=[float(a[0]), float(a[1]), z0], b=[float(b[0]), float(b[1]), z0], z0=z0, height=H, thickness=float(thick),
                render_thickness=dict(value=float(thick), source="measured"), normal_side="left", openings=ops)
    return geom

def build_walls(rooms, room_rank):

    faces = []
    for r, d in rooms.items():
        if d.get("wall") is not None and d.get("floor_outer") is not None:
            faces += wall_faces(r, *d["wall"], d["floor_outer"])
    ext = []
    for r, d in rooms.items():
        if d.get("exterior") is not None:
            ext += back_planes(*d["exterior"])
    for f in faces:
        f["claimed"] = []
    order = sorted(range(len(faces)), key=lambda i: (room_rank.get(faces[i]["room"], 99), faces[i]["room"], -faces[i]["area"]))
    walls = []; cnt = {}
    for i in order:
        f = faces[i]
        for s0, s1 in _sub([[f["s0"], f["s1"]]], f["claimed"]):
            if s1 - s0 < 0.3:
                continue
            bp = behind(f, [g for g in faces if g["room"] != f["room"]], s0, s1)
            be = behind(f, ext, s0, s1)
            if bp is not None:
                gap, g, (o0, o1) = bp
                g["claimed"].append([-o1, -o0])
                src = f"partition: back face in {g['room']} ({gap * 100:.1f} cm)"; partner = g["room"]; th = gap
            elif be is not None:
                th = be[0]; src = f"exterior shell behind ({th * 100:.1f} cm)"; partner = None
            else:
                th = None; src = "no back face found"; partner = None
            k = cnt.get(f["room"], 0); cnt[f["room"]] = k + 1
            geom = face_to_wall(f, s0, s1, th if th is not None else 0.0)
            walls.append(dict(id=f"wall_{f['room'].replace('-', '_')}_{k:02d}", room=f["room"], geom=geom, partner_room=partner,
                              thickness_source=src, thickness_known=th is not None, n=f["n"].tolist(), d=f["d"]))
    return walls

def host_wall(p, walls, kind_tol=0.12):
    best = None
    for w in walls:
        g = w["geom"]; a, u, ww, Lw = ST.wall_frame(g)
        s = (p - a) @ u; dist = (p - a) @ ww
        if not (-g["thickness"] - kind_tol <= dist <= kind_tol):
            continue
        for o in g["openings"]:
            if o["u0"] - 0.12 <= s <= o["u0"] + o["width"] + 0.12 and o["z0"] - 0.2 <= p[2] <= o["z0"] + o["height"] + 0.2:
                sc = abs(dist + g["thickness"] / 2)
                if best is None or sc < best[0]:
                    best = (sc, w, o)
    return best

def opening_corners(g, o):
    a, u, w, Lw = ST.wall_frame(g)
    z = lambda h: np.array([0, 0, h - a[2]])
    return [a + u * o["u0"] + z(o["z0"]), a + u * (o["u0"] + o["width"]) + z(o["z0"]),
            a + u * (o["u0"] + o["width"]) + z(o["z0"] + o["height"]), a + u * o["u0"] + z(o["z0"] + o["height"])]

def inferred_floor(objs, z_tol=0.02):
    pts = []; n = 0; zs = []
    for o in objs:
        V = o["V_world"]; zb = V[:, 2].min()
        if abs(zb) <= z_tol:
            n += 1; zs.append(zb)
            q = V[V[:, 2] <= zb + 0.01][:, :2]
            if len(q):
                hull = cv2.convexHull(q.astype(np.float32)).reshape(-1, 2)
                pts.append(hull)
    P = np.concatenate(pts)
    hull = cv2.convexHull(P.astype(np.float32)).reshape(-1, 2).astype(float)
    if cv2.contourArea(hull.astype(np.float32)) < 0:
        hull = hull[::-1]

    a2 = 0.5 * np.sum(hull[:, 0] * np.roll(hull[:, 1], -1) - np.roll(hull[:, 0], -1) * hull[:, 1])
    if a2 < 0:
        hull = hull[::-1]
    z0 = float(np.median(zs))
    geom = dict(type="extruded_polygon", frame=dict(origin=[0.0, 0.0, z0], u=[1.0, 0, 0], v=[0, 1.0, 0], w=[0, 0, 1.0]),
                outer_uv=np.round(hull, 4).tolist(), holes_uv=[], extrude="-w", thickness=0.05,
                render_thickness=dict(value=0.05, source="prior"))
    return geom, dict(n_contact_objects=n, plane_z=z0, z_spread=float(np.ptp(zs)), area_m2=float(abs(a2)), n_vertices=len(hull))
