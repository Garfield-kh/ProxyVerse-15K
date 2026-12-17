"""3 Structure layer: fit walls / floor / ceiling / door openings from building component meshes into planes + openings (world coordinates, Z up).
- Floor: triangles with normal +Z at the highest position are rasterized on XY (1 cm) -> outline polygon + holes; thickness = mesh z range (fitted)
- Ceiling: faces with normal -Z at the lowest position use the same method; observed face points down (frame.w = -Z), thickness upward
- Wall: XY principal component sets direction; of the two faces in the thin direction, the one closer to the room center is the observed face; project triangles onto (u, z) and rasterize; empty connected components inside the wall rectangle = openings
- Door: leaf OBB = leaf; door frame split by front projection = frame (<= 4); opening corners use opening measured on host wall; if leaf is parallel to wall and inside opening => state=closed
"""
import numpy as np, cv2
from scipy import ndimage as ndi

RES = 0.01


def _raster_tris(P2, F, lo, shape):
    img = np.zeros(shape, np.uint8)
    Q = np.round((P2 - lo) / RES).astype(np.int32)
    for f in F:
        cv2.fillPoly(img, [Q[f][:, ::-1].reshape(-1, 1, 2)], 1)   # (row=a, col=b) -> cv2 point (x=col, y=row)
    return img.astype(bool)


def _polys(mask, lo):
    cs, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    outer, holes = [], []
    for i, ct in enumerate(cs):
        ap = cv2.approxPolyDP(ct, 1.0, True).reshape(-1, 2)
        if len(ap) < 3:
            continue
        pts = (ap[:, ::-1].astype(float)) * RES + lo        # back to (a, b) coordinates
        (holes if hier[0][i][3] >= 0 else outer).append(pts)
    return outer, holes


def _normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def fit_slab(V, F, up=True):
    """Floor (up=True, observed face up) / ceiling (observed face down)."""
    n = _normals(V, F)
    z = V[F].mean(1)[:, 2]
    if up:
        zf = V[:, 2].max(); sel = (n[:, 2] > 0.9) & (np.abs(z - zf) < 0.005)
    else:
        zf = V[:, 2].min(); sel = (n[:, 2] < -0.9) & (np.abs(z - zf) < 0.005)
    P2 = V[:, :2]; lo = P2.min(0) - 0.02; hi = P2.max(0) + 0.02
    shape = tuple(np.ceil((hi - lo) / RES).astype(int) + 1)
    m = _raster_tris(P2, F[sel], lo, shape)
    outer, holes = _polys(m, lo)
    outer = max(outer, key=lambda p: abs(cv2.contourArea(p.astype(np.float32))))
    th = float(V[:, 2].max() - V[:, 2].min())
    if up:
        frame = dict(origin=[0.0, 0.0, float(zf)], u=[1.0, 0, 0], v=[0, 1.0, 0], w=[0, 0, 1.0])
        ouv = outer; huv = holes
    else:
        frame = dict(origin=[0.0, 0.0, float(zf)], u=[1.0, 0, 0], v=[0, -1.0, 0], w=[0, 0, -1.0])
        ouv = outer * [1, -1]; huv = [h * [1, -1] for h in holes]
    geom = dict(type="extruded_polygon", frame=frame, outer_uv=np.round(ouv, 4).tolist(), holes_uv=[np.round(h, 4).tolist() for h in huv],
                extrude="-w", thickness=th, render_thickness=dict(value=th, source="measured"))
    return geom, dict(plane_z=float(zf), area_m2=float(m.sum() * RES * RES), n_outer_vertices=len(outer), n_holes=len(holes))


def fit_wall(V, F, room_center_xy):
    P = V[:, :2]; mu = P.mean(0)
    U, S, Vt = np.linalg.svd(P - mu, full_matrices=False)
    u = Vt[0]; nrm = np.array([-u[1], u[0]])
    su = (P - mu) @ u; sn = (P - mu) @ nrm
    n0, n1 = sn.min(), sn.max(); th = float(n1 - n0)
    side = np.sign((np.asarray(room_center_xy) - mu) @ nrm) or 1.0
    face = n1 if side > 0 else n0                    # face facing the room
    wdir = nrm * side                                # observed face normal (pointing into the room)
    # keep the room on the left of a->b: left normal of u = (-u_y, u_x) = nrm; if wdir = -nrm, reverse u
    if side < 0:
        u = -u; su = -su
    nl = np.array([-u[1], u[0]]); assert np.allclose(nl, wdir)
    u0, u1 = su.min(), su.max(); z0, z1 = V[:, 2].min(), V[:, 2].max()
    a = mu + u * u0 + nrm * face; b = mu + u * u1 + nrm * face
    L = float(u1 - u0); H = float(z1 - z0)
    # Openings: project triangles onto (s, z), s = distance along wall from a
    s = (P - mu) @ u - u0
    P2 = np.stack([s, V[:, 2] - z0], 1)
    shape = (int(np.ceil(L / RES)) + 1, int(np.ceil(H / RES)) + 1)
    n3 = _normals(V, F)
    face_tris = np.abs(n3[:, :2] @ wdir) > 0.9            # only the two large faces (end faces / opening walls do not count as coverage)
    m = _raster_tris(P2, F[face_tris], np.array([0.0, 0.0]), shape)
    m = ndi.binary_closing(m, iterations=1) | m
    lab, k = ndi.label(~m)
    openings = []
    for i in range(1, k + 1):
        w = np.argwhere(lab == i)
        if len(w) * RES * RES < 0.05:
            continue
        (s0, zz0), (s1, zz1) = w.min(0), w.max(0) + 1
        openings.append(dict(u0=round(float(s0 * RES), 4), z0=round(float(z0 + zz0 * RES), 4),
                             width=round(float((s1 - s0) * RES), 4), height=round(float(min((zz1 - zz0) * RES, H)), 4)))
    geom = dict(type="wall", a=[float(a[0]), float(a[1]), float(z0)], b=[float(b[0]), float(b[1]), float(z0)], z0=float(z0),
                height=H, thickness=th, render_thickness=dict(value=th, source="measured"), normal_side="left", openings=openings)
    return geom, dict(length=L, height=H, thickness=th, n_openings=len(openings), u=u.tolist(), w=wdir.tolist())


def wall_frame(g):
    a = np.array(g["a"], float); b = np.array(g["b"], float); d = (b - a)[:2]; L = np.linalg.norm(d)
    u = np.array([d[0] / L, d[1] / L, 0.0]); w = np.cross([0, 0, 1.0], u)
    return a, u, w, L


def obb_of(V):
    """Vertical OBB (principal direction around Z)."""
    P = V[:, :2]; mu = P.mean(0); U, S, Vt = np.linalg.svd(P - mu, full_matrices=False)
    ax = Vt[0]; R = np.array([[ax[0], -ax[1], 0], [ax[1], ax[0], 0], [0, 0, 1.0]])
    L = (V - [mu[0], mu[1], 0]) @ R
    lo, hi = L.min(0), L.max(0); c = R @ ((lo + hi) / 2) + [mu[0], mu[1], 0]
    return c, hi - lo, R


def fit_frame_boards(V, F, u, w, a):
    """Door frame: project to (s, z) front view, split vertical / horizontal members by morphological opening, one box per piece (world)."""
    s = (V - a) @ u; d = (V - a) @ w; z = V[:, 2]
    lo = np.array([s.min(), z.min()]); shape = (int(np.ceil((s.max() - s.min()) / RES)) + 2, int(np.ceil((z.max() - z.min()) / RES)) + 2)
    m = _raster_tris(np.stack([s, z], 1), F, lo, shape)
    kl = 15
    boards = []
    for st in (np.ones((kl, 1), bool), np.ones((1, kl), bool)):
        mm = ndi.binary_opening(m, structure=st)
        lab, k = ndi.label(mm)
        for i in range(1, k + 1):
            q = np.argwhere(lab == i)
            if len(q) < 20:
                continue
            (s0, z0), (s1, z1) = q.min(0), q.max(0) + 1
            boards.append((lo[0] + s0 * RES, lo[0] + s1 * RES, lo[1] + z0 * RES, lo[1] + z1 * RES))
    out = []
    R = np.stack([u, w, [0, 0, 1.0]], 1)
    for s0, s1, z0, z1 in boards:
        c = a + u * (s0 + s1) / 2 + w * (d.min() + d.max()) / 2; c[2] = (z0 + z1) / 2
        out.append(dict(shape="box", center=c.tolist(), size_xyz=[float(s1 - s0), float(d.max() - d.min()), float(z1 - z0)], R=R.tolist()))
    return out
