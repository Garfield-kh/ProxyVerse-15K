"""object_tmpl: parametric templates for AD street objects (trees, signs, traffic-light heads, street furniture).
Deterministic geometry only -- no scene judgement in here (the subtype / measurements come from replace_objects.py).

Part format = scene.json parts: {shape box|cyl|ell|cone, center, size, R, axis (cyl), rgb, role}.  Every part >= MIN_T (5.5 cm)
in its thinnest dimension and >= 2 L (fragment rule: fc_eval.counts flags < 5 cm or < 1 L).  Each template <= 8 part roles
(spec v0.3 s4.1); repeated roles are structural (branch x N, lens x N, leg x 4).

Local frames
  tree / furniture : origin = foot on the ground (trunk foot / footprint centre), +z up, +x = object's long / facing axis
  sign panel       : origin = panel centre, +x = panel normal (front face), +y = horizontal in-plane, +z up
  light head       : origin = head-box centre, +x = facing (lens side)

Templates (roles)
  tree.broadleaf   trunk, crown(ell)                                   -- 1 trunk + 1 crown (tree rule)
  tree.conifer     trunk, crown(cone)                                  -- cone only with a photo conifer vote (spec)
  tree.palm        trunk (slender, tall), crown(flattened ell at the top: the frond envelope)
  tree.bare        trunk (leader), branch xN (4-6), twig xN            -- Weber-Penn / Sapling level-1+2 skeleton as cylinders
  tree.shrub       crown(ell on the ground, no trunk)
  tree.hedge       body(box)
  sign.<shape>     face (circle=cyl / rect=box / diamond=box@45 / triangle=flat cone / octagon=4 bands / pentagon=box+cone /
                   crossbuck=2 crossed boards), pole
  sign.gantry      face(rect), rail x2 (back rails), pole(s) only if given
  light.v<n>/h<n>  housing, lens xN, visor xN
  furniture        cone: base, body | barrier_jersey: base, wall, cap | barrier_fence: foot, post, rail, panel |
                   barrier_sawhorse: foot, leg, board | barrier_water: body, ridge | bollard: post, cap |
                   hydrant: base, body, cap, nozzle | bin: body, lid | bench: seat, back, leg |
                   shelter: roof, back, side, post, bench | utility_pole: pole, crossarm
"""
import math
import os
import zlib
import numpy as np

MIN_T = 0.055
BARK = (0.32, 0.27, 0.22)
TWIGS = (0.45, 0.39, 0.33)                                         # v_v23c: leafless branch-mass envelope (bark tone, lighter)
POLE = (0.3, 0.3, 0.32)
HOUSING = (0.2, 0.2, 0.22)
SIGN_RGB = {"white": (0.9, 0.9, 0.88), "red": (0.75, 0.12, 0.12), "yellow": (0.88, 0.75, 0.15), "green": (0.12, 0.5, 0.25),
            "blue": (0.15, 0.3, 0.7), "orange": (0.9, 0.5, 0.15), "brown": (0.45, 0.3, 0.18), "black": (0.15, 0.15, 0.15)}
LENS = [(0.5, 0.13, 0.1), (0.55, 0.42, 0.08), (0.1, 0.42, 0.22), (0.1, 0.42, 0.22), (0.1, 0.42, 0.22)]   # muted (no phase)
CONE_OR = (0.85, 0.45, 0.2)
CONCRETE = (0.7, 0.7, 0.68)
METAL = (0.55, 0.56, 0.58)
WHITE = (0.9, 0.9, 0.88)
GLASS = (0.42, 0.44, 0.47)
WOOD = (0.45, 0.33, 0.22)
HYDRANT = (0.8, 0.2, 0.15)


def h01(x):
    return (zlib.crc32(str(x).encode()) % 1000) / 1000           # = gpu_render.h01


def crown_rgb(oid):
    h = h01(oid); return (0.30 + 0.08 * h, 0.46 + 0.10 * h, 0.26 + 0.06 * h)   # = hd_patch CROWN(id)


def Rz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def Rx(a):
    c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def R_z_to(d):
    """rotation taking +z to unit vector d"""
    d = np.asarray(d, float); d = d / np.linalg.norm(d); z = np.array([0, 0, 1.0])
    v = np.cross(z, d); s = np.linalg.norm(v); c = float(d @ z)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


class B:
    def __init__(self):
        self.P = []

    def add(self, role, shape, c, size, rgb, R=None, axis=None):
        size = [max(float(x), MIN_T) for x in size]
        d = dict(shape=shape, center=[float(x) for x in c], size=size, R=(np.eye(3) if R is None else np.asarray(R, float)).tolist(),
                 rgb=[float(x) for x in rgb], role=role)
        if axis is not None:
            d["axis"] = int(axis)
        self.P.append(d)
        return d

    def rod(self, role, a, b, d, rgb):
        """cylinder from point a to point b, diameter d (axis 2 along the rod)"""
        a = np.asarray(a, float); b = np.asarray(b, float); L = float(np.linalg.norm(b - a))
        return self.add(role, "cyl", (a + b) / 2, (d, d, L), rgb, R=R_z_to(b - a), axis=2)


# ------------------------------------------------------------------ trees (origin = trunk foot on the ground)
def _ell_exit(p0, u, c, s):
    """distance t > 0 along u from p0 (inside) to the ellipsoid (centre c, semi-axes s)"""
    q = (p0 - c) / s; v = u / s
    A = v @ v; Bq = 2 * q @ v; C = q @ q - 1
    disc = Bq * Bq - 4 * A * C
    if disc <= 0:
        return 0.0
    return max(0.0, (-Bq + math.sqrt(disc)) / (2 * A))


def tree_parts(sub, m, oid):
    """m: H (top above foot), zb (crown base above foot), L, W (crown extents), d (trunk diameter), off (crown centre offset xy)"""
    H, zb, L, W, d = float(m["H"]), float(m["zb"]), float(m["L"]), float(m["W"]), float(m["d"])
    ox, oy = [float(x) for x in m.get("off", (0, 0))]
    ch = max(H - zb, 0.3); g = crown_rgb(oid); b = B()
    # v_v23b: a trunk is a stem -- height >= 1.6 x diameter (tree_check counts a cylinder lower than 1.5 x its width as a crown part)
    zt_of = {"broadleaf": zb + 0.3 * ch, "conifer": zb + 0.25 * ch, "bare": zb + 0.8 * ch}
    if sub == "palm":
        hc0 = ch if m.get("keep_crown") else max(min(ch, 0.6 * H), 0.8); zt_of["palm"] = H - hc0 + 0.35 * hc0
    if sub in zt_of:
        d = max(min(d, zt_of[sub] / 1.6), MIN_T)
    # v_v23c: the trunk stands under its crown (tree_check crown_off_trunk): trunk foot inside 0.9 of the crown's plan ellipse
    if sub in ("broadleaf", "conifer", "palm", "bare"):
        u = math.hypot(ox / max(L / 2, 1e-6), oy / max(W / 2, 1e-6))
        if u > 0.9:
            ox, oy = ox * 0.9 / u, oy * 0.9 / u
    bare_mode = m.get("bare_mode", "skeleton")
    if sub == "broadleaf":
        zt = zb + 0.3 * ch
        b.add("trunk", "cyl", (0, 0, zt / 2), (d, d, zt), BARK, axis=2)
        b.add("crown", "ell", (ox, oy, zb + ch / 2), (L, W, ch), g)
    elif sub == "conifer":
        zt = zb + 0.25 * ch
        b.add("trunk", "cyl", (0, 0, zt / 2), (d, d, zt), BARK, axis=2)
        b.add("crown", "cone", (ox, oy, zb + ch / 2), (L, W, ch), g)
    elif sub == "palm":                                           # slender stem + one flattened crown at the top (spec v0.3 tree row)
        hc = ch if m.get("keep_crown") else max(min(ch, 0.6 * H), 0.8)   # palm head = measured crown, else at most the top 60 %
        zc = H - hc; zt = zc + 0.35 * hc
        if os.environ.get("OT_PALM", "ball") == "disc":
            # try 2: slender stem to the crown + a flat crown disc at the top (height 0.3 x the measured crown width, 0.6-1.5 m)
            ds = float(min(d, 0.45)); hd = float(np.clip(0.3 * min(L, W), 0.6, 1.5)); zc2 = H - hd
            b.add("trunk", "cyl", (0, 0, (zc2 + 0.35 * hd) / 2), (ds, ds, zc2 + 0.35 * hd), BARK, axis=2)
            b.add("crown", "ell", (ox, oy, zc2 + hd / 2), (L, W, hd), g)
        elif os.environ.get("OT_PALM", "ball") == "fronds":
            # slender tall stem to the top + a flat radial frond crown (8 drooping blades), crown span = the measured
            # plan extent (L x W from the LiDAR-fitted crown / box); no ball
            ds = float(min(d, 0.45)); top = H - 0.3
            b.add("trunk", "cyl", (0, 0, top / 2), (ds, ds, top), BARK, axis=2)
            b.add("head", "cyl", (ox, oy, top + 0.15), (max(1.6 * ds, 0.3), max(1.6 * ds, 0.3), 0.4), g, axis=2)
            pitch = math.radians(25.0)
            for i in range(8):
                th = i * math.pi / 4; rx, ry = L / 2 * math.cos(th), W / 2 * math.sin(th); ln = max(math.hypot(rx, ry), 0.6)
                wd = max(0.25, 0.18 * ln); R = Rz(th) @ np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
                c = np.array([ox, oy, top + 0.1]) + R @ np.array([ln / 2, 0, 0])
                b.add("frond", "box", tuple(c), (ln, wd, 0.08), g, R=R)
        else:
            b.add("trunk", "cyl", (0, 0, zt / 2), (d, d, zt), BARK, axis=2)
            b.add("crown", "ell", (ox, oy, zc + hc / 2), (L, W, hc), g)
    elif sub == "bare" and bare_mode == "envelope":
        # v_v23c: leafless tree = trunk + the envelope of its branch mass (fine twigs return LiDAR / block the view like a crown),
        # bark coloured so it reads as leafless; geometry as broadleaf (one trunk + one ellipsoid)
        zt = zb + 0.3 * ch
        b.add("trunk", "cyl", (0, 0, zt / 2), (d, d, zt), BARK, axis=2)
        b.add("crown", "ell", (ox, oy, zb + ch / 2), (L, W, ch), TWIGS)
    elif sub == "bare":
        # Weber-Penn (Sapling Tree Gen) style skeleton, levels = 2: trunk leader to 0.8 of the crown, primary branches spread
        # between baseSize (crown base) and 0.65 of the leader with rotate = 137.5 deg (golden angle), downAngle 62 -> 28 deg
        # from vertical (lower branches flatter), length to the measured crown envelope; one secondary branch per primary.
        zt = zb + 0.8 * ch
        b.add("trunk", "cyl", (0, 0, zt / 2), (d, d, zt), BARK, axis=2)
        c = np.array([ox, oy, zb + ch / 2]); s = np.array([L / 2, W / 2, ch / 2])
        n = int(np.clip(round((L + W) / 2 / 1.6), 4, 6))
        for i in range(n):
            t = (i + 0.5) / n
            z0 = zb + t * 0.65 * (zt - zb); p0 = np.array([0.0, 0.0, z0])
            phi = math.radians(137.5 * i + 20); a = math.radians(62 - 34 * t)
            u = np.array([math.sin(a) * math.cos(phi), math.sin(a) * math.sin(phi), math.cos(a)])
            ln = 0.9 * _ell_exit(p0, u, c, s)
            db = max(MIN_T + 0.005, 0.5 * d * (1 - 0.3 * t))
            if ln * math.pi * db * db / 4 < 0.0021:
                continue
            p1 = p0 + u * ln; b.rod("branch", p0, p1, db, BARK)
            q0 = p0 + u * 0.55 * ln; a2 = max(a - math.radians(30), math.radians(8)); phi2 = phi + math.radians(40 if i % 2 else -40)
            u2 = np.array([math.sin(a2) * math.cos(phi2), math.sin(a2) * math.sin(phi2), math.cos(a2)])
            l2 = min(0.5 * ln, 0.9 * _ell_exit(q0, u2, c, s)); d2 = MIN_T + 0.005
            if l2 * math.pi * d2 * d2 / 4 >= 0.0021:
                b.rod("twig", q0, q0 + u2 * l2, d2, BARK)
    elif sub == "shrub":
        b.add("crown", "ell", (ox, oy, H / 2), (L, W, H), g)
    elif sub == "hedge":
        b.add("body", "box", (ox, oy, H / 2), (L, W, H), g)
    else:
        raise ValueError(sub)
    return b.P


# ------------------------------------------------------------------ signs (origin = panel centre, +x = normal)
def sign_parts(shape, w, h, t=0.06, color="white", pole=None, gantry=False):
    """pole: None (no pole drawn: the object has its own / no evidence) or dict(down=metres from panel centre to the foot,
    d=diameter, up=metres the post rises above the panel centre)"""
    b = B(); col = SIGN_RGB.get(color, SIGN_RGB["white"]); t = max(t, MIN_T)
    if gantry or shape == "rect":
        b.add("face", "box", (0, 0, 0), (t, w, h), col)
        if gantry:
            for z in (-0.25 * h, 0.25 * h):
                b.add("rail", "box", (-t / 2 - 0.06, 0, z), (0.12, w, 0.12), POLE)
    elif shape == "circle":
        s = min(w, h); b.add("face", "cyl", (0, 0, 0), (t, s, s), col, axis=0)
    elif shape == "diamond":
        s = min(w, h) / math.sqrt(2); b.add("face", "box", (0, 0, 0), (t, s, s), col, R=Rx(math.pi / 4))
    elif shape in ("triangle", "triangle_down"):
        R = Rx(math.pi) if shape == "triangle_down" else None
        b.add("face", "cone", (0, 0, 0), (t, w, h), col, R=R)
    elif shape == "octagon":
        s = min(w, h); a = s * math.tan(math.pi / 8)
        for k in range(4):
            b.add("face", "box", (0, 0, 0), (t, s, a), col, R=Rx(k * math.pi / 4))
    elif shape == "crossbuck":                                    # two crossed boards (railroad crossing)
        s = min(w, h); bw = max(0.18 * s, MIN_T); ln = (s - bw * 0.7071) / 0.7071
        for a in (math.pi / 4, -math.pi / 4):
            b.add("face", "box", (0, 0, 0), (t, ln, bw), col, R=Rx(a))
    elif shape == "pentagon":
        hb = 0.6 * h; b.add("face", "box", (0, 0, -h / 2 + hb / 2), (t, w, hb), col)
        b.add("face", "cone", (0, 0, -h / 2 + hb + (h - hb) / 2), (t, w * 1.0, h - hb), col)
    else:
        raise ValueError(shape)
    if pole:
        d = float(pole.get("d", 0.08)); up = float(pole.get("up", 0.0)); down = float(pole["down"])
        x = -(t / 2 + d / 2)
        b.add("pole", "cyl", (x, 0, (up - down) / 2), (d, d, up + down), POLE, axis=2)
    return b.P


# ------------------------------------------------------------------ traffic-light heads (origin = head centre, +x = facing)
def light_head_parts(arr, n, D, w, h):
    """arr 'v' (lamps stacked vertically) or 'h' (side by side); n lamps; D, w, h = head box depth / width / height"""
    b = B(); n = int(n)
    D = max(D, 0.2); xf = D / 2 - 0.06                          # housing front face; lenses + visors in front of it
    b.add("housing", "box", (-0.03, 0, 0), (D - 0.06, w, h), HOUSING)    # fills the head box; lenses proud of its front face
    cell = (h / n) if arr == "v" else (w / n)
    ld = max(0.7 * min(cell, w if arr == "v" else h), 0.16)
    for i in range(n):
        off = (h / 2 - cell * (i + 0.5)) if arr == "v" else (-w / 2 + cell * (i + 0.5))
        c = (xf + 0.04, 0, off) if arr == "v" else (xf + 0.04, off, 0)
        b.add("lens", "cyl", c, (0.08, ld, ld), LENS[min(i, 4)], axis=0)
        vz = off + ld / 2 + 0.03 if arr == "v" else ld / 2 + 0.03
        vl = 0.2; vc = (xf + vl / 2, 0, vz) if arr == "v" else (xf + vl / 2, off, vz)
        if vl * ld * MIN_T >= 0.0021:
            b.add("visor", "box", vc, (vl, ld, MIN_T), HOUSING)
    return b.P


# ------------------------------------------------------------------ street furniture (origin = footprint centre on the ground)
def furniture_parts(sub, L, W, H, oid="x"):
    b = B()
    if sub == "cone":
        hb = MIN_T; b.add("base", "box", (0, 0, hb / 2), (0.95 * L, 0.95 * W, hb), CONE_OR)
        cw = float(os.environ.get("OT_CONE_W", "0.75"))      # test: body base width share of the box (0.75 = v_v23)
        b.add("body", "cone", (0, 0, hb + (H - hb) / 2), (cw * L, cw * W, H - hb), CONE_OR)
    elif sub == "barrier_jersey":
        b.add("base", "box", (0, 0, 0.15 * H), (L, W, 0.3 * H), CONCRETE)
        b.add("wall", "box", (0, 0, 0.3 * H + 0.275 * H), (L, 0.55 * W, 0.55 * H), CONCRETE)
        b.add("cap", "box", (0, 0, 0.85 * H + 0.075 * H), (L, 0.4 * W, 0.15 * H), CONCRETE)
    elif sub == "barrier_water":
        b.add("body", "box", (0, 0, 0.4 * H), (L, W, 0.8 * H), CONE_OR)
        b.add("ridge", "box", (0, 0, 0.9 * H), (L, 0.5 * W, 0.2 * H), WHITE)
    elif sub == "barrier_fence":
        fh = 0.08
        for sx in (-1, 1):
            b.add("foot", "box", (sx * (L / 2 - 0.1), 0, fh / 2), (0.2, W, fh), METAL)
            b.add("post", "cyl", (sx * (L / 2 - 0.1), 0, fh + (H - fh) / 2), (0.06, 0.06, H - fh), METAL, axis=2)
        for z in (fh + 0.1, H - 0.05):
            b.add("rail", "cyl", (0, 0, z), (L - 0.2, 0.06, 0.06), METAL, axis=0)
        b.add("panel", "box", (0, 0, fh + 0.1 + (H - fh - 0.15) / 2), (L - 0.26, MIN_T, H - fh - 0.25), METAL)
    elif sub == "barrier_sawhorse":                              # Type-III barricade: two uprights on cross feet + boards
        for sx in (-1, 1):
            b.add("foot", "box", (sx * (L / 2 - 0.1), 0, 0.04), (0.08, W, 0.08), WHITE)
            b.add("leg", "box", (sx * (L / 2 - 0.1), 0, H / 2), (0.07, 0.07, H), WHITE)
        for z in (0.5 * H, 0.82 * H):
            b.add("board", "box", (0, 0.06, z), (L, MIN_T, 0.2 * H), CONE_OR)
    elif sub == "bollard":
        dd = min(L, W); b.add("post", "cyl", (0, 0, (H - 0.06) / 2), (dd, dd, H - 0.06), METAL, axis=2)
        b.add("cap", "ell", (0, 0, H - 0.06), (dd, dd, 0.12), METAL)
    elif sub == "hydrant":
        dd = min(L, W)
        b.add("base", "cyl", (0, 0, 0.06 * H), (0.95 * dd, 0.95 * dd, 0.12 * H), HYDRANT, axis=2)
        b.add("body", "cyl", (0, 0, 0.12 * H + 0.35 * H), (0.6 * dd, 0.6 * dd, 0.7 * H), HYDRANT, axis=2)
        b.add("cap", "ell", (0, 0, 0.84 * H), (0.65 * dd, 0.65 * dd, 0.32 * H), HYDRANT)
        b.add("nozzle", "cyl", (0, 0, 0.6 * H), (0.22 * H, dd, 0.22 * H), HYDRANT, axis=1)
    elif sub == "bin":
        b.add("body", "cyl", (0, 0, 0.46 * H), (0.92 * L, 0.92 * W, 0.92 * H), METAL, axis=2)
        b.add("lid", "cyl", (0, 0, 0.96 * H), (L, W, 0.08 * H), POLE, axis=2)
    elif sub == "bench":
        sh = min(0.45, 0.5 * H)
        b.add("seat", "box", (0, 0.05 * W, sh), (L, 0.75 * W, 0.06), WOOD)
        b.add("back", "box", (0, -W / 2 + 0.05, sh + (H - sh) / 2), (L, 0.06, H - sh), WOOD)
        for sx in (-1, 1):
            b.add("leg", "box", (sx * (L / 2 - 0.1), 0, sh / 2), (0.06, 0.8 * W, sh), METAL)
    elif sub == "shelter":
        rt = 0.12
        b.add("roof", "box", (0, 0, H - rt / 2), (L, W, rt), METAL)
        b.add("back", "box", (0, -W / 2 + 0.06, 0.15 + (H - rt - 0.3) / 2), (L - 0.2, MIN_T, H - rt - 0.3), GLASS)
        b.add("side", "box", (L / 2 - 0.06, -0.1 * W, 0.15 + (H - rt - 0.3) / 2), (MIN_T, 0.7 * W, H - rt - 0.3), GLASS)
        for sx in (-1, 1):
            for sy in (-1, 1):
                b.add("post", "cyl", (sx * (L / 2 - 0.08), sy * (W / 2 - 0.08), (H - rt) / 2), (0.1, 0.1, H - rt), METAL, axis=2)
        b.add("bench", "box", (0, -W / 2 + 0.35, 0.45), (0.6 * L, 0.4, 0.06), WOOD)
    elif sub == "utility_pole":
        dd = max(0.2, min(L, W, 0.35)); b.add("pole", "cyl", (0, 0, H / 2), (dd, dd, H), WOOD, axis=2)
        b.add("crossarm", "box", (0, 0, H - 0.6), (0.12, max(L, W, 2.0), 0.12), WOOD)
    else:
        raise ValueError(sub)
    return b.P


def part_corners(p):
    s = np.array(p["size"], float) / 2; R = np.array(p["R"], float)
    if p.get("shape") == "cyl":
        pass
    C = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
    return C @ R.T + np.array(p["center"], float)


def check_parts(P):
    """(min_thick, min_vol_L, n_roles)"""
    th = min(min(p["size"]) for p in P); vol = min(float(np.prod(p["size"])) for p in P) * 1000
    if any(p["shape"] in ("cyl", "ell", "cone") for p in P):
        k = {"cyl": math.pi / 4, "ell": math.pi / 6, "cone": math.pi / 12, "box": 1.0}
        vol = min(float(np.prod(p["size"])) * k[p["shape"]] for p in P) * 1000
    return th, vol, len({p["role"] for p in P})


TEMPLATES = {
    "tree": ["broadleaf", "conifer", "palm", "bare", "shrub", "hedge"],
    "sign": ["circle", "rect", "diamond", "triangle", "triangle_down", "octagon", "pentagon", "crossbuck", "gantry"],
    "light": ["v3", "v4", "v5", "h3", "h4", "h5", "h2", "single"],
    "furniture": ["cone", "barrier_jersey", "barrier_water", "barrier_fence", "barrier_sawhorse", "bollard", "hydrant", "bin", "bench",
                  "shelter", "utility_pole"],
}
