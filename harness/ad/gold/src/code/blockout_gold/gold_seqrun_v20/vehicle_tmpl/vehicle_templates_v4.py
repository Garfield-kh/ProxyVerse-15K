"""vehicle_tmpl v4 (rollout121_v4): v3 + 'straight_truck' (long-nose rigid truck: hood + cab + high cargo body on the same
chassis; = box_truck with the longnose head, its own name so it is never mixed with the tractor), 'pickup_crew' (crew / double cab:
cab 0.45 L, bed side walls up to 0.68 H, shorter bed), and three simple construction machines sized by the GT box: 'excavator'
(tracks + upper house + cab + boom + arm + bucket), 'crane' (wheeled carrier + cab + turret + long boom), 'loader' (wheels + rear body +
cab + lift arms + front bucket).  All other templates are byte-identical to v3.  (v3 doc follows)
vehicle_tmpl v3 (rollout121_v3,; + 'convertible' = sedan lower body + low windshield, no cabin / roof): v2 with the SUV greenhouse back to the v1 shape (fixed, no env switch); mpv kept. (v2 doc follows)
vehicle_tmpl v2 (rollout121_v2): v1 + mpv template + SUV greenhouse to the tail. Parametric vehicle templates (deterministic, no scene judgement inside).

Local frame = the GT box frame: origin at the box centre, +x = vehicle front (GT convention), +y = left, +z = up; L, W, H = GT box size.
Every template stays inside the box [-L/2, L/2] x [-W/2, W/2] x [-H/2, H/2] (tilted glass is inset so its corners stay inside),
wheels touch the box bottom (= ground under a GT box), and every part is >= 5 cm in its thinnest dimension and >= 2 L
(fragment rule).  Proportions below are template shape specs (registered once for all scenes), not per-scene guesses.

Templates (<= 8 part roles each):
  sedan       body, cabin(glass), roof, windshield, rear_window, wheel x4
  convertible (v3) open-top car: the sedan lower body (same belt / clearance / wheels) + a low windshield whose top is
              the box top (roof folded down: the GT box height is the windshield frame); no cabin, roof or rear window
  hatchback   as sedan, short tail (no boot), steep rear window
  suv         body, cabin(glass), roof, windshield, wheel x4 (tall belt line; v2: greenhouse runs back to the tail = upright hatch)
  mpv         body, cabin(glass), roof, windshield, rear_window, wheel x4 (v2: minivan -- low one-box, short sloped hood, long raked windshield)
  van         body, upper_body, window_band(glass), windshield, wheel x4 (one-box shape)
  pickup      body, cab(glass), roof, windshield, bed(tray, open top), wheel x4
  box_truck   cab, windshield, cargo, chassis, wheel x4/x6; head 'cabover' (default) or 'longnose' (+ hood)
  semi_tractor hood, cab, windshield, chassis, fifth_wheel, wheel x6; head 'longnose' (default, bonneted) or 'cabover' (no hood)
  bus         body, window_band(glass), windshield, joint (bendy only), wheel x4/x6
  trailer     box trailer (L >= 5 m and H >= 2.3 m): cargo, chassis, landing_gear x2, wheel x4/x6
              utility trailer (smaller): bed(tray), tongue, wheel x2
  motorcycle  wheel x2, body, seat, fork, handlebar
  bicycle     wheel x2, frame x3 (top / down / seat tube), seat, handlebar
  box         (v2 fallback, subtype not determined) one solid box = the GT box (like the original Waymo 'vehicle' box)
  vehicle     (subtype not determined; v2: only nuScenes construction) body, upper_body, wheel x4 -- no glass / cabin shape, so it does not pretend to be a car
"""
import math, sys
import numpy as np

TYRE, GLASS, CARGO, DARK = (0.14, 0.14, 0.15), (0.42, 0.44, 0.47), (0.72, 0.72, 0.70), (0.30, 0.30, 0.32)
CAR_COLORS = [(0.85, 0.128, 0.128), (0.186, 0.62, 0.457), (0.85, 0.128, 0.669), (0.24, 0.62, 0.186), (0.489, 0.128, 0.85),
              (0.566, 0.62, 0.186), (0.128, 0.308, 0.85), (0.62, 0.349, 0.186), (0.128, 0.85, 0.85), (0.62, 0.186, 0.349),
              (0.128, 0.85, 0.308), (0.566, 0.186, 0.62), (0.489, 0.85, 0.128), (0.24, 0.186, 0.62), (0.85, 0.669, 0.128),
              (0.186, 0.457, 0.62)]  # = gpu_render.CAR_COLORS (same identity palette the renders already use)
import os
SUV_V1 = (0.58, -0.09, 0.12, 0.03)   # v1 greenhouse (ablation: VT_SUV=v1)
SUV_V2 = (0.70, -0.13, 0.12, 0.0)    # v2: greenhouse back edge at -0.48 L
TEMPLATES = ("sedan", "convertible", "hatchback", "suv", "mpv", "van", "pickup", "pickup_crew", "box_truck", "straight_truck", "semi_tractor", "bus", "trailer", "motorcycle", "bicycle", "box", "vehicle", "excavator", "crane", "loader")
MIN_T = 0.05


def body_color(oid):
    import hashlib
    h = int(hashlib.md5(str(oid).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF   # same as gpu_render.h01
    return CAR_COLORS[int(h * len(CAR_COLORS)) % len(CAR_COLORS)]


def _roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class _B:
    def __init__(self):
        self.P = []

    def box(self, role, x, y, z, l, w, h, rgb, shape="box", R=None, axis=None, **kw):
        l, w, h = max(l, MIN_T), max(w, MIN_T), max(h, MIN_T)
        d = dict(shape=shape, center=[float(x), float(y), float(z)], size=[float(l), float(w), float(h)],
                 R=(R if R is not None else np.eye(3)).tolist(), rgb=[float(c) for c in rgb], role=role)
        if axis is not None:
            d["axis"] = axis
        d.update(kw)
        self.P.append(d)

    def wheel(self, x, y, z0, r, tw):
        self.box("wheel", x, y, z0 + r, 2 * r, tw, 2 * r, TYRE, shape="cyl", axis=1)

    def slope(self, role, x0, x1, z0, z1, w, rgb, t=0.06):
        """thin slab from (x0, z0) to (x1, z1) (glass), inset so the tilted corners stay inside the [x0, x1] x [z0, z1] cell"""
        dx, dz = x1 - x0, z1 - z0; ln = math.hypot(dx, dz)
        a = math.atan2(dz, dx)               # rotation about local y: +x tilts toward -z for positive angle -> use -a
        ln_in = max(ln - t * 1.2, MIN_T)
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        # shift the slab inward (towards the cabin side) by t/2 along its normal
        nx, nz = -dz / ln, dx / ln
        sgn = -1 if dx > 0 else 1
        self.box(role, cx + sgn * nx * t * 0.5, 0, cz + sgn * nz * t * 0.5, ln_in, w, t, rgb, R=_roty(-a))


def _car_family(B, vt, L, W, H, col):
    z0 = -H / 2
    r = float(np.clip(0.21 * H, 0.27, 0.37)); tw = min(0.25, 0.14 * W)
    wy = W / 2 - tw / 2 - 0.01
    belt = {"sedan": 0.56, "convertible": 0.56, "hatchback": 0.56, "suv": 0.58, "pickup": 0.58, "pickup_crew": 0.58}[vt] * H
    zc = z0 + 0.55 * r                                  # body underside (ground clearance)
    zb = z0 + belt                                      # belt line
    zt = z0 + H                                         # roof top
    if vt in ("pickup", "pickup_crew"):
        if vt == "pickup":
            cab_l = 0.30 * L; cab_x = 0.10 * L             # cab centre
            bed_top = zb + 0.04 * H                         # bed side walls (0.62 H)
        else:                                               # v4 crew / double cab (4 doors, nuScenes 0542 Ram 1500 photo): same hood,
            cab_l = 0.45 * L; cab_x = 0.25 * L - cab_l / 2  # cab 0.45 L reaching back from the same front edge (0.25 L) -> shorter bed
            bed_top = z0 + (float(os.environ["VT4_CREW_RAIL"]) if os.environ.get("VT4_CREW_RAIL") else 0.68) * H   # full-size US pickup bed rails ~0.65-0.70 H (env: ablation only)
        hood_l = L / 2 - (cab_x + cab_l / 2)
        bed_x0, bed_x1 = -L / 2, cab_x - cab_l / 2 - 0.06
        B.box("body", (L / 2 + bed_x1) / 2, 0, (zc + zb) / 2, L / 2 - bed_x1, W * 0.98, zb - zc, col)     # hood + under-cab block
        B.box("bed", (bed_x0 + bed_x1) / 2, 0, ((zc + zb + 0.04 * H) / 2 if vt == "pickup" else (zc + bed_top) / 2), bed_x1 - bed_x0, W * 0.98,
              (zb + 0.04 * H - zc if vt == "pickup" else bed_top - zc), col,
              shape="tray", t=0.06, floor=max(0.08, 0.45 * (zb - zc)))
        xf = cab_x + cab_l / 2; wf = min(0.11 * L, hood_l * 0.6)
        cab_top = zt - 0.07
        B.box("cab", cab_x - wf / 2, 0, (zb + cab_top) / 2, cab_l - wf, 0.86 * W, cab_top - zb, GLASS)
        B.box("roof", cab_x - wf / 2, 0, zt - 0.035, cab_l - wf, 0.88 * W, 0.07, col)
        B.slope("windshield", xf - wf, xf, cab_top, zb, 0.84 * W, GLASS)
        xs = (0.33 * L, -0.30 * L)
    elif vt == "convertible":                           # v3: sedan lower body, windshield only (no cabin / roof)
        B.box("body", 0, 0, (zc + zb) / 2, L, W * 0.98, zb - zc, col)
        rl, cx, wf = 0.42, -0.05, 0.15                  # = sedan greenhouse front edge / windshield run
        x_front = cx * L + rl * L / 2
        B.slope("windshield", x_front, x_front + wf * L, zt - 0.02, zb, 0.84 * W, GLASS)
        xs = (0.31 * L, -0.30 * L)
    else:
        rl, cx, wf, wb = {"sedan": (0.42, -0.05, 0.15, 0.12), "hatchback": (0.50, -0.10, 0.15, 0.06),
                          "suv": SUV_V1}[vt]   # v3: SUV greenhouse = v1 (0.58 / -0.09 / wb 0.03, sloped rear window; 12866 Lexus RX photo + opt group)   # v2: SUV greenhouse back edge at -0.48 L (v1 0.58 / -0.09 / wb 0.03 -> -0.38 L)
        tail = 0.0 if vt != "hatchback" else 0.0
        B.box("body", 0, 0, (zc + zb) / 2, L - tail, W * 0.98, zb - zc, col)
        top = zt - 0.07
        x_front = cx * L + rl * L / 2; x_back = cx * L - rl * L / 2
        # greenhouse = glass box between the rear window and the windshield, roof slab on top
        B.box("cabin", cx * L, 0, (zb + top) / 2, rl * L, 0.86 * W, top - zb, GLASS)
        B.box("roof", cx * L, 0, zt - 0.035, rl * L, 0.88 * W, 0.07, col)
        B.slope("windshield", x_front, x_front + wf * L, top, zb, 0.84 * W, GLASS)
        if wb * L > 0.12:
            B.slope("rear_window", x_back - wb * L, x_back, zb, top, 0.84 * W, GLASS)
        xs = (0.31 * L, -0.30 * L) if vt != "hatchback" else (0.32 * L, -0.32 * L)
    for x in xs:
        for s in (-1, 1):
            B.wheel(x, s * wy, z0, r, tw)


def _mpv(B, L, W, H, col):
    """minivan / MPV (v2): one-box passenger shape -- short sloped hood (~0.14 L), long raked windshield, greenhouse to the tail with a
    slightly raked rear hatch, belt line lower than a van (0.50 H), roof full length behind the windshield."""
    z0 = -H / 2; r = float(np.clip(0.19 * H, 0.30, 0.36)); tw = min(0.25, 0.13 * W); wy = W / 2 - tw / 2 - 0.01
    zc = z0 + 0.55 * r; zb = z0 + 0.50 * H; zt = z0 + H; top = zt - 0.07
    B.box("body", 0, 0, (zc + zb) / 2, L, W * 0.98, zb - zc, col)
    x_hood = L / 2 - 0.14 * L                         # end of the hood = foot of the windshield
    x_wtop = x_hood - 0.16 * L                        # top of the windshield (long rake)
    x_back = -L / 2 + 0.02 * L                        # rear hatch top
    B.box("cabin", (x_wtop + x_back) / 2, 0, (zb + top) / 2, x_wtop - x_back, 0.88 * W, top - zb, GLASS)
    B.box("roof", (x_wtop + x_back) / 2, 0, zt - 0.035, x_wtop - x_back, 0.90 * W, 0.07, col)
    B.slope("windshield", x_wtop, x_hood, top, zb, 0.86 * W, GLASS)
    for x in (0.32 * L, -0.31 * L):
        for s in (-1, 1):
            B.wheel(x, s * wy, z0, r, tw)


def _van(B, L, W, H, col):
    z0 = -H / 2; r = float(np.clip(0.17 * H, 0.30, 0.38)); tw = min(0.25, 0.13 * W); wy = W / 2 - tw / 2 - 0.01
    zc = z0 + 0.55 * r; zb = z0 + 0.46 * H; zt = z0 + H
    nose = min(0.12 * L, 0.75)                        # short bonnet
    B.box("body", 0, 0, (zc + zb) / 2, L, W * 0.98, zb - zc, col)
    up_l = L - nose
    if VAN_NARROW:                                    # v4: roof narrower than the body, sides lean in (HiAce / Transit photos)
        wt, wb_ = 0.80 * W, 0.94 * W; tpan = 0.06
        B.box("upper_body", -nose / 2, 0, (zb + zt) / 2, up_l, wt, zt - zb, col)
        a = math.atan2((wb_ - wt) / 2, zt - zb); ln = math.hypot((wb_ - wt) / 2, zt - zb) - tpan * 1.2
        c, s_ = math.cos(a), math.sin(a)
        for sg in (-1, 1):
            Rx = np.array([[1, 0, 0], [0, c, -sg * s_], [0, sg * s_, c]])      # lean the side panel in towards the roof
            yc = sg * ((wb_ + wt) / 4 - tpan / 2 * c)
            B.box("side_panel", -nose / 2, yc, (zb + zt) / 2, up_l, tpan, ln, col, R=Rx)
    else:
        B.box("upper_body", -nose / 2 - 0.0, 0, (zb + zt) / 2, up_l - 0.0, W * 0.94, zt - zb, col)
    B.box("window_band", -nose / 2 + 0.05 * L, 0, zb + 0.55 * (zt - zb), up_l * 0.78, W * 0.96, 0.30 * (zt - zb), GLASS)
    xf = L / 2 - nose
    B.slope("windshield", xf - 0.0, L / 2 - 0.02, zb + 0.75 * (zt - zb), zb, 0.86 * W, GLASS)
    for x in (0.34 * L, -0.30 * L):
        for s in (-1, 1):
            B.wheel(x, s * wy, z0, r, tw)


def _box_truck(B, L, W, H, col, head="cabover"):
    """head = 'cabover' (flat front, cab over the engine; the pilot template) or 'longnose' (conventional: hood in front of the cab)"""
    z0 = -H / 2; r = float(np.clip(0.13 * H, 0.38, 0.52)); tw = 0.30; wy = W / 2 - tw / 2 - 0.01
    zch = z0 + r + 0.10
    cab_top = z0 + min(H, max(0.78 * H, 2.4 if H > 3 else 0.78 * H))
    if head == "longnose":
        hood = float(np.clip(0.17 * L, 1.0, 1.6)); cab = float(np.clip(0.17 * L, 1.3, 2.0)); front = hood + cab
    else:
        cab = float(np.clip(0.28 * L, 1.6, 2.5)); front = cab
    B.box("chassis", -front / 2 + 0.1, 0, zch + 0.12, L - front - 0.3, 0.75 * W, 0.24, DARK)
    if head == "longnose":
        xh1 = L / 2 - 0.02; xh0 = xh1 - hood; xc0 = xh0 - cab
        hz = z0 + min(max(0.45 * H, 1.4), cab_top - z0 - 0.35)
        B.box("hood", (xh0 + xh1) / 2, 0, (zch - 0.15 + hz) / 2, hood, W * 0.85, hz - zch + 0.15, col)
        B.box("cab", (xc0 + xh0) / 2, 0, (zch - 0.15 + cab_top) / 2, cab, W * 0.97, cab_top - zch + 0.15, col)
        wz0 = hz + 0.08; wz1 = min(cab_top - 0.12, hz + 0.9)
        B.slope("windshield", xh0, xh0 + 0.22, wz1, wz0, 0.85 * W, GLASS)
        x_front_axle = xh0 + 0.2
    else:
        B.box("cab", L / 2 - 0.04 - cab / 2, 0, (zch - 0.15 + cab_top) / 2, cab - 0.04, W * 0.97, cab_top - zch + 0.15, col)
        B.box("windshield", L / 2 - 0.03, 0, cab_top - 0.32 * (cab_top - zch), 0.06, 0.85 * W, 0.34 * (cab_top - zch), GLASS)
        x_front_axle = L / 2 - cab * 0.5
    gap = 0.15; x1 = L / 2 - front - gap; x0 = -L / 2
    zc0 = zch + 0.24
    B.box("cargo", (x0 + x1) / 2, 0, (zc0 + z0 + H) / 2, x1 - x0, W, z0 + H - zc0, CARGO)
    xs = [x_front_axle, -L / 2 + max(1.3, 0.2 * L)]
    if L > 8.5:
        xs.append(xs[-1] + 2 * r + 0.15)
    for x in xs:
        for s in (-1, 1):
            B.wheel(x, s * wy, z0, r, tw)


def _semi_tractor(B, L, W, H, col, head="longnose"):
    """head = 'longnose' (conventional / bonneted tractor, US style; the pilot template): hood, cab + sleeper, open frame behind;
    'cabover' (flat-fronted tractor, common in Asia / Europe): full-height cab at the very front, open frame behind"""
    z0 = -H / 2; r = float(np.clip(0.13 * H, 0.42, 0.52)); tw = 0.30; wy = W / 2 - tw / 2 - 0.01
    zch = z0 + r + 0.15
    B.box("chassis", 0, 0, zch - 0.05, L, 0.80 * W, 0.40, DARK)
    if head == "cabover":
        cab = float(np.clip(0.36 * L, 1.7, 2.4)); xc1 = L / 2 - 0.02; xc0 = xc1 - cab; zt = z0 + H
        B.box("cab", (xc0 + xc1) / 2, 0, (zch - 0.15 + zt) / 2, cab, W * 0.97, zt - zch + 0.15, col)
        B.box("windshield", L / 2 - 0.03, 0, zt - 0.30 * (zt - zch), 0.06, 0.85 * W, 0.32 * (zt - zch), GLASS)
        x_front_axle = xc1 - 0.45 * cab
    else:
        hood = float(np.clip(0.26 * L, 1.2, 1.8)); cab = float(np.clip(0.42 * L, 1.8, 3.2))
        xh1 = L / 2 - 0.02; xh0 = xh1 - hood; xc0 = xh0 - cab
        hz = z0 + max(0.50 * H, 1.6)
        B.box("hood", (xh0 + xh1) / 2, 0, (zch - 0.15 + hz) / 2, hood, W * 0.80, hz - zch + 0.15, col)
        B.box("cab", (xc0 + xh0) / 2, 0, (zch - 0.15 + z0 + H) / 2, cab, W * 0.97, z0 + H - zch + 0.15, col)
        wz0 = hz + 0.1; wz1 = min(z0 + H - 0.25, hz + 0.9)
        B.slope("windshield", xh0, xh0 + 0.22, wz1, wz0, 0.85 * W, GLASS)
        x_front_axle = xh0 + 0.2
    fw_x = (xc0 - L / 2) / 2
    B.box("fifth_wheel", fw_x, 0, zch + 0.15 + 0.06, min(1.2, 0.8 * (xc0 + L / 2)), 0.55 * W, 0.12, DARK)
    xs = [x_front_axle, -L / 2 + 0.55 + r, -L / 2 + 0.55 + 3 * r + 0.15]
    for x in xs:
        for s in (-1, 1):
            B.wheel(x, s * wy, z0, r, tw)


def _bus(B, L, W, H, col, bendy=False):
    z0 = -H / 2; r = float(np.clip(0.14 * H, 0.42, 0.52)); tw = 0.30; wy = W / 2 - tw / 2 - 0.01
    zb = z0 + 0.75 * r; zt = z0 + H
    if bendy:
        jx = 0.12 * L; jl = 0.7
        for a, b in ((jx + jl / 2, L / 2 - 0.04), (-L / 2, jx - jl / 2)):
            B.box("body", (a + b) / 2, 0, (zb + zt) / 2, b - a, W * 0.97, zt - zb, col)
            B.box("window_band", (a + b) / 2, 0, zb + 0.62 * (zt - zb), (b - a) * 0.92, W, 0.30 * (zt - zb), GLASS)
        B.box("joint", jx, 0, (zb + zt) / 2 - 0.05, jl, W * 0.92, zt - zb - 0.15, DARK)
        xs = [L / 2 - 2.6, jx - jl / 2 - 1.2, -L / 2 + 2.6]
    else:
        B.box("body", -0.02, 0, (zb + zt) / 2, L - 0.04, W * 0.97, zt - zb, col)
        B.box("window_band", -0.02 * L, 0, zb + 0.62 * (zt - zb), L * 0.90, W, 0.30 * (zt - zb), GLASS)
        xs = [L / 2 - min(2.6, 0.22 * L), -L / 2 + min(3.2, 0.26 * L)]
        if L > 13.0:
            xs.append(xs[-1] + 2 * r + 0.2)
    B.box("windshield", L / 2 - 0.03, 0, zb + 0.55 * (zt - zb), 0.06, 0.88 * W, 0.55 * (zt - zb), GLASS)
    for x in xs:
        for s in (-1, 1):
            B.wheel(x, s * wy, z0, r, tw)


def _trailer(B, L, W, H, col):
    z0 = -H / 2
    if L >= 5.0 and H >= 2.3:                         # box / semi-trailer
        r = float(np.clip(0.11 * H, 0.40, 0.50)); tw = 0.30; wy = W / 2 - tw / 2 - 0.01
        deck = z0 + min(1.25, 0.32 * H)
        B.box("cargo", 0, 0, (deck + z0 + H) / 2, L, W, z0 + H - deck, CARGO)
        B.box("chassis", 0, 0, deck - 0.13, L - 0.1, 0.80 * W, 0.26, DARK)              # full-length frame under the floor
        lg_x = L / 2 - min(2.2, 0.25 * L)
        for s in (-1, 1):
            B.box("landing_gear", lg_x, s * 0.35 * W, (z0 + deck - 0.26) / 2, 0.12, 0.12, deck - 0.26 - z0, DARK)
        n_ax = 3 if L > 11 else 2
        x_last = -L / 2 + 0.9 + r
        for i in range(n_ax):
            for s in (-1, 1):
                B.wheel(x_last + i * (2 * r + 0.25), s * wy, z0, r, tw)
        bz0, bz1 = z0 + 2 * r * 0.55, deck - 0.26                                         # axle bogie / suspension block between the wheels
        if bz1 - bz0 > 0.08:
            bl = (n_ax - 1) * (2 * r + 0.25) + 2 * r
            B.box("bogie", x_last - r + bl / 2, 0, (bz0 + bz1) / 2, bl, max(0.2, W - 2 * tw - 0.1), bz1 - bz0, DARK)
    else:                                             # utility trailer: open tray on one axle + tongue
        r = float(np.clip(0.25 * H, 0.22, 0.36)); tw = 0.18; wy = W / 2 - tw / 2 - 0.01
        tongue = min(0.25 * L, 1.2); bl = L - tongue
        zb0 = z0 + 1.6 * r; ztop = z0 + H
        B.box("bed", -L / 2 + bl / 2, 0, (zb0 + ztop) / 2, bl, W * 0.98, ztop - zb0, col, shape="tray", t=0.06, floor=0.08)
        B.box("tongue", L / 2 - tongue / 2, 0, zb0 + 0.05, tongue, 0.12, 0.10, DARK)
        for s in (-1, 1):
            B.wheel(-L / 2 + bl * 0.5, s * wy, z0, r, tw)


def _motorcycle(B, L, W, H, col):
    z0 = -H / 2; r = float(np.clip(0.26 * min(L, 2.2), 0.26, 0.34)); r = min(r, 0.42 * H); tw = 0.12
    xf, xr = L / 2 - r, -L / 2 + r
    for x in (xf, xr):
        B.wheel(x, 0, z0, r, tw)
    zb = z0 + r; bl = (xf - xr) * 0.62
    B.box("body", (xf + xr) / 2 + 0.02, 0, zb + 0.12, bl, min(0.36, 0.7 * W), 0.36, col)
    B.box("seat", (xf + xr) / 2 - 0.15 * L, 0, zb + 0.34, 0.32 * L, min(0.28, 0.6 * W), 0.10, DARK)
    hz = min(z0 + H - 0.06, zb + 0.75)
    B.box("fork", xf - 0.05, 0, (zb + hz) / 2, 0.07, 0.16, hz - zb, DARK, R=_roty(-0.35))
    B.box("handlebar", xf - 0.18, 0, hz, 0.07, min(0.70, 0.95 * W), 0.07, DARK)


def _bicycle(B, L, W, H, col):
    z0 = -H / 2; r = float(np.clip(0.21 * L, 0.24, 0.35)); r = min(r, 0.40 * H); tw = 0.05
    xf, xr = L / 2 - r, -L / 2 + r
    for x in (xf, xr):
        B.wheel(x, 0, z0, r, tw)
    zb = z0 + r; zs = min(z0 + H - 0.10, zb + 0.55); xs = xr + 0.35 * (xf - xr); xh = xf - 0.08
    B.box("frame", (xs + xh) / 2, 0, zs - 0.06, xh - xs, 0.07, 0.07, col)                                  # top tube
    dl = math.hypot(xh - xs, zs - 0.06 - zb)
    B.box("frame", (xs + xh) / 2, 0, (zb + zs - 0.06) / 2, dl, 0.07, 0.07, col, R=_roty(math.atan2(zs - 0.06 - zb, xh - xs)))  # down tube
    B.box("frame", xs, 0, (zb + zs) / 2, 0.07, 0.07, zs - zb, col)                                          # seat tube
    B.box("seat", xs - 0.02, 0, zs + 0.035, 0.26, 0.14, 0.07, DARK)
    hz = min(z0 + H - 0.04, zs + 0.06)
    B.box("handlebar", xh, 0, hz, 0.07, min(0.60, 0.95 * W), 0.07, DARK)


BOX_GREY = (0.55, 0.55, 0.56)


def _fullbox(B, L, W, H):
    B.box("body", 0, 0, 0, L, W, H, BOX_GREY)


def _generic(B, L, W, H, col):
    z0 = -H / 2; r = min(float(np.clip(0.18 * H, 0.27, 0.45)), 0.17 * L); tw = min(0.28, 0.14 * W); wy = W / 2 - tw / 2 - 0.01
    zc = z0 + 0.55 * r; zb = z0 + 0.55 * H
    B.box("body", 0, 0, (zc + zb) / 2, L, W * 0.98, zb - zc, col)
    B.box("upper_body", -0.03 * L, 0, (zb + z0 + H) / 2, 0.86 * L, 0.90 * W, z0 + H - zb, col)
    for x in (0.32 * L, -0.30 * L):
        for s in (-1, 1):
            B.wheel(x, s * wy, z0, r, tw)


def _excavator(B, L, W, H, col):
    """v4: tracked excavator (10243 / 0210 photos): two tracks, upper house (engine + counterweight) over the rear half, cab front-left,
    boom rising forward from the house to near the box top, arm down to a bucket at the front end; all scaled by the GT box."""
    z0 = -H / 2; zt = z0 + H
    th = float(np.clip(0.22 * H, 0.5, 1.0)); tl = 0.52 * L; tx = -L / 2 + tl / 2 + 0.02 * L; tw = 0.24 * W
    for s_ in (-1, 1):
        B.box("track", tx, s_ * (W / 2 - tw / 2 - 0.02 * W), z0 + th / 2, tl, tw, th, DARK)
    hz0 = z0 + th; hz1 = z0 + float(np.clip(0.62 * H, th + 0.6, H - 0.3))
    hx0, hx1 = -L / 2 + 0.01 * L, 0.02 * L
    B.box("house", (hx0 + hx1) / 2, 0, (hz0 + hz1) / 2, hx1 - hx0, 0.80 * W, hz1 - hz0, col)
    cz1 = min(zt - 0.05, z0 + 0.92 * H); cl = 0.14 * L
    B.box("cab", hx1 - cl / 2, 0.20 * W, (hz0 + cz1) / 2, cl, 0.32 * W, cz1 - hz0, GLASS)
    bt = float(np.clip(0.12 * H, 0.25, 0.6)); bw = 0.14 * W
    bx0, bz0 = hx1 - 0.02 * L, hz1 - 0.1 * H; bx1, bz1 = 0.24 * L, zt - bt * 0.8
    B.slope("boom", bx0, bx1, bz0, bz1, bw, col, t=bt)
    ax1, az1 = 0.44 * L, z0 + 0.30 * H
    B.slope("arm", bx1, ax1, bz1, az1, bw * 0.85, col, t=bt * 0.8)
    bl = L / 2 - 0.42 * L - 0.01; bh = 0.26 * H
    B.box("bucket", 0.42 * L + bl / 2, 0, z0 + 0.03 * H + bh / 2, bl, 0.26 * W, bh, DARK)


def _crane(B, L, W, H, col):
    """v4: truck / mobile crane: low wheeled carrier, driver cab at the front, slewing turret over the rear axles, long boom laid along
    the carrier rising slightly to the front; all scaled by the GT box."""
    z0 = -H / 2; zt = z0 + H
    r = float(np.clip(0.13 * H, 0.42, 0.6)); tw = 0.30; wy = W / 2 - tw / 2 - 0.01
    zch0 = z0 + 0.8 * r; zch1 = z0 + float(np.clip(0.36 * H, 2 * r + 0.2, 0.5 * H))
    B.box("chassis", 0, 0, (zch0 + zch1) / 2, L * 0.98, 0.92 * W, zch1 - zch0, col)
    cl = float(np.clip(0.14 * L, 1.2, 2.2)); cz1 = z0 + float(np.clip(0.62 * H, zch1 - z0 + 0.6, 0.85 * H))
    B.box("cab", L / 2 - 0.01 - cl / 2, 0.22 * W, (zch1 + cz1) / 2, cl, 0.45 * W, cz1 - zch1, GLASS)
    tx = -0.25 * L; tl = 0.24 * L; tz1 = z0 + 0.72 * H
    B.box("turret", tx, 0, (zch1 + tz1) / 2, tl, 0.80 * W, tz1 - zch1, col)
    bt = float(np.clip(0.14 * H, 0.35, 0.8))
    B.slope("boom", -0.40 * L, 0.46 * L, tz1 - 0.1 * H, zt - bt * 0.8, 0.30 * W, CARGO, t=bt)
    n_ax = 4 if L > 11 else 3
    xs = np.linspace(L / 2 - 0.12 * L, -L / 2 + 0.12 * L, n_ax)
    for x in xs:
        for s_ in (-1, 1):
            B.wheel(float(x), s_ * wy, z0, r, tw)


def _loader(B, L, W, H, col):
    """v4: wheel loader / backhoe loader / dozer class: four big wheels, rear engine body, cab in the middle, lift arms to a full-width
    bucket at the front; all scaled by the GT box."""
    z0 = -H / 2; zt = z0 + H
    r = float(np.clip(0.24 * H, 0.35, 0.9)); r = min(r, 0.14 * L); tw = min(0.4, 0.18 * W); wy = W / 2 - tw / 2 - 0.01
    bz0 = z0 + 0.6 * r; bz1 = z0 + float(np.clip(0.55 * H, 2 * r, 0.7 * H))
    B.box("body", -0.14 * L, 0, (bz0 + bz1) / 2, 0.68 * L, 0.78 * W, bz1 - bz0, col)
    cz1 = zt - 0.03
    B.box("cab", -0.06 * L, 0, (bz1 + cz1) / 2, 0.22 * L, 0.62 * W, cz1 - bz1, GLASS)
    bkl = 0.14 * L; bkh = float(np.clip(0.38 * H, 0.4, 1.6))
    B.box("bucket", L / 2 - bkl / 2 - 0.005 * L, 0, z0 + 0.03 * H + bkh / 2, bkl, 0.96 * W, bkh, DARK)
    at = float(np.clip(0.08 * H, 0.15, 0.35))
    for s_ in (-1, 1):
        B.box("arm", 0.26 * L, s_ * 0.30 * W, z0 + 0.42 * H, 0.30 * L, 0.10 * W, at, col, R=_roty(0.35))
    for x in (0.22 * L, -0.30 * L):
        for s_ in (-1, 1):
            B.wheel(x, s_ * wy, z0, r, tw)


VAN_NARROW = os.environ.get("VT4_VAN", "narrow") == "narrow"   # v4 default: narrow roof (err_c better on both datasets, REPORT_v4); VT4_VAN=v3 -> v3 van
MOTO_OBJ = os.environ.get("VT4_MOTO", "v3") == "obj"   # v4 default = v3 motorcycle: the object_tmpl moto was worse on nuScenes (REPORT_v4)


def _moto_obj(B, L, W, H):
    sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/object_tmpl'))
    import moto_tmpl as MT
    for p in MT.moto_parts(L, W, H):
        q = dict(p); q["center"] = [float(p["center"][0]), float(p["center"][1]), float(p["center"][2]) - H / 2]; B.P.append(q)


HEADS = {"box_truck": "cabover", "semi_tractor": "longnose"}   # head shape of the pilot templates (used when the photo gives no head vote)


def vehicle_parts(vt, L, W, H, oid, bendy=False, head=None):
    """parts (local box frame, metres) of template vt for a GT box L x W x H; head ('cabover' / 'longnose') for box_truck / semi_tractor"""
    head = head or HEADS.get(vt)
    B = _B(); col = body_color(oid)
    if vt in ("sedan", "convertible", "hatchback", "suv", "pickup", "pickup_crew"):
        _car_family(B, vt, L, W, H, col)
    elif vt == "straight_truck":                           # v4: long-nose rigid truck = box_truck body with the longnose head
        _box_truck(B, L, W, H, col, "longnose")
    elif vt == "excavator":
        _excavator(B, L, W, H, col)
    elif vt == "crane":
        _crane(B, L, W, H, col)
    elif vt == "loader":
        _loader(B, L, W, H, col)
    elif vt == "mpv":
        _mpv(B, L, W, H, col)
    elif vt == "van":
        _van(B, L, W, H, col)
    elif vt == "box_truck":
        _box_truck(B, L, W, H, col, head)
    elif vt == "semi_tractor":
        _semi_tractor(B, L, W, H, col, head)
    elif vt == "bus":
        _bus(B, L, W, H, col, bendy)
    elif vt == "trailer":
        _trailer(B, L, W, H, col)
    elif vt == "motorcycle" and MOTO_OBJ:                 # v4: object_tmpl moto_tmpl.moto_parts (<= 300 tris), moved into the vehicle layer
        _moto_obj(B, L, W, H)
    elif vt == "motorcycle":
        _motorcycle(B, L, W, H, col)
    elif vt == "bicycle":
        _bicycle(B, L, W, H, col)
    elif vt == "box":
        _fullbox(B, L, W, H)
    else:
        _generic(B, L, W, H, col)
    return B.P


def part_corners(p):
    s = np.array(p["size"], float) / 2; R = np.array(p["R"], float); c = np.array(p["center"], float)
    g = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * s
    return g @ R.T + c


def check_parts(P, L, W, H, tol=0.03):
    """(inside, min_thick, min_vol_L, n_roles): all parts inside the box (+tol), thinnest dim, smallest volume"""
    C = np.vstack([part_corners(p) for p in P]); half = np.array([L, W, H]) / 2
    inside = bool(np.all(np.abs(C) <= half + tol))
    th = min(min(p["size"]) for p in P); vol = min(float(np.prod(p["size"])) for p in P) * 1000
    return inside, th, vol, len({p["role"] for p in P})
