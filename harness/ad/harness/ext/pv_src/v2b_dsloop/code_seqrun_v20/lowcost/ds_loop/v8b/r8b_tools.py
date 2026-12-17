#!/usr/bin/env python
"""r8b_tools.py (ds_loop round 8 plan B "template tools"): the teacher/gold template tool chain of the new driving gold (G2) offered to
DeepSeek as TOOLS.  DS only decides WHICH template / HOW to place it (overrides, keep lists, a few bounded knobs); the hard rules
(forbidden road zone, LiDAR see-through, no fragments, no interpenetration, gold isolation) live inside the tools and cannot be switched off.

Layer model (same as the gold, merge_gold3.py): every tool reads the frozen BASE (tmpl/base.json = your scene.json at `begin`) and writes
its own LAYER; `merge` applies all layers to the base by object id with the gold conflict / duplicate / interpenetration checks.
  begin                                  freeze scene.json -> tmpl/base.json (re-run after you edit scene.json; old layers become stale)
  veh   [--set ID=TEMPLATE[:HEAD],..] [--keep ID,..] [--list]        vehicle templates (vehicle_tmpl v4)            -> tmpl/veh/scene.json
  obj   [--set ID=SUBTYPE[:COLOUR],..] [--keep ID,..] [--list]       tree / sign / light / furniture templates (object_tmpl rev23d) -> tmpl/obj/out/scene.json
  bld   [--fb_min M] [--fb_k K] [--dh_min M] [--dh_k K] [--e_align DEG] [--e_near M] [--no_win]
                                         facade slabs -> closed volumes + street rules (gold_v2_bld v3 variant E) + window grid -> tmpl/bld/
  bld   --apply [--only NEW_ID,..] [--skip NEW_ID,..]                choose suggestions building by building           -> tmpl/bld/scene.json
  bldtype [--set NEW_ID=Tn,..]           building type regularisation (building_auto ba_type + ba_tmpl) on the bld layer
  gnd   [--buf M] [--adj M] [--use_lidar 0|1] [--min_piece M2]       top-down ground hole fill (ground_fill v10)       -> tmpl/gnd/scene_filled.json
  merge [--out FILE]                     base + layers -> FILE (default scene_tmpl.json) after the gold checks + self checks; nothing written on FAIL
Every command ends with one line "TMPL_<CMD> ..." (OK / FAIL + counts).
  python r8b_tools.py CMD [--work DIR] [--key KEY] [options]      (harness-side: main env, run by the ds_agent_r8b `tmpl` tool)
Gold isolation: an audit hook refuses to open any file under the gold / blockout / ds_loop result trees except the photo-only caches
(SAM3 masks, vehicle photo votes + crop index) and the sensor packs (_staging / _adref); writes are allowed only inside the work dir."""
import argparse, collections, copy, hashlib, json, math, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); SNAP = os.path.join(HERE, "snap"); C8 = os.path.dirname(HERE)
BAT = os.path.join(C8, "v8t", "bat"); BLD_AUTO = os.path.join(C8, "v8t", "bld_auto.py")
P = os.environ["V2B_PROJ"]; G = f"{P}/blockout/gold_seqrun_v20"
CG = f"{P}/code/blockout_gold"; CVT = f"{CG}/gold_seqrun_v20/vehicle_tmpl"; COT = f"{CG}/gold_seqrun_v20/object_tmpl"
CGF = f"{CG}/gold_seqrun_v20/ground_fill"; CBA = f"{CG}/building_auto"
STG = f"{G}/v2far/_staging"; ADR = f"{G}/v2far/_adref"
PY = sys.executable
sys.dont_write_bytecode = True

# ------------------------------------------------------------------ gold isolation (hard, not switchable)
_R = os.path.realpath
GR = _R(G); BR = _R(f"{P}/blockout")
ALLOW = [re.compile(x) for x in (
    rf"^{re.escape(GR)}/v2far/_staging/", rf"^{re.escape(GR)}/v2far/_adref/",
    rf"^{re.escape(GR)}/gold_v2_bld/v3_all121/[^/]+/detail/sam(/|$)", rf"^{re.escape(GR)}/gold_v2_bld/[^/]+/sam(/|$)",
    rf"^{re.escape(GR)}/gold_v2_bld/typed/[^/]+/sam_shop(/|$)",
    rf"^{re.escape(GR)}/vehicle_tmpl/(vlm|vlm_head|vlm_mpv|vlm_conv|vlm_conv_confirm|vlm_v4/[a-z]+)/[^/]+\.json$",
    rf"^{re.escape(GR)}/vehicle_tmpl/crops/[^/]+/index\.json$")]
WORK = None
_AUDIT = {"refused": []}


def _guard_path(path, write):
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    try:
        p = _R(os.fsdecode(path))
    except Exception:
        return
    w = _R(WORK) if WORK else None
    if w and (p == w or p.startswith(w + "/")):
        return
    if write:
        if p.startswith("/dev/") or p.startswith("/proc/"):
            return
        _AUDIT["refused"].append(("write", p)); raise PermissionError(f"r8b: write outside the work dir refused: {p}")
    if p.startswith(BR + "/") or p.startswith("/tmp/dsloop") or p.startswith(_R("/tmp") + "/dsloop"):
        if any(r.search(p) for r in ALLOW):
            return
        _AUDIT["refused"].append(("read", p)); raise PermissionError(f"r8b: gold / result tree is off limits: {p}")


def _hook(ev, args):
    if ev == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        write = False
        if isinstance(mode, str):
            write = any(c in mode for c in "wax+")
        elif isinstance(flags, int):
            write = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        _guard_path(path, write)
    elif ev in ("os.symlink", "shutil.copyfile"):        # (src, dst): only the destination is written
        if len(args) > 1:
            _guard_path(args[1], True)
    elif ev in ("os.remove", "os.rename", "os.rmdir", "shutil.rmtree", "os.mkdir", "os.truncate"):
        for a in args[:2]:
            if isinstance(a, (str, bytes, os.PathLike)):
                _guard_path(a, True)


def install_guard(work):
    global WORK
    WORK = os.path.abspath(work)
    os.environ["MPLCONFIGDIR"] = os.path.join(WORK, "tmpl", ".mpl")
    os.environ["TMPDIR"] = os.path.join(WORK, "tmpl", ".tmp"); os.makedirs(os.environ["TMPDIR"], exist_ok=True)
    import tempfile; tempfile.tempdir = None
    import atexit

    def _dump():                                   # evidence: every refused access of this process -> tmpl/_audit/<pid>.json
        if _AUDIT["refused"]:
            d = os.path.join(WORK, "tmpl", "_audit"); os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"{os.getpid()}.json"), "w") as f:
                json.dump(dict(argv=sys.argv, refused=_AUDIT["refused"][:200], n=len(_AUDIT["refused"])), f, indent=1)
    atexit.register(_dump)
    sys.addaudithook(_hook)


# ------------------------------------------------------------------ helpers
def canon(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def md5f(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d


def jd(o, p):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True); t = p + ".tmp"
    json.dump(o, open(t, "w"), default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)); os.replace(t, p)


def inside(rel):
    q = os.path.abspath(os.path.join(WORK, rel))
    if not (q == WORK or q.startswith(WORK + "/")):
        raise SystemExit(f"path must stay inside the work dir: {rel}")
    return q


def key_of(a):
    if a.key:
        return a.key
    k = (jl(os.path.join(WORK, "newlabels", "SCENE_INFO.json"), {}) or {}).get("key")
    if not k:
        raise SystemExit("no key: pass --key or keep newlabels/SCENE_INFO.json")
    return k


def T(*a):
    return os.path.join(WORK, "tmpl", *a)


def base_path(auto_begin=True):
    b = T("base.json")
    if not os.path.exists(b):
        if not auto_begin:
            raise SystemExit("no tmpl/base.json: run `begin` first")
        do_begin(None, quiet=True)
    return b


def layer_meta(name, extra=None):
    m = dict(layer=name, base_md5=md5f(T("base.json")), t=(time.strftime("%m-%d %H:%M:%S") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), **(extra or {}))
    jd(m, T(name, "meta.json")); return m


def parse_kv(s):
    out = collections.OrderedDict()
    for x in [y.strip() for y in (s or "").split(",") if y.strip()]:
        if "=" not in x:
            raise SystemExit(f"bad --set item {x!r} (want ID=VALUE)")
        k, v = x.split("=", 1); out[k.strip()] = v.strip()
    return out


def parse_ids(s):
    return [y.strip() for y in (s or "").split(",") if y.strip()]


def is_bld(o):
    return str(o.get("category", "")) == "building"


def run_argv(mod_main, argv):
    old = sys.argv; sys.argv = argv
    try:
        mod_main()
    finally:
        sys.argv = old


def sub_guarded(script, args, log, env=None, timeout=1500):
    """run a python script in a child process under the same guard (r8b_tools.py _run SCRIPT ...)"""
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **(env or {}))
    with open(log, "w") as f:
        p = subprocess.run([PY, os.path.abspath(__file__), "_run", "--work", WORK, script] + list(args), stdout=f, stderr=subprocess.STDOUT,
                           env=e, cwd=os.path.dirname(log), timeout=timeout, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        raise SystemExit(f"step failed ({os.path.basename(script)}), log {os.path.relpath(log, WORK)}:\n" + open(log).read()[-1500:])


# ------------------------------------------------------------------ begin
def do_begin(a, quiet=False):
    src = os.path.join(WORK, "scene.json"); os.makedirs(T(), exist_ok=True)
    if os.path.exists(T("base.json")):
        os.makedirs(T("_old"), exist_ok=True); shutil.copyfile(T("base.json"), T("_old", f"base_{time.strftime('%H%M%S')}.json"))
    shutil.copyfile(src, T("base.json"))
    S = jl(T("base.json")); c = collections.Counter(str(o.get("category")) for o in S["objects"])
    if not quiet:
        print(f"base = scene.json ({len(S['objects'])} objects; buildings {c.get('building', 0)}, md5 {md5f(T('base.json'))[:10]})")
        print("TMPL_BEGIN OK")


# ------------------------------------------------------------------ vehicles
VT_ALLOWED = ("sedan", "convertible", "hatchback", "suv", "mpv", "van", "pickup", "box_truck", "straight_truck", "semi_tractor", "bus", "trailer",
              "motorcycle", "bicycle", "vehicle", "excavator", "loader")   # v4 withdrew crane + crew-cab (VT4_OFF default), 'box' is the v2 fallback


def do_veh(a):
    sys.path.insert(0, CVT)
    os.environ.setdefault("VT4_OFF", "crane,doors")
    import numpy as np
    import replace_vehicles_v4 as RV
    VT = RV.VT; key = key_of(a); ds = key.split("_")[0]
    if a.list:
        print("template  size window L / W / H (m)  [Waymo +15 %]")
        for t in VT_ALLOWED:
            w = RV.SIZE_WIN.get(t)
            print(f"  {t:15s} {w if w else '(any size: generic / class template)'}")
        print("heads (box_truck / semi_tractor): cabover | longnose"); print("TMPL_VEH LIST"); return
    B = base_path(); out = T("veh"); auto = T("veh", "auto"); os.makedirs(auto, exist_ok=True)
    run_argv(RV.main, ["rv", "--key", key, "--scene", B, "--out", auto])
    sc = jl(f"{auto}/scene.json"); rep = jl(f"{auto}/vehicle_report.json"); base = jl(B)
    bi = {str(o["id"]): o for o in base["objects"]}; si = {str(o["id"]): k for k, o in enumerate(sc["objects"])}
    rows = {r["id"]: dict(r) for r in rep["objects"]}
    sets = parse_kv(a.set); keeps = parse_ids(a.keep); labels = RV.load_labels(key); errs = []; n_ok = 0
    for vid, val in sets.items():
        t, _, head = val.partition(":")
        if vid not in bi:
            errs.append(f"{vid}: no such object"); continue
        o0 = bi[vid]; r = rows.get(vid)
        if r is None:
            errs.append(f"{vid}: not a vehicle the template tool handles (category {o0.get('category')})"); continue
        if r.get("how") == "hand_model_kept":
            errs.append(f"{vid}: hand-built multi-object model, kept (hard rule)"); continue
        if t not in VT_ALLOWED:
            errs.append(f"{vid}: template {t!r} not allowed ({', '.join(VT_ALLOWED)})"); continue
        if head and (t not in VT.HEADS or head not in ("cabover", "longnose")):
            errs.append(f"{vid}: head {head!r} only for box_truck / semi_tractor (cabover | longnose)"); continue
        o = copy.deepcopy(o0); nus_raw = ds == "nuscenes" and str(o.get("category", "")).startswith("vehicle.")
        lab = labels.get(vid) or (labels.get("nuscenes:" + vid) if nus_raw else None)
        dyn = not (len(o["boxes"]) == 1 and o["boxes"][0]["frame"] == -1)
        if dyn:
            size = np.median([b["size"] for b in o["boxes"]], 0)
        else:
            c, R, size, fsrc = RV.static_frame(o, lab)
        if t in RV.SIZE_WIN:
            ok = RV.size_ok_tol(t, size, RV.WAYMO_TOL)
            if not ok:
                errs.append(f"{vid}: box {np.round(size, 2).tolist()} outside the {t} size window {RV.SIZE_WIN[t]} (+15 %) (hard rule)"); continue
        src_cls = lab["src_cls"] if lab else None
        bendy = (src_cls == "vehicle.bus.bendy"); hd = None
        if t in VT.HEADS:
            hd = head or VT.HEADS[t]
        parts = VT.vehicle_parts(t, float(size[0]), float(size[1]), float(size[2]), o["id"], bendy=bendy, head=hd)
        ins, th, vol, nroles = VT.check_parts(parts, *[float(x) for x in size])
        if not ins or th < VT.MIN_T - 1e-6:
            errs.append(f"{vid}: template {t} would stick out of the box or be thinner than 5 cm (hard rule)"); continue
        info = dict(template=t, how="ds_override", src_cls=src_cls, size_ref=[float(x) for x in size], bendy=bendy, version="vehicle_tmpl_v4_v23c+r8b_ds")
        if hd:
            info.update(head=hd, head_src="ds" if head else "template_default")
        if dyn:
            o.pop("parts", None); o["lparts"] = parts; o["lparts_size"] = [float(x) for x in size]
        else:
            wp = RV.to_world(parts, c, R); o["parts"] = wp; o.pop("lparts", None); o.pop("lparts_size", None)
            b = o["boxes"][0]; Cc = np.vstack([VT.part_corners(p) for p in wp]); bR = np.array(b["R"], float); bc = np.array(b["center"], float)
            if np.any(np.abs((Cc - bc) @ bR) > np.array(b["size"], float) / 2 + 0.03):
                o["boxes"][0] = dict(b, center=c.tolist(), size=[float(x) for x in size], R=R.tolist())
        if ds == "waymo" and o["category"] in ("vehicle", "car", "truck", "bus") and RV.CAT_OF[t] != o["category"]:
            info["category_before"] = o["category"]; o["category"] = RV.CAT_OF[t]
        o["vehicle_tmpl"] = info
        if vid in si:
            sc["objects"][si[vid]] = o
        rows[vid].update(auto_template=r.get("template"), template=t, how="ds_override", action="replaced", head=hd)
        n_ok += 1
    for vid in keeps:
        if vid not in bi or vid not in rows:
            errs.append(f"{vid}: --keep: not a vehicle of the base"); continue
        if vid in si:
            sc["objects"][si[vid]] = copy.deepcopy(bi[vid])
        rows[vid].update(auto_template=rows[vid].get("template"), action="kept_by_ds")
    # dropped ':cabin' siblings come back when their body is kept
    have = {str(o["id"]) for o in sc["objects"]}
    for vid in keeps:
        for r in [rows.get(vid, {})]:
            for s in r.get("dropped_siblings", []) or []:
                if s not in have and s in bi:
                    sc["objects"].append(copy.deepcopy(bi[s]))
    # guard: nothing but vehicles changed (hard)
    vids = set(rows)
    for o in sc["objects"]:
        i = str(o["id"])
        if i not in vids and i in bi:
            assert canon(o) == canon(bi[i]), f"non-vehicle object changed: {i}"
    jd(sc, f"{out}/scene.json")
    rr = list(rows.values()); jd(dict(key=key, rows=rr, errors=errs), f"{out}/report.json"); layer_meta("veh", dict(sets=sets, keeps=keeps))
    print("id\tcategory\tsize LxWxH\ttemplate\thow\taction")
    for r in rr[: a.n]:
        print(f"{r['id']}\t{r.get('category')}\t{'x'.join(str(round(x, 1)) for x in r.get('size') or [])}\t{r.get('template')}\t{r.get('how')}\t{r.get('action')}")
    if len(rr) > a.n:
        print(f"... {len(rr) - a.n} more rows in tmpl/veh/report.json")
    for e in errs:
        print("REFUSED", e)
    nrep = sum(1 for r in rr if r.get("action") == "replaced")
    print(f"TMPL_VEH {'OK' if not errs else 'PARTIAL'} vehicles {len(rr)} replaced {nrep} ds_set {n_ok} kept {len(keeps)} refused {len(errs)} -> tmpl/veh/scene.json")


# ------------------------------------------------------------------ objects
OT_LABELS = {"tree": ("broadleaf", "conifer", "palm", "bare", "shrub", "hedge"),
             "sign": ("circle", "triangle", "triangle_down", "octagon", "diamond", "rectangle", "pentagon", "crossbuck"),
             "light": ("vertical3", "vertical4", "vertical5", "horizontal3", "horizontal4", "horizontal5", "rail2", "single"),
             "barrier": ("jersey", "water", "fence", "sawhorse"), "pole": ("utility",)}
OT_COLOURS = ("white", "red", "blue", "yellow", "green", "orange", "brown", "black")
# gold G2 object layer v_v23f/g: subtypes kept as they were (template measured worse than the original on 121 scenes) -- hard, same as the gold
OT_KEEP_SUBS_GOLD = ("light.v3,furniture.barrier_water,furniture.cone,furniture.utility_pole,furniture.barrier_fence,furniture.bin,"
                     "sign.circle,sign.crossbuck,sign.triangle,sign.triangle_down,sign.pentagon,tree.palm")


def do_obj(a):
    sys.path.insert(0, COT); sys.path.insert(0, f"{CG}/gold_seqrun_v20/v2far/hd")
    os.environ["OT_KEEP_SUBS"] = OT_KEEP_SUBS_GOLD; os.environ.setdefault("OT_BARE", "envelope")
    if a.list:
        for f, l in OT_LABELS.items():
            print(f"  {f:9s} {' | '.join(l)}")
        print(f"  sign colour (optional ':COLOUR'): {' | '.join(OT_COLOURS)}")
        print(f"  kept as the original whatever you choose (gold rule): {OT_KEEP_SUBS_GOLD}")
        print("TMPL_OBJ LIST"); return
    import collect_ot as CO, replace_objects as RO
    key = key_of(a); B = base_path(); OW = T("obj"); os.makedirs(OW, exist_ok=True)
    CO.W = OW; RO.W = OW; RO.KEEP_SUBS = set(OT_KEEP_SUBS_GOLD.split(","))
    tag = "ds" + md5f(B)[:10]; ix_p = f"{OW}/crops/{key}/{tag}/index.json"
    if not (os.path.exists(ix_p) and (jl(ix_p, {}) or {}).get("scene") == B):
        run_argv(CO.main, ["co", "--key", key, "--scene", B, "--tag", tag])
    ix = jl(ix_p)["items"]
    sets = parse_kv(a.set); keeps = set(parse_ids(a.keep)); errs = []
    base = jl(B); objs = base["objects"]
    by_obj = collections.defaultdict(list)
    for it_id, it in ix.items():
        by_obj[str(objs[it["idx"]]["id"])].append(it_id)
    votes = {}
    cache = jl(os.path.join(WORK, "tmpl_cache", "ot_votes.json"), {}) or {}          # optional photo votes of the start scene (precomputed)
    for it_id, it in ix.items():
        if it_id in cache:
            votes[it_id] = cache[it_id]
    used = set()
    for sid, val in sets.items():
        lab, _, col = val.partition(":")
        items = [sid] if sid in ix else by_obj.get(sid, [])
        if not items:
            errs.append(f"{sid}: no template item (not a tree / sign / light-head / furniture item of the base)"); continue
        for it_id in items:
            it = ix[it_id]; fam = it["fam"]; famk = it.get("kindf") if fam == "furniture" else fam
            allowed = OT_LABELS.get(famk)
            if not allowed:
                errs.append(f"{it_id}: {fam}/{famk} subtype comes from its class, nothing to choose"); continue
            if lab not in allowed:
                errs.append(f"{it_id}: {lab!r} not a {famk} subtype ({' | '.join(allowed)})"); continue
            if col and (fam != "sign" or col not in OT_COLOURS):
                errs.append(f"{it_id}: colour only for signs ({' | '.join(OT_COLOURS)})"); continue
            vs = it.get("views") or []
            votes[it_id] = [dict(frame=v["frame"], label=lab, color=(col or None), bbox=v.get("bbox"), src="ds") for v in vs] or \
                           [dict(frame=-1, label=lab, color=(col or None), src="ds")]
            used.add(it_id)
    vd = f"{OW}/votes_ds/{key}"; os.makedirs(vd, exist_ok=True); jd(votes, f"{vd}/{tag}.json")
    outd = f"{OW}/out"
    run_argv(RO.main, ["ro", "--key", key, "--scene", B, "--tag", tag, "--out", outd, "--vlm", "votes_ds"])
    sc = jl(f"{outd}/scene.json"); bi = {str(o["id"]): o for o in objs}
    for k, o in enumerate(sc["objects"]):
        if str(o["id"]) in keeps:
            sc["objects"][k] = copy.deepcopy(bi[str(o["id"])])
    jd(sc, f"{outd}/scene.json")
    rep = jl(f"{outd}/object_report.json"); rows = rep["items"]
    for r in rows:
        if r["id"] in keeps:
            r["action"] = "kept_by_ds"
        r["ds_set"] = r["item"] in used
    jd(rep, f"{outd}/object_report.json"); layer_meta("obj", dict(sets=sets, keeps=sorted(keeps), tag=tag))
    print("item\tfamily\tsubtype\thow\taction\tviews\tds")
    show = [r for r in rows if r["action"] != "kept" or r["ds_set"]] + [r for r in rows if r["action"] == "kept" and not r["ds_set"]]
    for r in show[: a.n]:
        print(f"{r['item']}\t{r['family']}\t{r['subtype']}\t{r['how']}\t{r['action']}\t{r['n_views']}\t{'ds' if r['ds_set'] else ''}")
    if len(rows) > a.n:
        print(f"... {len(rows) - a.n} more rows in tmpl/obj/out/object_report.json; photo crops of each item: tmpl/obj/crops/{key}/{tag}/")
    for e in errs:
        print("REFUSED", e)
    nrep = sum(1 for r in rows if r["action"] == "replaced")
    print(f"TMPL_OBJ {'OK' if not errs else 'PARTIAL'} items {len(rows)} replaced {nrep} ds_set {len(used)} kept {len(keeps)} refused {len(errs)} -> tmpl/obj/out/scene.json")


# ------------------------------------------------------------------ buildings (gold_v2_bld v3 variant E street rules)
BLD_KNOBS = dict(fb_min=("V3_FB_MIN", 4.0, 10.0), fb_k=("V3_FB_K", 0.3, 0.8), dh_min=("V3_DH_MIN", 1.0, 3.0), dh_k=("V3_DH_K", 0.05, 0.2),
                 e_align=("E_ALIGN", 0.0, 20.0), e_near=("E_NEAR", 5.0, 15.0))


def _bld_auto_mod():
    import importlib.util
    sp = importlib.util.spec_from_file_location("bld_auto_v8t", BLD_AUTO); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def find_sam(key):
    for p in (f"{G}/gold_v2_bld/v3_all121/{key}/detail/sam", f"{G}/gold_v2_bld/{key}/sam"):
        if os.path.exists(f"{p}/meta.json"):
            return p
    return None


def do_bld(a):
    BA = _bld_auto_mod(); key = key_of(a); B = base_path(); O = T("bld")
    if a.apply:
        return bld_apply(a, BA)
    env = {"V3_FREE_N": "8"}                       # LiDAR see-through needs dense rays (gold R3h): hard
    for k, (ev, lo, hi) in BLD_KNOBS.items():
        v = getattr(a, k)
        if v is not None:
            if not (lo <= v <= hi):
                raise SystemExit(f"--{k} {v} outside the allowed range [{lo}, {hi}]")
            env[ev] = str(v)
    st = f"{O}/steps"
    if os.path.exists(st):
        os.makedirs(T("_old"), exist_ok=True); shutil.move(st, T("_old", f"bld_steps_{time.strftime('%H%M%S')}"))
    os.makedirs(st, exist_ok=True)
    S = jl(B); conv = {}; objs_in = []
    for o in S["objects"]:
        if is_bld(o) and "poly" not in o and not o.get("parts"):
            n = BA.box_to_prism(o)
            if n is not None:
                conv[str(o["id"])] = True; objs_in.append(n); continue
        objs_in.append(o)
    Sin = dict(S); Sin["objects"] = objs_in; scin = f"{st}/in_scene.json"; jd(Sin, scin)
    elig = [o for o in objs_in if is_bld(o) and "poly" in o and float(o.get("height") or 0) > 0.5]
    t0 = time.time(); Tm = {}
    if not elig:
        jd(dict(replace={}, objects=[], old_sig={}), f"{O}/proposal.json"); jd(S, f"{O}/scene.json"); layer_meta("bld", dict(env=env, n=0))
        print("no poly / upright-box building entity in the base (parts buildings are left alone by the chain)"); print("TMPL_BLD OK buildings 0 merged 0 windows 0"); return
    sam = find_sam(key); det = f"{st}/detail"; os.makedirs(det, exist_ok=True)
    benv = dict(BA_POINTS=f"{STG}/{key}/materials/points.npz", BA_SEM=f"{STG}/{key}/materials/points_static_sem.npz", BA_ADREF=f"{ADR}/{key}")
    if sam:
        os.symlink(sam, f"{det}/sam")
        t1 = time.time(); sub_guarded(f"{BAT}/render_ids_np.py", ["--scene", scin, "--rows-from", f"{sam}/meta.json", "--out", f"{det}/rend_dlv", "--key", key], f"{st}/render.log", benv); Tm["render"] = round(time.time() - t1, 1)
        t1 = time.time(); sub_guarded(f"{BAT}/ba_extract.py", ["--key", key, "--scene", scin, "--out", det], f"{st}/extract.log", benv); Tm["extract"] = round(time.time() - t1, 1)
    t1 = time.time()
    sub_guarded(os.path.abspath(__file__), ["_bld_e", "--key", key, "--src", scin, "--out", f"{st}/build", "--detail", (det if sam else "")], f"{st}/build.log", dict(benv, **env))
    Tm["build"] = round(time.time() - t1, 1); fin = f"{st}/build/scene.json"
    if sam and not a.no_win and os.path.exists(f"{det}/candidates.json"):
        t1 = time.time(); sub_guarded(f"{SNAP}/v3_wingrid.py", ["--key", key, "--src", fin, "--cand", f"{det}/candidates.json", "--detail", det, "--out", f"{st}/win"], f"{st}/win.log", benv)
        Tm["win"] = round(time.time() - t1, 1); fin = f"{st}/win/scene.json"
    R = jl(fin); brep = jl(f"{st}/build/build_report.json", {})
    inb = {str(o["id"]): o for o in Sin["objects"]}; orig = {str(o["id"]): o for o in S["objects"]}; order = [str(o["id"]) for o in S["objects"]]
    newb = {}; recat = {}
    outids = {str(o["id"]) for o in R["objects"]}
    for o in R["objects"]:
        i = str(o["id"])
        if i in inb and canon(o) == canon(inb[i]):
            continue
        if i in inb and is_bld(inb[i]) and str(o.get("category")) == "wall":      # gold rule: thin <= 3 m 'building' slab -> wall (geometry unchanged)
            recat[i] = o; continue
        assert is_bld(o), f"tool changed a non-building object {i}"
        pv = o.get("provenance") if isinstance(o.get("provenance"), dict) else {}
        mem = (pv.get("merge_v3") or {}).get("members") or [i]
        mem = [str(x) for x in mem]
        mem = [x for x in mem if x not in newb or x == i]
        newb[i] = mem
        for ab in pv.get("absorbed_v3", []) or []:                               # slabs absorbed into this building
            if str(ab.get("slab")) in inb and str(ab.get("slab")) not in outids:
                newb[i] = newb[i] + [str(ab["slab"])]
    gone = {i for i in inb if i not in outids}
    claimed = {x for v in newb.values() for x in v}
    split_parent = {}
    for k in list(newb):                       # envelope splits gid_b1.. go with gid: their claims (members + absorbed slabs) move to gid
        m_ = re.match(r"^(.*)_b\d+$", k)
        if m_ and m_.group(1) in newb:
            split_parent[k] = m_.group(1)
    for k, par in split_parent.items():
        newb[par] = list(dict.fromkeys(newb[par] + newb[k])); newb[k] = []
    for k in list(newb):
        newb[k] = list(dict.fromkeys(newb[k]))
    claimed = {x for v in newb.values() for x in v}
    assert gone <= claimed, f"objects removed without a replacing building: {sorted(gone - claimed)[:5]}"
    assert all(is_bld(orig[x]) for x in claimed if x in orig), "a suggestion claims a non-building"
    newobj = {str(o["id"]): o for o in R["objects"] if str(o["id"]) in newb}
    bad_closed = [k for k, o in newobj.items() if not BA.closed_ok(o)]; bad_frag = [k for k, o in newobj.items() if BA.frag(o)]
    if bad_closed or bad_frag:
        raise SystemExit(f"hard gate: not closed {bad_closed[:5]} fragments {bad_frag[:5]} -> no suggestion written")
    sig = {x: hashlib.md5(canon(orig[x]).encode()).hexdigest() for x in claimed if x in orig}
    groups = {g["id"]: g for g in brep.get("groups", [])}
    rows = []
    for k, v in newb.items():
        o = newobj[k]; g = groups.get(split_parent.get(k, k), {}); pv = o.get("provenance") if isinstance(o.get("provenance"), dict) else {}
        sh = pv.get("shape_v3") or {}; nwin = sum(1 for p in o.get("parts", []) if p.get("sub") == "window_panel")
        rows.append(dict(new_id=k, old_ids=v, split_of=split_parent.get(k), kind=g.get("kind"), basis=g.get("basis") or sh.get("basis"),
                         depth_target=sh.get("depth_target_m"), depth_max=sh.get("depth_max_m"), capped_by=sh.get("capped_by"),
                         street_e=bool(pv.get("street_e")), windows=nwin,
                         parts_obs=sum(1 for p in o.get("parts", []) if p.get("provenance") == "observed" and p.get("sub") != "window_panel"),
                         parts_inf=sum(1 for p in o.get("parts", []) if p.get("provenance") == "inferred" and p.get("sub") != "window_panel"),
                         **(BA.summary(o) if (o.get("parts") or "poly" in o) else {})))
    jd(dict(replace=newb, split_of=split_parent, objects=[newobj[k] for k in newb], recat={k: v for k, v in recat.items()}, old_sig=sig,
            variant_e=brep.get("variant_e"), env=env, sam=bool(sam), secs=Tm), f"{O}/proposal.json")
    jd(dict(meta=dict(key=key, n_in=sum(1 for o in S["objects"] if is_bld(o)), box_converted=len(conv), env=env, sam=bool(sam), secs=Tm,
                      n_groups=brep.get("n_groups"), merged_groups=brep.get("n_merged_groups"), variant_e=brep.get("variant_e")), buildings=rows), f"{O}/buildings.json")
    with open(f"{O}/buildings.tsv", "w") as f:
        f.write("new_id\told_ids\tkind\tdepth_target\tcapped_by\theight\twindows\tparts_obs/inf\n")
        for r in rows:
            f.write(f"{r['new_id']}\t{','.join(r['old_ids'])}\t{r['kind']}\t{r['depth_target']}\t{r['capped_by']}\t{r.get('height')}\t{r['windows']}\t{r['parts_obs']}/{r['parts_inf']}\n")
    # default layer = every suggestion + the wall recats; choose with `bld --apply --only/--skip`
    a2 = argparse.Namespace(only="", skip="", apply=True, n=a.n); bld_apply(a2, BA, quiet=True)
    ve = brep.get("variant_e") or {}
    print(f"key {key} buildings in {sum(1 for o in S['objects'] if is_bld(o))} (box->prism {len(conv)}), SAM {'yes' if sam else 'NO (no merge votes, no windows)'}, steps {Tm}")
    print(f"street rules: aligned {len(ve.get('aligned', []))} clipped {len(ve.get('clipped', []))} moved {len(ve.get('moved', []))} (zone = road + crosswalk + sidewalk + camera corridor, road_w {ve.get('road_w')})")
    for r in rows[: a.n]:
        print(f"  {r['new_id']} <- {','.join(r['old_ids'][:6])}{'...' if len(r['old_ids']) > 6 else ''}  {r['kind']}  depth {r['depth_target']} cap {r['capped_by']}  "
              f"h {r.get('height')}  win {r['windows']}  obs/inf {r['parts_obs']}/{r['parts_inf']}")
    nm = sum(1 for r in rows if len(r["old_ids"]) > 1); nw = sum(r["windows"] for r in rows)
    print(f"TMPL_BLD OK buildings {len(rows)} merged {nm} windows {nw} recat_wall {len(recat)} -> tmpl/bld/scene.json (all suggestions; pick with `bld --apply --only/--skip`)")


def bld_apply(a, BA, quiet=False):
    B = base_path(False); S = jl(B); A = jl(T("bld", "proposal.json"))
    if not A:
        raise SystemExit("no tmpl/bld/proposal.json: run `bld` first")
    only = set(parse_ids(a.only)); skip = set(parse_ids(a.skip)); sp = A.get("split_of", {})
    unk = (only | skip) - set(A["replace"])
    if unk:
        raise SystemExit(f"unknown suggestion ids {sorted(unk)}")
    take = {k for k in A["replace"] if (not only or k in only or sp.get(k) in only) and k not in skip and sp.get(k) not in skip}
    for k in list(take):                         # a split chunk goes with its parent
        if sp.get(k) and sp[k] not in take:
            take.discard(k)
    objs = {str(o["id"]): o for o in A["objects"]}; old = {}
    for k in take:
        for x in A["replace"][k]:
            if x in old:
                raise SystemExit(f"{x} claimed by two suggestions")
            old[x] = k
    have = {str(o["id"]): o for o in S["objects"]}
    for x, k in old.items():
        if x not in have or A["old_sig"].get(x) not in (None, hashlib.md5(canon(have[x]).encode()).hexdigest()):
            raise SystemExit(f"{x} changed since `bld` ran: re-run `bld`")
    out, placed = [], set()
    kids = collections.defaultdict(list)
    for k, p in sp.items():
        kids[p].append(k)
    for o in S["objects"]:
        i = str(o["id"])
        if i in old:
            k = old[i]
            if k not in placed:
                out.append(objs[k]); placed.add(k)
                for kk in sorted(kids.get(k, [])):
                    if kk in take:
                        out.append(objs[kk]); placed.add(kk)
            continue
        if i in (A.get("recat") or {}):
            out.append(A["recat"][i]); continue
        out.append(o)
    for k in take - placed:                       # a suggestion without members (should not happen) -> appended
        out.append(objs[k]); placed.add(k)
    ids = [str(o["id"]) for o in out]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate ids after apply")
    S2 = dict(S); S2["objects"] = out; jd(S2, T("bld", "scene.json")); layer_meta("bld", dict(env=A.get("env"), applied=sorted(take)))
    if os.path.exists(T("bld", "scene_untyped.json")):      # a new building layer: an older bldtype result is void
        os.remove(T("bld", "scene_untyped.json"))
    if not quiet:
        print(f"TMPL_BLD OK applied {len(take)} of {len(A['replace'])} suggestions (replacing {len(old)} base objects) -> tmpl/bld/scene.json")


def do_bld_e_inner(argv):
    """child: gold v3 variant E build on THIS scene (snapshot code); gold layer reads are blocked by the guard and patched out."""
    sys.path.insert(0, SNAP)
    import gv2_shape as GS
    def _no_gold(key):
        raise SystemExit("r8b: --src is required (gold scene lookup disabled)")
    GS.gold_of = _no_gold
    import v3_build_e as VB
    _jl = VB.jl
    def jl2(p, d=None):
        if isinstance(p, str) and ("/vehicle_tmpl/rollout121" in p or "/object_tmpl/rollout121" in p):
            return d                               # gold vt / ot layers: not visible to DS (its own templated objects are in --src)
        return _jl(p, d)
    VB.jl = jl2
    if "--detail" in argv and argv[argv.index("--detail") + 1] == "":
        i = argv.index("--detail"); argv = argv[:i] + argv[i + 2:]
        VB.GB = os.path.join(WORK, "tmpl", "_nosam")        # sam_votes() default dir -> empty (no SAM votes) instead of the gold
    run_argv(VB.main, ["v3_build_e.py"] + argv)


# ------------------------------------------------------------------ building types (optional)
def do_bldtype(a):
    sys.path.insert(0, CBA); sys.path.insert(0, f"{CG}/gold_v2_bld")
    import ba_type as BT, ba_tmpl as BM
    key = key_of(a); B = base_path(False); src = T("bld", "scene.json")
    if not os.path.exists(src):
        raise SystemExit("run `bld` first (typing works on the merged / shaped buildings)")
    m = jl(T("bld", "meta.json"), {})
    if m.get("base_md5") != md5f(B):
        raise SystemExit("bld layer is stale (base changed): re-run `bld`")
    O = T("bldtype"); os.makedirs(O, exist_ok=True)
    un = T("bld", "scene_untyped.json")                    # typing always starts from the untyped building layer (no double typing)
    if not os.path.exists(un):
        shutil.copyfile(src, un)
    if not os.path.exists(f"{O}/scene_bld_in.json") or md5f(f"{O}/scene_bld_in.json") != md5f(un) or not os.path.exists(f"{O}/type_report.json"):
        shutil.copyfile(un, f"{O}/scene_bld_in.json")
        run_argv(BT.main, ["ba_type.py", "--key", key, "--scene", f"{O}/scene_bld_in.json", "--out", O])
    rep = jl(f"{O}/type_report.json"); sets = parse_kv(a.set); errs = []
    for bid, t in sets.items():
        b = rep["buildings"].get(bid)
        if b is None:
            errs.append(f"{bid}: not a typed building"); continue
        if t not in b.get("cands", []) and t != "T0":
            errs.append(f"{bid}: {t} is not among the geometric candidates {b.get('cands')} (hard rule)"); continue
        b.update(type=t, conf="high", by=["ds_override"] + list(b.get("by") or [])[:3])
    jd(rep, f"{O}/type_report_ds.json")
    run_argv(BM.main, ["ba_tmpl.py", "--key", key, "--scene", f"{O}/scene_bld_in.json", "--types", f"{O}/type_report_ds.json", "--out", f"{O}/out"])
    os.makedirs(T("_old"), exist_ok=True); shutil.copyfile(src, T("_old", f"bld_scene_pre_type_{time.strftime('%H%M%S')}.json"))
    shutil.copyfile(f"{O}/out/scene.json", src); layer_meta("bld", dict({k_: v_ for k_, v_ in m.items() if k_ not in ("layer", "base_md5", "t")}, bldtype=dict(sets=sets)))
    print("building\ttype\tconf\tcands")
    for k, b in list(rep["buildings"].items())[: a.n]:
        print(f"{k}\t{b['type']}\t{b['conf']}\t{','.join(b.get('cands') or [])}")
    for e in errs:
        print("REFUSED", e)
    dist = dict(collections.Counter(b["type"] for b in rep["buildings"].values()))
    print(f"TMPL_BLDTYPE {'OK' if not errs else 'PARTIAL'} typed {len(rep['buildings'])} ds_set {len(sets) - len(errs)} {json.dumps(dist)} -> tmpl/bld/scene.json")


# ------------------------------------------------------------------ ground hole fill
GND_KNOBS = dict(buf=(20.0, 100.0), adj=(1.0, 5.0), use_lidar=(0, 1), min_piece=(0.5, 5.0))


def do_gnd(a):
    sys.path.insert(0, CGF)
    import ground_fill as GF
    key = key_of(a); B = base_path(); O = T("gnd"); os.makedirs(O, exist_ok=True)
    args = ["ground_fill.py", "--key", key, "--out", O, "--scene", B]
    bl = T("bld", "scene.json")
    if os.path.exists(bl) and (jl(T("bld", "meta.json"), {}) or {}).get("base_md5") == md5f(B):
        args += ["--bld", bl]                     # footprints of YOUR building layer (pushed-back volumes), as the gold
    else:
        args += ["--bld", B]
    for k, (lo, hi) in GND_KNOBS.items():
        v = getattr(a, k)
        if v is not None:
            if not (lo <= v <= hi):
                raise SystemExit(f"--{k} {v} outside the allowed range [{lo}, {hi}]")
            args += [f"--{k}", str(int(v) if k == "use_lidar" else v)]
    run_argv(GF.main, args)
    rep = jl(f"{O}/report.json", {}) or {}
    if rep.get("pieces_lt_0p5m2", 0):
        raise SystemExit("hard gate: ground pieces < 0.5 m^2 emitted")
    # ground_fill numbers its pieces gfill_0000.. from scratch, so on a base that already holds gfill_
    # pieces (a second gnd pass) the new pieces carried the old ids and REPLACED the old pieces in `merge` (holes came back). The base piece
    # is kept and the new piece gets a new id gfill_p<N>_<nnnn> (N = first free pass number).
    nren = 0
    try:
        F_ = jl(f"{O}/scene_filled.json"); B_ = jl(B)
        bg = {str(o.get("id")): o for o in B_.get("objects", []) if str(o.get("id", "")).startswith("gfill")}
        if bg and F_:
            used = {str(o.get("id")) for o in F_["objects"]} | set(bg); k_ = 1
            while any(i.startswith(f"gfill_p{k_}_") for i in used):
                k_ += 1
            add = []
            for j, o in enumerate(F_["objects"]):
                i = str(o.get("id"))
                if i in bg and json.dumps(o.get("poly")) != json.dumps(bg[i].get("poly")):
                    n_ = f"gfill_p{k_}_{i[6:]}"
                    while n_ in used:
                        n_ += "b"
                    used.add(n_); add.append(dict(o, id=n_)); F_["objects"][j] = bg[i]; nren += 1
            if nren:
                F_["objects"] += add; jd(F_, f"{O}/scene_filled.json")
                print(f"{nren} new pieces had the ids of gfill_ pieces already in the base (second gnd pass): renamed gfill_p{k_}_*, the existing pieces stay")
    except Exception as e:
        raise SystemExit(f"gnd id de-collision failed: {e}")
    layer_meta("gnd", dict(args=args[5:], renamed=nren))
    keys = ("holes_m2", "filled_m2", "pieces", "pieces_lt_0p5m2", "cov_before", "cov_after")
    print({k: rep.get(k) for k in keys if k in rep} or {k: v for k, v in list(rep.items())[:12]})
    print(f"TMPL_GND OK pieces {rep.get('pieces', rep.get('n_pieces'))} -> tmpl/gnd/scene_filled.json")


# ------------------------------------------------------------------ merge + self checks
def do_merge(a):
    sys.path.insert(0, COT); sys.path.insert(0, SNAP)
    import numpy as np
    import merge_gold3 as MG
    key = key_of(a); B = base_path(False); bm = md5f(B); O = T("merge"); os.makedirs(O, exist_ok=True)
    lay = dict(bld=T("bld", "scene.json"), vt=T("veh", "scene.json"), ot=T("obj", "out", "scene.json"), gf=T("gnd", "scene_filled.json"))
    meta = dict(bld="bld", vt="veh", ot="obj", gf="gnd"); used = {}
    for n, p in list(lay.items()):
        if not os.path.exists(p):
            lay[n] = None; continue
        m = jl(T(meta[n], "meta.json"), {}) or {}
        if m.get("base_md5") != bm:
            raise SystemExit(f"layer {meta[n]} is stale (made from an older base): re-run `{meta[n]}` (or `begin` + all tools)")
        used[n] = p
    argv = ["merge_gold3.py", "--key", key, "--base", B, "--out", O, "--bld", lay["bld"] or B, "--vt", lay["vt"] or B, "--ot", lay["ot"] or B]
    if lay["gf"]:
        argv += ["--gf", lay["gf"]]
    if os.path.exists(f"{O}/scene.json"):
        os.replace(f"{O}/scene.json", f"{O}/scene_prev.json")
    rc = 0
    try:
        run_argv(MG.main, argv)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
    rep = jl(f"{O}/merge_report.json", {}) or {}
    fails = []
    for k in ("conflicts", "dup_ids", "duplicates", "interpenetration", "fails"):
        v = rep.get(k)
        if isinstance(v, list) and v:
            fails += [(k, x) for x in v]
    if rc != 0 or not os.path.exists(f"{O}/scene.json"):
        print(f"merge_gold3 refused (exit {rc}); {len(fails)} problems (first 12):")
        for k, x in fails[:12]:
            print(" ", k, json.dumps(x, default=str)[:300])
        print("Fix: drop the offending suggestion (`bld --apply --skip ID`, `veh/obj --keep ID`) or edit scene.json + `begin`, then merge again.")
        print(f"TMPL_MERGE FAIL problems {len(fails)} (nothing written)"); return 2
    M = jl(f"{O}/scene.json"); base = jl(B); bi = {str(o["id"]): canon(o) for o in base["objects"]}
    BA = _bld_auto_mod()
    chg = [o for o in M["objects"] if bi.get(str(o["id"])) != canon(o)]
    frag = [str(o["id"]) for o in chg if "poly" not in o and o.get("kind") not in ("dynamic", "human") and (o.get("parts") or o.get("boxes")) and
            len(o.get("boxes") or []) == 1 and (o["boxes"][0].get("frame", -1) == -1) and _frag_any(BA, o)]
    notclosed = [str(o["id"]) for o in chg if is_bld(o) and not BA.closed_ok(o)]
    import e_zone as EZ
    bp = []
    for o in M["objects"]:
        if is_bld(o):
            if "poly" in o:
                bp.append(np.asarray(o["poly"], float)[:, :2])
            for p_ in (o.get("parts") or []):
                bp.append(EZ.part_rect(p_)[0])
    zone_bad = []
    try:
        Z = EZ.Zone(key, bld_polys=bp); bobj = {str(o["id"]): o for o in base["objects"]}

        def solids_of(o):
            if o.get("parts"):
                return [p_ for p_ in o["parts"] if p_.get("sub") != "window_panel" and p_.get("role") not in ("window", "opening", "canopy", "awning")]
            return [dict(poly=o["poly"], z0=0.0, z1=1.0)] if "poly" in o else []

        def forb_m2(parts):
            f = 0.0
            for p_ in parts:
                q = np.asarray(EZ.part_rect(p_)[0], float)[:, :2]
                if len(q) < 3:
                    continue
                lo_, hi_ = q.min(0), q.max(0)
                g = np.stack(np.meshgrid(np.arange(lo_[0], hi_[0], 0.25) + 0.125, np.arange(lo_[1], hi_[1], 0.25) + 0.125), -1).reshape(-1, 2)
                g = g[EZ.pip(q, g)] if len(g) else g
                if len(g):
                    f += float(Z.sample(Z.forb, g).sum()) * 0.0625
            return f
        # hard rule = the tools never push a building INTO the road zone: forbidden footprint of a changed building may not exceed that of
        # the base objects it replaces by > 1 m^2 (your own slabs that already stood on the sidewalk are not counted against the tool)
        for o in chg:
            if not is_bld(o):
                continue
            pv = o.get("provenance") if isinstance(o.get("provenance"), dict) else {}
            mem = [str(x) for x in ((pv.get("merge_v3") or {}).get("members") or [o["id"]])] + [str(ab.get("slab")) for ab in (pv.get("absorbed_v3") or [])]
            fb = sum(forb_m2(solids_of(bobj[m])) for m in mem if m in bobj)
            fn_ = forb_m2(solids_of(o))
            if fn_ - fb > 1.0:
                zone_bad.append(f"{o['id']}(+{fn_ - fb:.1f}m2)")
    except Exception as e:
        print("zone check skipped:", str(e)[:200])
    probs = dict(fragments=frag, not_closed=notclosed, zone_intrusion=sorted(set(zone_bad)))
    jd(dict(probs, layers=list(used), merge_report="tmpl/merge/merge_report.json"), f"{O}/selfcheck.json")
    nprob = sum(len(v) for v in probs.values())
    print(f"layers used: {', '.join(f'{n}' for n in used) or 'none'}; changed objects {len(chg)}; warns {len(rep.get('warn', []))}")
    for k, v in probs.items():
        if v:
            print(f"  {k}: {len(v)} {v[:8]}")
    if nprob:
        print(f"TMPL_MERGE FAIL selfcheck {nprob} (nothing written; see tmpl/merge/selfcheck.json)"); return 2
    out = inside(a.out or "scene_tmpl.json")
    if os.path.exists(out) and os.path.basename(out) == "scene.json":
        os.makedirs(T("_old"), exist_ok=True); shutil.copyfile(out, T("_old", f"scene_before_merge_{time.strftime('%H%M%S')}.json"))
    shutil.copyfile(f"{O}/scene.json", out)
    print(f"TMPL_MERGE OK layers {','.join(used) or '-'} changed {len(chg)} -> {os.path.relpath(out, WORK)}")
    return 0


def _frag_any(BA, o):
    try:
        return BA.frag(o)
    except Exception:
        return False


# ------------------------------------------------------------------ main
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_run":          # guarded child: _run --work W SCRIPT args...
        w = sys.argv[3]; script = sys.argv[4]; install_guard(w)
        if script == os.path.abspath(__file__) and sys.argv[5] == "_bld_e":
            return do_bld_e_inner(sys.argv[6:])
        import runpy
        sys.argv = [script] + sys.argv[5:]; sys.path.insert(0, os.path.dirname(script))
        runpy.run_path(script, run_name="__main__"); return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["begin", "veh", "obj", "bld", "bldtype", "gnd", "merge"])
    ap.add_argument("--work", default="."); ap.add_argument("--key", default=""); ap.add_argument("--n", type=int, default=40, help="rows to print")
    ap.add_argument("--set", default=""); ap.add_argument("--keep", default=""); ap.add_argument("--list", action="store_true")
    ap.add_argument("--apply", action="store_true"); ap.add_argument("--only", default=""); ap.add_argument("--skip", default=""); ap.add_argument("--no_win", action="store_true")
    for k in BLD_KNOBS:
        ap.add_argument(f"--{k}", type=float, default=None)
    for k in GND_KNOBS:
        ap.add_argument(f"--{k}", type=float, default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    install_guard(a.work); os.makedirs(T(), exist_ok=True)
    os.chdir(WORK)
    fn = dict(begin=do_begin, veh=do_veh, obj=do_obj, bld=do_bld, bldtype=do_bldtype, gnd=do_gnd, merge=do_merge)[a.cmd]
    rc = fn(a)
    sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == "__main__":
    main()
