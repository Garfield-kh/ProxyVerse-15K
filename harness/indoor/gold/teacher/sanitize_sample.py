#!/usr/bin/env python3
"""Sanitize a sample folder in place before it is published.

  python sanitize_sample.py DIR ROOT[=VAR] [ROOT[=VAR] ...] [--map FILE] [--subre FILE] [--deny FILE] [--skip NAME ...] [--check]

- every ROOT prefix is replaced by its variable (default $V2B_PROJ); conda interpreter paths become "python";
- --subre FILE: tab-separated "regex<TAB>replacement" substitutions (host names and the like);
- --map FILE: tab-separated "old<TAB>new" literal renames applied to text and to file / directory names (longest first);
- calendar dates, clock times and short "MM-DD HH:MM" stamps are removed from text;
- JSON: agent session ids and token-usage blocks are dropped; numbers that look like Unix times (> 1e9) under a time-like key
  become null;
- directories named in --skip (default: input) are left untouched (third-party raw data);
- file and directory modification times are set to one fixed instant;
- afterwards every processed file is scanned for leftovers (absolute home / data paths, private IPs, e-mail addresses,
  time-ordered UUIDs, dates, clock times, the patterns of --deny FILE); hits are printed and the exit code is 1.
--check only scans."""
import json, os, re, sys

argv = sys.argv[1:]; CHECK = "--check" in argv
def opt(name, multi=False):
    out = []
    while name in argv:
        i = argv.index(name); out.append(argv[i + 1]); del argv[i:i + 2]
    return out if multi else (out[0] if out else None)
MAP = opt("--map"); DENY = opt("--deny"); SUBRE = opt("--subre"); SKIP = set(opt("--skip", True) or ["input"])
args = [a for a in argv if not a.startswith("--")]
D = args[0]
ROOTS = sorted(((r.split("=", 1) + ["$V2B_PROJ"])[:2] for r in args[1:]), key=lambda x: -len(x[0]))
REN = []
if MAP:
    for l in open(MAP, encoding="utf-8"):
        if l.strip() and not l.startswith("#") and "\t" in l:
            o, n = l.rstrip("\n").split("\t")[:2]
            if o != "old":
                REN.append((o, n))
    REN.sort(key=lambda x: -len(x[0]))
SUBS = []   # --subre FILE: "regex<TAB>replacement" lines (e.g. host names)
if SUBRE:
    for l in open(SUBRE, encoding="utf-8"):
        if l.strip() and not l.startswith("#") and "\t" in l:
            r_, n_ = l.rstrip("\n").split("\t")[:2]; SUBS.append((re.compile(r_), n_))
BIN = (".npz", ".npy", ".png", ".jpg", ".jpeg", ".mp4", ".pkl", ".pb", ".parquet", ".zip", ".pt", ".pth", ".bin", ".ply", ".gz", ".tar", ".vrs")
TEXT = (".json", ".jsonl", ".md", ".txt", ".tsv", ".csv", ".log", ".sh", ".py", ".yaml", ".yml", ".out")
DATE = re.compile(r"\b20\d\d-[01]\d-[0-3]\d(?:[ T_][0-2]\d:[0-5]\d(?::[0-5]\d(?:\.\d+)?)?)?(?:[+-]\d\d:?\d\d|Z)?")
SHORT = re.compile(r"(?<![\d-])[01]\d-[0-3]\d[ T_][0-2]\d:[0-5]\d(?::[0-5]\d)?(?![\d:])")
CLOCK = re.compile(r"(?<![\d.:])[0-2]\d:[0-5]\d:[0-5]\d(?![\d:])")
ENV = re.compile(r"(?:/[\w.-]+)*/envs/[\w.-]+/bin/python3?")
TKEY = re.compile(r"(?i)(time|created|when|date|mtime|start|end|stamp)")
DROP = {"thread", "thread_id", "session_id", "usage"}   # agent session ids (time-ordered UUIDs) and token-usage blocks
BAD = [re.compile(p) for p in (r"(?<![\w}])/home/\w", r"(?<![\w}])/root/\w", r"(?<![\w}\x22'])/data/\w",r"\b10\.\d+\.\d+\.\d+\b", r"\b192\.168\.\d+\.\d+\b",
                               r"[\w.+-]+@[A-Za-z][\w-]*\.(?:com|org|net|edu|gov|cn|io|ai|de|uk)\b",r"\b[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b")]
if DENY:
    BAD += [re.compile(l.strip()) for l in open(DENY, encoding="utf-8") if l.strip() and not l.startswith("#")]
FIXED = 1767225600  # one fixed instant for every file


HKEY = {"host", "hostname", "node"}


def fix_json(o):
    if isinstance(o, dict):
        return {k: ("host" if k in HKEY and isinstance(v, str) else
                    None if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 1e9 and TKEY.search(k) else fix_json(v))
                for k, v in o.items() if k not in DROP}
    if isinstance(o, list):
        return [fix_json(v) for v in o]
    return o


KEEP = re.compile(r"n0\d\d-20\d\d-[01]\d-[0-3]\d-[0-2]\d-[0-5]\d-[0-5]\d")   # nuScenes log names inside dataset file names (dataset-owned)


def masked(t, fn):
    keep = KEEP.findall(t)
    t = KEEP.sub("\x00", t); t = fn(t)
    for k in keep:
        t = t.replace("\x00", k, 1)
    return t


def fix_text(t):
    for r, v in ROOTS:
        t = t.replace(r, v)
    for o, n in REN:
        t = t.replace(o, n)
    t = ENV.sub("python", t)
    for r_, n_ in SUBS:
        t = r_.sub(n_, t)
    return masked(t, lambda s: CLOCK.sub("", SHORT.sub("", DATE.sub("", s))))


def new_name(n):
    for o, m in REN:
        n = n.replace(o, m)
    return n


hits = 0
for dp, dn, fn in os.walk(D, topdown=True):
    dn[:] = [d for d in dn if d not in SKIP]
    if not CHECK:   # rename children first so the walk continues into the renamed directories
        for i, d_ in enumerate(dn):
            nd = new_name(d_)
            if nd != d_:
                os.rename(os.path.join(dp, d_), os.path.join(dp, nd)); dn[i] = nd
    for f in fn:
        p = os.path.join(dp, f)
        if not CHECK and new_name(f) != f:
            q = os.path.join(dp, new_name(f)); os.rename(p, q); p, f = q, new_name(f)
        if os.path.islink(p):
            print("LINK", p); hits += 1; continue
        if new_name(f) != f:
            print("LEFT", p, ["file name"]); hits += 1
        is_text = f.endswith(TEXT)
        if not is_text and not f.lower().endswith(BIN):
            try:
                open(p, encoding="utf-8").read(); is_text = True
            except (UnicodeDecodeError, OSError):
                pass
        if is_text:
            t = open(p, encoding="utf-8", errors="surrogateescape").read()
            if not CHECK:
                n = fix_text(t)
                if f.endswith(".jsonl"):
                    out = []
                    for l in n.splitlines():
                        try:
                            out.append(json.dumps(fix_json(json.loads(l)), ensure_ascii=False))
                        except ValueError:
                            out.append(l)
                    n = "\n".join(out) + ("\n" if n.endswith("\n") else "")
                elif f.endswith(".json") or (not f.endswith(TEXT) and n.lstrip()[:1] in "{["):
                    try:
                        n = json.dumps(fix_json(json.loads(n)), ensure_ascii=False, indent=1)
                    except ValueError:
                        pass
                if n != t:
                    open(p, "w", encoding="utf-8", errors="surrogateescape").write(n); t = n
            t = KEEP.sub("", t)   # dataset-owned names are not leftovers
            left = [b.pattern for b in BAD if b.search(t)] + [o for o, _ in REN if o in t]
            left += (["date"] if DATE.search(t) else []) + (["short stamp"] if SHORT.search(t) else []) + (["clock"] if CLOCK.search(t) else [])
            if f.endswith((".json", ".jsonl")) and re.search(r'"(thread|thread_id|session_id|usage)"\s*:', t):
                left.append("session/usage key")
            if left:
                hits += 1; print("LEFT", p, left)
        if not CHECK:
            os.utime(p, (FIXED, FIXED))
    if not CHECK:
        os.utime(dp, (FIXED, FIXED))
print("files with leftovers:", hits)
sys.exit(1 if hits else 0)
