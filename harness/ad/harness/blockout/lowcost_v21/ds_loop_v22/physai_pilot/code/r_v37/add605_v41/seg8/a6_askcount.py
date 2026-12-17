#!/usr/bin/env python3
"""seg8/a6_askcount.py K ASKROOT ASKLOGDIR [W] (p18 seg8): execution counts of the 6 VLM questions in the chain; read-only, changes no outputs.
Per question: objects asked (entries in the answer file), answered (letter within the question's valid set), errors (invalid/empty answers + Traceback count of that script in the log), whether the answer file exists.
Data: ASKROOT/{bare,pole,sign,fence,treek,signv}/K.json (output directories of the r26m scripts); ASKLOGDIR/K.log (log of ask_hook77.sh); ASKLOGDIR/ask_times.tsv (which questions ran).
Output: one summary line on stdout; with W also writes W/ask6.json and W/ask6.txt; and appends one line to $A/state/ask6.tsv (A = segment directory, parent of A6_CONF; not written if unavailable).
Status line format: ask6 K BARE_A=asked/answered/errors POLE_A=... (- when the file is missing)"""
import json, os, re, sys, time
K, AR, LG = sys.argv[1:4]; W = sys.argv[4] if len(sys.argv) > 4 else ""
Q = [("BARE_A", "bare", "ABCD", "bare_ask_a.py|bare_vote.py"), ("POLE_A", "pole", "ABCDE", "pole_ask_a.py"), ("SIGN_A", "sign", "ABCD", "sign_ask_a.py"),
     ("FENCE_A", "fence", "ABCDEFG", "fence_ask_a.py"), ("TREE_A", "treek", "LNUP", "tree_ask_a.py"), ("SIGN_VER", "signv", "ABCD", "sign_ver_ask.py")]
log = ""
try: log = open(f"{LG}/{K}.log", encoding="utf8", errors="replace").read()
except Exception: pass
tb = {}   # first r26m script name appearing in each Traceback block
for blk in log.split("Traceback (most recent call last):")[1:]:
    m = re.search(r"r26m/(\w+\.py)", blk); s = m.group(1) if m else "?"; tb[s] = tb.get(s, 0) + 1
ran = set()
try:
    for l in open(f"{LG}/ask_times.tsv", encoding="utf8"):
        x = l.split("\t")
        if len(x) > 1 and x[0] == K: ran.add(x[1])
except Exception: pass
R = {}
for st, d, ok, scr in Q:
    f = f"{AR}/{d}/{K}.json"; n = a = e = nc = 0; have = os.path.exists(f)
    if have:
        try:
            v = json.load(open(f))
            vals = list(v.values()) if isinstance(v, dict) else list(v)
            for x in vals:
                n += 1; s = x if isinstance(x, str) else (x.get("v") or x.get("a") or "") if isinstance(x, dict) else ""   # fence answers are in v (multi-frame vote), sign answers in a
                s = s.strip() if isinstance(s, str) else ""
                if s == "NOCROP": n -= 1; nc += 1   # no crop available, not asked (counts neither as asked nor as error)
                elif len(s) == 1 and s.upper() in ok: a += 1   # lowercase letters after bare_vote voting also count as answered
                else: e += 1
        except Exception: e += 1
    e += sum(tb.get(s, 0) for s in scr.split("|"))
    R[st] = dict(file=have, asked=n, answered=a, err=e, nocrop=nc, ran=st in ran)
line = "ask6 " + K + " " + " ".join(f"{st}=" + (f"{r['asked']}/{r['answered']}/{r['err']}" if r["file"] else ("-/-/" + str(r["err"]) if r["ran"] else "not run")) for st, r in R.items())
print(line)
if W:
    try:
        json.dump(dict(k=K, t=(time.strftime("%m-%d %H:%M", time.localtime()) if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), q=R), open(f"{W}/ask6.json", "w"), ensure_ascii=False)
        open(f"{W}/ask6.txt", "w").write(line + "\n")
    except Exception as x: print("failed to write W", x, file=sys.stderr)
c = os.environ.get("A6_CONF", "")
if c:
    try:
        A = os.path.dirname(c.rstrip("/")); os.makedirs(f"{A}/state", exist_ok=True)
        open(f"{A}/state/ask6.tsv", "a").write(time.strftime("%m-%d_%H:%M", time.localtime()) + "\t" + line + "\n")
    except Exception: pass
