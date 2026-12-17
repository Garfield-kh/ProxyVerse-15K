"""v2b_caplog: make silent SAM3 object-cap truncation visible (release_outdoor_v43).

SAM3 keeps at most `max_num_objects` tracks per session and drops the rest; the only production signal was a
stdout WARNING "hitting max_num_objects". The release copies call hit(n, cap, where, label) once per output frame.
A frame with n >= cap counts as a cap hit. At process exit one summary line per (file, label, cap) with hits is
printed to stderr as "V2B_CAP_HIT {...}" and, if $V2B_CAP_LOG is set, appended to that file as JSON lines.
Set V2B_CAP_FAIL=1 to make the process exit non-zero when any cap was hit (default: log + flag only)."""
import os, sys, json, atexit
_H = {}

def hit(n, cap, where, label=''):
    try:
        n = int(n); cap = int(cap)
    except Exception:
        return
    k = (os.path.basename(where), str(label), cap)
    r = _H.setdefault(k, [0, 0, 0])
    r[0] += 1
    if n >= cap:
        r[1] += 1
    r[2] = max(r[2], n)

def summary():
    return [dict(file=f, label=l, cap=c, frames=r[0], frames_at_cap=r[1], max_n=r[2], seg=os.environ.get('V2B_SEG', ''))
            for (f, l, c), r in sorted(_H.items()) if r[1] > 0]

@atexit.register
def _flush():
    rows = summary()
    if not rows:
        return
    for x in rows:
        try:
            sys.stderr.write('V2B_CAP_HIT ' + json.dumps(x, ensure_ascii=False) + '\n')
        except Exception:
            pass
    lf = os.environ.get('V2B_CAP_LOG')
    if lf:
        try:
            with open(lf, 'a') as h:
                for x in rows:
                    h.write(json.dumps(x, ensure_ascii=False) + '\n')
        except Exception as e:
            try: sys.stderr.write('V2B_CAP_LOG write failed: %r\n' % (e,))
            except Exception: pass
    if os.environ.get('V2B_CAP_FAIL') == '1':
        os._exit(17)
