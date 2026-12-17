"""D77: ask concurrency limit + retry (only effective when D77_ASKPAR=1; otherwise identical to urllib.request.urlopen).
Limit: D77_ASK_SLOTS slot files under D77_ASK_LOCKDIR (flock, tested working on shared disk across nodes); all segments/all nodes combined simultaneous in-flight requests <= number of slots.
Retry: network errors/timeouts/5xx/429 backoff retry 2 times (5,15 s; teacher: don't wait too long); each retry writes retry.log and is listed individually at acceptance (original may get ERR at this point); 4xx is raised directly. Request body unchanged (temperature 0, same max_tokens); on success returns content identical to direct connection."""
import os, io, time, random, fcntl, urllib.request, urllib.error
def urlopen(req, timeout=None):
    if os.environ.get("D77_ASKPAR") != "1":
        return urllib.request.urlopen(req, timeout=timeout)
    N = int(os.environ.get("D77_ASK_SLOTS", "8")); D = os.environ["D77_ASK_LOCKDIR"]; os.makedirs(D, exist_ok=True)
    f = None
    while f is None:
        for i in random.sample(range(N), N):
            h = open(f"{D}/slot{i}", "w")
            try: fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB); f = h; break
            except BlockingIOError: h.close()
        if f is None: time.sleep(0.3 + random.random())
    try:
        last = None
        for t in range(3):
            try:
                r = urllib.request.urlopen(req, timeout=timeout); return io.BytesIO(r.read())
            except urllib.error.HTTPError as e:
                if e.code < 500 and e.code != 429: raise
                last = e
            except Exception as e:
                last = e
            if t < 2:
                with open(f"{D}/retry.log", "a") as g: g.write(f"{time.strftime('%m-%d %H:%M:%S')}\t{os.getpid()}\t{t}\t{last!r}"[:300] + "\n")
                time.sleep([5, 15][t])
        raise last
    finally:
        f.close()
