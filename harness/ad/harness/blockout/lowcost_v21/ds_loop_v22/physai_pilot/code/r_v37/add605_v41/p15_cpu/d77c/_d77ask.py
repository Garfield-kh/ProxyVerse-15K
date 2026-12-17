"""D77: ask concurrency rate limiting + retry (only effective when D77_ASKPAR=1; otherwise identical to urllib.request.urlopen).
Rate limiting: D77_ASK_SLOTS slot files under D77_ASK_LOCKDIR (flock; verified usable on a shared cross-node disk), total in-flight requests across all segments and nodes <= number of slots.
Retry: on network error/timeout/5xx/429 back off and retry 2 times (5,15 s; teacher: don't delay too long), write retry.log on each retry, list each one during validation (the original may return ERR at this point); 4xx raises directly. Request body unchanged (temperature 0, same max_tokens); on success returns the same content as a direct connection."""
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
