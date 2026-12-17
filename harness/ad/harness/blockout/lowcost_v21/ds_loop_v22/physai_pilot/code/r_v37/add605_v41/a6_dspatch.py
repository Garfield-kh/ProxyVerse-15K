"""a6_dspatch.py (add605): null-check patch on the DeepSeek client side. Does not modify the shared original ds_agent_r12c.py; copy dsf_a6.py calls install(DA) after import.
Original issue: _post() could return None / not a dict / without choices (forwarder returned an empty response), and the main loop crashed on d.get.
Now: empty response -> backoff retry at most 3 times (20s, 60s, 180s); still empty -> write marker file $A6_EMPTY_MARK and raise RuntimeError (main loop finishes as api_error); a6_sample.sh sees the marker and marks the segment failed."""
import os, time
def _ok(d):
    return isinstance(d, dict) and isinstance(d.get("choices"), list) and len(d["choices"]) > 0 and isinstance(d["choices"][0], dict) and d["choices"][0].get("message") is not None
class _SP:
    """The sandbox is started with env -i, so NUMPY_MADVISE_HUGEPAGE=0 cannot be passed in; on the host, the numpy process in the sandbox spends most of its time in kernel hugepage compaction. Only add this variable to the env -i command line, everything else unchanged."""
    def __init__(self, real): self._r = real
    def __getattr__(self, n): return getattr(self._r, n)
    def run(self, cmd, *a, **k):
        try:
            if isinstance(cmd, list) and cmd[:2] == ["env", "-i"] and "NUMPY_MADVISE_HUGEPAGE=0" not in cmd: cmd = cmd[:2] + ["NUMPY_MADVISE_HUGEPAGE=0"] + cmd[2:]
        except Exception: pass
        return self._r.run(cmd, *a, **k)
def install(DA):
    try:
        if os.environ.get("A6_NO_THP_PATCH") != "1" and not isinstance(DA.subprocess, _SP): DA.subprocess = _SP(DA.subprocess)
    except Exception: pass
    orig = DA._post
    def _post(body, log):
        for i, wait in enumerate((20, 60, 180, 0)):
            d = orig(body, log)
            if _ok(d): return d
            try: log(dict(type="empty_response", attempt=i + 1, got=str(d)[:200]))
            except Exception: pass
            if wait: time.sleep(wait)
        m = os.environ.get("A6_EMPTY_MARK")
        if m:
            with open(m, "a") as f: f.write("empty_response x4 %d\n" % time.time())
        raise RuntimeError("empty response after 3 retries")
    DA._post = _post
