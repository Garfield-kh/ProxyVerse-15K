"""srvconn_host: copy that kills an older server with the same --out before starting (ssh-drop duplicates).
gold_seqrun_v20 v2far copy of step2/srvconn.py: server code dir = code/blockout_gold/gold_seqrun_v20/v2far (only change), BLAS threads 1.
ORIGINAL: Local side of the host tool server: one ssh pipe per scene."""
import sys
import base64, json, os, subprocess

P = os.environ["V2B_PROJ"]
PY = os.environ.get("PV_PY_MAIN", sys.executable)


class Srv:
    def __init__(self, key, base, out, gpu=4, work=None, expert=None, log=None, script="blk_srv.py", host="selfloop", resume=None):
        env = f"CUDA_VISIBLE_DEVICES={gpu} HG_TORCH_GPUS={gpu} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
        if work:
            env += f" HG_WORK={work}"
        if os.environ.get("SRV_EXTRA_ENV"):      # batch40: optional extra env for the server (input audit hook); unset = unchanged
            env += " " + os.environ["SRV_EXTRA_ENV"]
        # b50: an earlier server with the SAME --out (ssh pipe dropped, SafeSrv restart) is killed by PID first, so a
        # restart never leaves two servers of one scene on the card (pattern cannot match this shell's own pgrep line; $$ = this shell)
        kill_old = (f"for p in $(pgrep -f 'python -u blk_srv[a-z_]*[.]py --key {key} .*--out {out}( |$)'); do [ $p != $$ ] && kill $p; done; sleep 1; ")
        cmd = (kill_old + f"cd {P}/code/blockout_gold/gold_seqrun_v20/v2far && {env} exec {PY} -u {script} --key {key} --base {base} --out {out}"
               + (f" --expert {expert}" if expert else "") + (f" --resume {resume}" if resume else "") + f" 2>>{log or out + '/server.log'}")
        self.p = subprocess.Popen(["ssh", "-o", "ServerAliveInterval=30", host, cmd], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        self.ready = self._read()

    def _read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("tool server closed the pipe (see server.log on the tool-server host)")
        return json.loads(line)

    def call(self, tool, args=None):
        self.p.stdin.write(json.dumps(dict(tool=tool, args=args or {})) + "\n"); self.p.stdin.flush()
        r = self._read()
        if r.get("fatal"):
            raise RuntimeError(r["text"])
        r["images"] = [base64.b64decode(x) for x in r.get("images", [])]
        return r

    def close(self):
        try:
            self.p.stdin.close(); self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


class SafeSrv:
    """Srv that restarts the remote server once per failed call (tool mode: from the last saved edit, scene_cur.json)."""
    def __init__(self, *a, stateful=True, **kw):
        self.a, self.kw, self.stateful = a, kw, stateful; self.restarts = 0
        self.s = Srv(*a, **kw); self.ready = self.s.ready

    def call(self, tool, args=None):
        try:
            return self.s.call(tool, args)
        except Exception as e:
            self.restarts += 1
            if self.restarts > 5:
                raise
            print(f"[srv] {tool} failed ({e}); restarting the tool server (#{self.restarts})", flush=True)
            try:
                self.s.close()
            except Exception:
                pass
            kw = dict(self.kw)
            if self.stateful:
                kw["resume"] = f"{self.a[2]}/scene_cur.json"
            self.s = Srv(*self.a, **kw)
            r = self.s.call(tool, args)
            r["text"] = f"(tool server restarted after a crash; state restored from the last edit) {r['text']}" if self.stateful else r["text"]
            return r

    def close(self):
        self.s.close()
