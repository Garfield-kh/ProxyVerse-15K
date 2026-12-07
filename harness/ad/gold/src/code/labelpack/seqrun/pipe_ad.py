

import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import sys, json, time, argparse, traceback, shutil, socket, resource
from pathlib import Path
import multiprocessing as mp

P = (__import__("os").environ["V2B_PROJ"])
OUT = Path(os.environ.get('SEQRUN_OUT', f'{P}/labels/_seqrun_v19'))
sys.path.insert(0, f'{P}/code/labelpack'); sys.path.insert(0, f'{P}/code/labelpack/tc_v17'); sys.path.insert(0, f'{P}/code/labelpack/seqrun')
CACHE = Path(os.environ.get("SEQRUN_CACHE", os.path.join(os.environ.get("TMPDIR", "/tmp"), "seqrun_cache"))); HOST = socket.gethostname()
SHM_MAX_GB = float(os.environ.get('SHM_MAX_GB', 120))

def jobs_of(p): return [tuple(l.split()) for l in Path(p).read_text().split('\n') if l.strip()]

def claim(f):
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f'{HOST} {os.getpid()} {time.time()}'.encode()); os.close(fd); return True
    except FileExistsError: return False

def shm_gb():
    tot = 0
    for r, _, fs in os.walk(CACHE):
        for f in fs:
            try: tot += os.path.getsize(os.path.join(r, f))
            except OSError: pass
    return tot / 2**30

def gpu_main(a):
    import torch, inst_ad_split as S
    model, proc = S.load_sam()
    last = [0.]
    def wait():
        if time.time() - last[0] < 20: return
        last[0] = time.time()
        while shm_gb() > SHM_MAX_GB: time.sleep(15)
    for ds, seq in jobs_of(a.jobs):
        d = OUT / ds / seq
        if ds not in ('waymo', 'nuscenes') or (d / 'SEQRUN_DONE').exists() or (d / 'GPU_DONE').exists(): continue
        if not claim(d / 'GPU_CLAIM'): continue
        try:
            torch.cuda.reset_peak_memory_stats(); t0 = time.time()
            cd = CACHE / ds / seq
            s = S.gpu_clip(model, proc, str(d), str(cd), wait)
            info = dict(host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu_s=round(time.time() - t0, 1), cache=str(cd),
                        gpu_peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), gpu_peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
            (d / 'GPU_DONE').write_text(json.dumps(info))
            print(time.strftime('%H:%M:%S'), ds, seq, 'gpu ok', info['gpu_s'], 's', flush=True)
        except Exception:
            print(ds, seq, 'GPU FAILED', traceback.format_exc()[-1500:], flush=True)
            (d / 'SEQRUN_FAILED').write_text('gpu stage\n' + traceback.format_exc())
    print('gpu done', flush=True)

def cpu_one(job):
    ds, seq = job; d = OUT / ds / seq
    import inst_ad_split as S, tc_v17_cpu
    try:
        g = json.loads((d / 'GPU_DONE').read_text()); t0 = time.time()
        S.cpu_clip(str(d), g['cache'])
        st = dict(dataset=ds, sequence=seq, host=HOST, gpu=g['gpu'], pipeline='split（inst_ad_split：GPU 段缓存 → CPU 段，算法同 do_clip）',
                  gpu_s=g['gpu_s'], cpu_inst_s=round(time.time() - t0, 1), gpu_peak_alloc_gb=g['gpu_peak_alloc_gb'], gpu_peak_reserved_gb=g['gpu_peak_reserved_gb'])
        st['inst_s'] = round(st['gpu_s'] + st['cpu_inst_s'], 1)
        t1 = time.time(); r = tc_v17_cpu.do_clip(str(d), ds, 'auto', write=True)
        st['tc_s'] = round(time.time() - t1, 1); st['tc'] = r
        st['n_frames'] = len(json.load(open(d / 'cameras.json')))
        st['total_s'] = round(st['inst_s'] + st['tc_s'], 1); st['cpu_peak_rss_gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
        (d / 'seqrun_stats.json').write_text(json.dumps(st, indent=1)); (d / 'SEQRUN_DONE').write_text('1')
        shutil.rmtree(g['cache'], ignore_errors=True)
        return ds, seq, 'ok', st['total_s']
    except Exception:
        (d / 'SEQRUN_FAILED').write_text('cpu stage\n' + traceback.format_exc())
        return ds, seq, 'FAILED', traceback.format_exc()[-800:]

def cpu_main(a):
    jobs = [j for j in jobs_of(a.jobs) if j[0] in ('waymo', 'nuscenes')]
    with mp.get_context('spawn').Pool(a.procs, maxtasksperchild=4) as pool:
        pend = set()
        while True:
            todo, left = [], 0
            for ds, seq in jobs:
                d = OUT / ds / seq
                if (d / 'SEQRUN_DONE').exists() or (d / 'SEQRUN_FAILED').exists(): continue
                left += 1
                if (ds, seq) in pend or not (d / 'GPU_DONE').exists(): continue
                try:
                    if json.loads((d / 'GPU_DONE').read_text())['host'] != HOST: continue
                except Exception: continue
                if claim(d / 'CPU_CLAIM'): todo.append((ds, seq))
            for j in todo:
                pend.add(j)
                pool.apply_async(cpu_one, (j,), callback=lambda r: (print(time.strftime('%H:%M:%S'), *r, flush=True), pend.discard((r[0], r[1]))))
            if left == 0: break
            time.sleep(20)
        pool.close(); pool.join()
    print('cpu done', flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('--jobs', required=True); ap.add_argument('--procs', type=int, default=24)
    a = ap.parse_args()
    gpu_main(a) if a.mode == 'gpu' else cpu_main(a)
