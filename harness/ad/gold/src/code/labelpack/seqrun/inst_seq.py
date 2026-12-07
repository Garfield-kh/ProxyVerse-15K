

import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
import sys, json, time, argparse, traceback, resource
from pathlib import Path
import torch

P = (__import__("os").environ["V2B_PROJ"])
OUT = Path(os.environ.get('SEQRUN_OUT', f'{P}/labels/_seqrun_pilot_v19'))
sys.path.insert(0, f'{P}/code/labelpack'); sys.path.insert(0, f'{P}/code/labelpack/tc_v17')

def rss_gb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', required=True); ap.add_argument('--shard', default='0/1')
    ap.add_argument('--no_tc', action='store_true')
    a = ap.parse_args(); si, sn = map(int, a.shard.split('/'))
    jobs = [l.split() for l in Path(a.jobs).read_text().split('\n') if l.strip()][si::sn]
    print('jobs', len(jobs), flush=True)
    models = {}
    for ds, seq in jobs:
        d = OUT / ds / seq
        if (d / 'SEQRUN_DONE').exists(): print('skip', ds, seq, flush=True); continue
        if os.environ.get('SEQRUN_CLAIM') == '1':
            try: os.close(os.open(d / 'SEQRUN_CLAIM', os.O_CREAT | os.O_EXCL | os.O_WRONLY)); (d / 'SEQRUN_CLAIM').write_text(f'{os.uname().nodename} {os.getpid()} {time.time()}')
            except FileExistsError: print('claimed', ds, seq, flush=True); continue
        try:
            torch.cuda.reset_peak_memory_stats(); t0 = time.time(); st = dict(dataset=ds, sequence=seq, host=os.uname().nodename,
                                                                               gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
            if ds in ('waymo', 'nuscenes'):
                import inst_ad
                if 'ad' not in models:
                    t = time.time(); models['ad'] = inst_ad.load_sam(); st['load_s'] = round(time.time() - t, 1)
                inst_ad.do_clip(*models['ad'], str(d))
                st['inst_s'] = round(time.time() - t0, 1)
                st['gpu_peak_alloc_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                st['gpu_peak_reserved_gb'] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
                if not a.no_tc:
                    import tc_v17_cpu, shutil
                    if (d / 'cameras_postzfix.json').exists() and not (d / 'cameras_prezfix.json').exists():
                        shutil.copy(d / 'cameras.json', d / 'cameras_prezfix.json'); shutil.copy(d / 'cameras_postzfix.json', d / 'cameras.json')
                    t1 = time.time(); r = tc_v17_cpu.do_clip(str(d), ds, 'auto', write=True)
                    st['tc_s'] = round(time.time() - t1, 1); st['tc'] = r
            elif ds == 'ca1m':
                import inst_sam
                inst_sam.LB = str(OUT / 'ca1m')
                if 'ca' not in models:
                    t = time.time(); models['ca'] = inst_sam.load_sam(); st['load_s'] = round(time.time() - t, 1)
                inst_sam.do_clip(*models['ca'], seq)
                st['inst_s'] = round(time.time() - t0, 1)
                st['gpu_peak_alloc_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                st['gpu_peak_reserved_gb'] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            st['n_frames'] = len(json.load(open(d / 'cameras.json')))
            st['total_s'] = round(time.time() - t0, 1); st['cpu_peak_rss_gb'] = round(rss_gb(), 2)
            (d / 'seqrun_stats.json').write_text(json.dumps(st, indent=1)); (d / 'SEQRUN_DONE').write_text('1')
            print(time.strftime('%H:%M:%S'), ds, seq, 'ok', st['n_frames'], 'fr', st['total_s'], 's', 'gpu', st['gpu_peak_reserved_gb'], 'G', flush=True)
        except Exception:
            print(ds, seq, 'FAILED', traceback.format_exc()[-1500:], flush=True)
            (d / 'SEQRUN_FAILED').write_text(traceback.format_exc())
    print('done', flush=True)

if __name__ == '__main__':
    main()
