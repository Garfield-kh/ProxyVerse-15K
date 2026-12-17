#!/usr/bin/env python3
"""Stage one driving or indoor work tree in a new directory. No downloads or model calls."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def copy_missing(src, dst):
    for f in src.rglob('*'):
        if f.is_file():
            out = dst / f.relative_to(src)
            if not os.path.lexists(out):
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domain', choices=['ad', 'indoor'])
    parser.add_argument('dest', type=Path, help='New directory outside the source tree')
    parser.add_argument('--gold', action='store_true', help='Overlay the original Gold sources for driving')
    parser.add_argument('--sample', type=Path, help='Extracted driving sample folder containing steps/08_gold_start')
    args = parser.parse_args()
    src = ROOT / args.domain
    dst = args.dest.resolve()
    if dst.exists() or dst.is_relative_to(ROOT) or any(c.isspace() for c in str(dst)):
        parser.error('Choose a new directory outside harness with no whitespace in the path.')
    if args.domain == 'indoor' and (args.sample or args.gold):
        parser.error('For indoor Gold, use indoor/gold/start and the separate teacher instructions.')
    if args.sample:
        sample = args.sample.resolve()
        stage = sample / 'steps/08_gold_start'
        for f in ['package/materials', 'package/referee/frames.json', 'ad_ref/adref.json',
                  'ad_ref/ground.npz', 'init/init_scene.json']:
            if not (stage / f).exists():
                parser.error(f'Missing {stage / f}')
    dst.mkdir(parents=True, mode=0o700)
    proj = dst / 'proj'
    for d in ['work', 'proj', 'hv', 'local', 'ext']:
        (dst / d).mkdir()
    if args.domain == 'ad':
        for folder in ['harness', 'delta']:
            shutil.copytree(src / folder, proj, dirs_exist_ok=True)
        for folder in ['archive', 'blockout', 'code']:
            shutil.copytree(src / 'gold' / folder, proj / folder, dirs_exist_ok=True)
        if args.gold:
            shutil.copytree(src / 'gold/src', proj, dirs_exist_ok=True)
        # The raw-data launchers run these helpers from the structure directory.
        structure = proj / 'code/labelpack/structure'
        structure.mkdir(parents=True, exist_ok=True)
        for helper in ['struct_link_nus.py', 'struct_link_ad.py']:
            shutil.copy2(src / 'gold/up' / helper, structure / helper)
        (dst / 'work/ext').mkdir()
        (proj / 'ext/pv_src').rename(dst / 'work/ext/pv_src')
        if args.sample:
            v = proj / 'blockout/gold_seqrun_v20/v2far'
            for name, sub in [('package', '_staging'), ('ad_ref', '_adref'), ('init', '')]:
                shutil.copytree(stage / name, v / sub / sample.name)
    else:
        env = dict(os.environ, V2B_PROJ=str(proj), V2B_HV=str(dst / 'hv'))
        subprocess.run([sys.executable, str(src / 'harness/bin/link_code.py')], env=env, check=True)
        copy_missing(src / 'gold/src', proj)
    broken = [str(p) for p in dst.rglob('*') if p.is_symlink() and not p.exists()]
    if broken:
        raise SystemExit(f'Broken links {broken[:5]}')
    print(f'Staged {args.domain} in {dst}. See the domain README for inputs and environments.')

if __name__ == '__main__':
    main()
