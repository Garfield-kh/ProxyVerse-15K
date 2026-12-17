"""DS-only generation boundary. Evaluator subprocesses remain unchanged."""
import os,sys,json,inspect,textwrap,hashlib,time
from pathlib import Path
D=Path((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22'))
C=Path((os.environ["V2B_PROJ"] + '/code/blockout_gold'))
ROOT=Path(__file__).parent
ACTIVE=False
def activate():
 global ACTIVE
 if ACTIVE:return
 ACTIVE=True;sys.dont_write_bytecode=True;os.environ['PYTHONDONTWRITEBYTECODE']='1'
 empty=ROOT/'empty_patches';empty.mkdir(exist_ok=True);assert empty.is_dir() and not any(empty.iterdir())
 os.environ['PATCH_DIR']=str(empty)
 os.environ['DS_GENERATOR_BOUNDARY']='1'
 paths=os.environ.get('PYTHONPATH','').split(os.pathsep)
 os.environ['PYTHONPATH']=os.pathsep.join([str(ROOT)]+[p for p in paths if p and p!=str(ROOT)])
 previous=list(sys.path)
 sys.path.insert(0,str(D/'g4/code/modules_ds'))
 from _ds_input_policy import canonical_ds_path,is_allowed_ds_input
 def audit(event,args):
  if event not in ('open','os.listdir','os.scandir') or not args:return
  value=args[0]
  if not isinstance(value,(str,bytes,os.PathLike)):return
  path=canonical_ds_path(os.fsdecode(value));forbidden=False
  if '/blockout/gold_seqrun_v20/' in path:
   forbidden=not is_allowed_ds_input(path)
  elif '/code/blockout_gold/' in path and event=='open':
   suffix=Path(path).suffix
   flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
   writing=bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
   package_metadata=('/_pylib/' in path and any(part.endswith('.dist-info') for part in Path(path).parts) and Path(path).name in {'entry_points.txt','METADATA','WHEEL','RECORD','top_level.txt'})
   forbidden=writing or (suffix not in ('.py','.pyc','.so') and not package_metadata)
  if forbidden:
   # A caught exception still records a denied attempt; no file data are read.
   record=dict(time=time.time(),pid=os.getpid(),event=event,path=path)
   with (ROOT/'denied_reads.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
   raise PermissionError('DS generator denied non-whitelisted GOLD data: '+path)
 sys.addaudithook(audit)
 sys.path.insert(0,str(C/'gold_v2_bld/v3/exp_v24/final121_v2/modules'))
 import w7lib as lib
 source=textwrap.dedent(inspect.getsource(lib.Scene.__init__))
 block='''    zf = f"{W.P}/blockout/gold_seqrun_v20/gold_v2_bld/v3/final121/{key}/mat/data/zone.npz"
    if os.path.exists(zf):
        self.zone = _zone_poly(zf, ("road", "corridor")); self.zone_inf = _zone_poly(zf, ("forb_inf",))
'''
 assert block in source,'upstream Scene changed; fail closed'
 source=source.replace(block,'    self.ds_generation_sources = "DS geometry + allowed labels/sensors; no GOLD zone raster"\n')
 ns=dict(lib.__dict__);exec(compile(source,'<ds-only-w7-scene>','exec'),ns)
 lib.Scene.__init__=ns['__init__']
 # nusc_xf source uses allowed labelpack metadata, raw nuScenes poses,
 # staging LiDAR/cameras and data_ref OSM. Never reuse its Gold-code cache.
 import nusc_xf as xf
 cache=ROOT/'cache/nusc_xf';cache.mkdir(parents=True,exist_ok=True)
 xf.TDIR=str(cache)
 original_load_osm=lib.Scene.load_osm
 def ds_load_osm(self):
  if not self.key.startswith('nuscenes'):return original_load_osm(self)
  import fcntl
  token=hashlib.sha256(self.key.encode()).hexdigest()
  with (cache/(token+'.lock')).open('a+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   return original_load_osm(self)
 lib.Scene.load_osm=ds_load_osm

 sys.path[:]=previous+[p for p in sys.path if p not in previous]
 with (ROOT/'activated.jsonl').open('a') as f:
  f.write(json.dumps(dict(time=time.time(),pid=os.getpid(),argv=sys.argv,boundary_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),gold_zones_disabled=True,empty_patch_dir=str(empty)))+'\n')
