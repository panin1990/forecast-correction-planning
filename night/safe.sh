#!/bin/bash
set -eu
export PYTHONPATH=.:final:night/src:night/abl:night/cem OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.25 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.15
[ "$(sysctl -n kern.memorystatus_vm_pressure_level)" = 1 ]
exec nice -n 12 "${P:-../../../.pilot-env/bin/python}" -u -c '
import torch,sys,runpy,resource,time,subprocess
torch.set_num_threads(1);torch.set_num_interop_threads(1)
import trial
fn=trial.predictions;last=0
def guard():
 global last
 if time.monotonic()-last>8:
  last=time.monotonic();rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  if rss>2400*1024**2 or subprocess.check_output(["sysctl","-n","kern.memorystatus_vm_pressure_level"]).strip()!=b"1":raise RuntimeError("memory guard")
def safe(*args):
 guard();return fn(*args)
encode=trial.c.encode
def bounded(*args,**kwargs):
 guard();return encode(*args,**kwargs)
trial.c.encode=bounded
trial.predictions=safe;sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name="__main__");print("peak RSS MiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)' "$@"
