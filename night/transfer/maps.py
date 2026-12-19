import numpy as np, torch,sys
from pathlib import Path
sys.path.insert(0,'night/audit')
import geo_check as geo
from trial import scene
root=Path('night/transfer');cache=root/'cache';door=dict(O=49,U=38,L=175)
def seed(h):return 510000+10000*'OUL'.index(h)
def free(h,x):return geo.free(x-[0,door[h]-49]) & ((x>=21)&(x<=203)).all(-1)
def world(h,i):
 e=scene(i);e.door_positions[0]=door[h];r=np.random.default_rng(seed(h)+6000+i-seed(h) if i>=seed(h) else i+6000)
 for key in ('agent_position','target_position'):
    while not free(h,getattr(e,key).numpy()):setattr(e,key,torch.tensor(r.uniform(21,203,2),dtype=torch.float32))
 e._target_img=e._render_frame(e.target_position);return e

def measure(h,a,b):
 shift=[0,door[h]-49];return geo.geodesic(a-shift,b-shift),geo.visible(a-shift,b-shift)
def tasks(h):
 r=np.random.default_rng(seed(h));rows=[]
 while len(rows)<600:
    xy=r.uniform(21,203,(4096,2,2)).astype('f');xy=xy[free(h,xy).all(1)];d,_=measure(h,*xy.transpose(1,0,2));rows.extend(xy[(d>=175)&(d<250)])
 x=np.stack(rows[:600]);assert len(np.unique(x.reshape(600,4),axis=0))==600;return x

def step(h,x,a):
 left=x[...,0]<112;q=np.clip(x+5*a,21,203);u=q[...,0];closed=np.abs(q[...,1]-door[h])>15.75
 u[left&closed&(u>100)]=99.5;u[~left&closed&(u<124)]=124.5;return q

def route(h,xy):
 # To the door level, across, then to goal; no obstacle when travelling vertically in room.
 x=xy[:,0].copy();g=xy[:,1];n=np.zeros(len(x))
 for t in [np.column_stack([x[:,0],np.full(len(x),door[h])]),np.column_stack([g[:,0],np.full(len(x),door[h])]),g]:
    for _ in range(42):
        a=np.clip((t-x)/5,-1,1).astype('f');n+=(np.abs(a).max(1)>1e-5);x=step(h,x,a)
    assert np.allclose(x,t,atol=1e-4)
 return n
