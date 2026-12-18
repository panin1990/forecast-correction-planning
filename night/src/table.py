from trial import *
from functools import lru_cache
@lru_cache(5)
def draws(n):return np.random.default_rng(129001).integers(n,size=(10000,n),dtype=np.int64)
def interval(v):return v.mean(),*np.percentile(v[draws(len(v))].mean(1),[2.5,97.5])

def summary():
 rows=[]
 def record(tag,label,x,ref=None):
    vals=contrast(x)
    if ref is not None:vals['delta_I']=vals['interaction']-contrast(ref)['interaction']
    for key,v in vals.items():rows.append([tag,label,len(x),key,*interval(v)])
 def data(tag,t=5):return np.load(runs/tag/f's{t}.npz')
 base=data('3072')['hit'];record('base','120',base[:120]);record('base','128',base[:128]);record('base','80',base[:80])
 for tag in ('k32','k128','short','flip','swap','smooth'):
    z=data(tag,9 if tag=='short' else 5);record(tag,'full',z['hit'],base[:120])
 z=data('swapfit');assert np.array_equal(z['hit'][:,:4],base[:128]);
 for j,lab in enumerate(('base','R','P','both')):record('swapfit',lab,z['hit'][:,4*j:4*j+4],base[:128])
 for t in [1,3,5]:
    z=data('distance',t);a,b=z['xy'].astype(float).transpose(1,0,2);d=geo(a,b);vis=d<=np.linalg.norm(a-b,axis=1)+1e-7
    for j in range(9):
        band=np.arange(900)//100==j;assert ((d[band]>=25*(j+1))&(d[band]<25*(j+2))).all()
        for group,mask in [('all',band),('direct',band&vis),('detour',band&~vis)]:
            if mask.any():record('band'+str(25*(t+1))+'_'+group,str(25*(j+1)),z['hit'][mask])
    for lab,ok in [('direct',vis),('detour',~vis)]:record('pooled'+str((t+1)*25),lab,z['hit'][ok])
 for tag,n in [('size',80),('ablate',128)]:
    z=data(tag);x=z['hit'];names=z['names'];groups={}
    for j in range(0,len(names),2):
        name=names[j][:-3];y=np.column_stack([base[:n,0],x[:,j],base[:n,2],x[:,j+1]])
        record(tag,name,y,base[:n]);
        if tag=='size':groups.setdefault(name.split('_')[1],[]).append(y)
    for count,ys in groups.items():record('size_avg',count,np.mean(ys,0),base[:n])
 with open(runs/'summary.csv','w') as o:
    w=csv.writer(o);w.writerow('study condition n metric mean lo hi'.split());w.writerows(rows)
if __name__=='__main__':summary()
