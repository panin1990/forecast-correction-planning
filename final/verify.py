from measure import *
from collections import defaultdict
s=np.load('sadl.npz');p,y=[torch.tensor(s[k]) for k in ('p','y')];assert torch.equal(R(p),c.correctors(p[:512],y[:512])['ridge'](p));print('Gap',*[np.mean((x[512:].numpy().astype(float)-y[512:].numpy())**2) for x in [p,R(p)]])
for k in sys.argv[1:]:
 f=root/k;ep=dict(np.load(f/'episodes.npz'));n=len(ep['links']);p0=np.load(f/'plan0.npz');d0=np.linalg.norm(p0['pos']-p0['goal'],axis=-1);print(k,'already near',sum(d0<16),'within one max step',sum(d0<16+5*np.sqrt(2)))
 groups=defaultdict(list);mids=defaultdict(list);rowcount=0;flat=0
 with gzip.open(f/'candidates.csv.gz','rt') as stream:
    it=csv.DictReader(stream)
    for stage in range(2):
        plan=np.load(f/f'plan{stage}.npz');tasks=plan['task'];pos=plan['pos']
        for r,i in enumerate(tasks):
            a=[next(it) for _ in range(64)];rowcount+=64;assert all(int(x['row'])==r and int(x['stage'])==stage and int(x['task'])==i and int(x['candidate'])==j for j,x in enumerate(a))
            win=np.array([int(x['hit']) for x in a]);flat+=len(set(x['minpx'] for x in a))==1
            if not stage:continue
            branches=''.join(b for b in 'AB' if b in a[0]['branches']);
            if not branches:continue
            picks=[np.argmin([np.float32(x[b]) for x in a]) for b in 'AB'];diff=win[picks[1]]-win[picks[0]];groups[branches].append(diff);mids[i].append(diff)
            for j in range(4):
                if ep['links'][i,j]==r:assert np.array_equal(ep['history'][i,j,-1],pos[r])
    assert not list(it)
 print('rows,flat',rowcount,flat,'branches n,gained,lost',[(b,len(t),t.count(1),t.count(-1)) for b,t in groups.items()]);print('tasks',len(mids));q=np.random.default_rng(81027).integers(n,size=(5000,n));
 for equal in (False,True):
    x=np.array([np.mean(mids[i]) if i in mids and equal else sum(mids.get(i,[])) for i in range(n)]);w=np.array([min(len(mids.get(i,[])),1 if equal else 2) for i in range(n)]);ci=np.percentile(x[q].sum(1)/w[q].sum(1),[2.5,97.5]);print('equal task weighting',equal,x.sum()/w.sum(),ci)
    if not equal:
        row=next(b for b in csv.DictReader(open(f/'second_ci.csv')) if b['metric']=='B-A.top1');assert np.allclose([x.sum()/w.sum(),*ci],[float(row[v]) for v in ['mean','lo','hi']])
