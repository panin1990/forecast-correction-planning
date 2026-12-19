import sys
sys.path.insert(0,'night/spectral')
from grid import *
from extra import proposals
from opportunities import fast
from trial import *
@torch.inference_mode()
def live(name):
    n=128;folder=runs/name;f=fitdata(name);m,mu,std=load(name);es=[scene(130000+i) for i in range(n)]
    z=np.load(folder/'s0.npz');xy=z['xy'][:n];g=z['g'][:n].astype(float);keys=list(scores(z['p'][:1].astype(float),g[:1],f));names=['/'.join(map(str,k)) for k in keys]
    pos=np.repeat(xy[:,0,None],len(keys),axis=1);hit=np.zeros(pos.shape[:2],bool)
    for t in range(6):
        file=cache/f'{name}_{t}.npz'
        if file.exists():
            old=np.load(file);assert list(old['names'])==names;pos=old['pos'];hit=old['hit'];continue
        a=proposals(t,n,64);bank=np.load(folder/f's{t}.npz');prev=bank['p'];ids=bank['ids'][:n];ref=bank['paths'][:n,:,0];reuse={(i,ref[i,h].tobytes()):ids[i,h] for i,h in zip(*np.where(ids>=0))}
        batch=defaultdict(list);picks=np.full(hit.shape,-1);start=pos.copy()
        for i,h in zip(*np.where(~hit)):batch[i,pos[i,h].tobytes()].append(h)
        print(name,t,len(batch),time.ctime());items=list(batch.items())
        for off in range(0,len(items),16):
            jobs=items[off:off+16];ii=[key[0] for key,_ in jobs];frames=[];miss=[];p=np.empty((len(jobs),64,192))
            for j,(key,hs) in enumerate(jobs):
                if key in reuse:p[j]=prev[reuse[key]];continue
                i=ii[j];e=es[i];e.agent_position=torch.tensor(pos[i,hs[0]]);e.target_position=torch.tensor(xy[i,1]);frames.append(e.render());miss.append(j)
            if miss:p[miss]=predictions(m,mu,std,frames,a[np.array(ii)[miss]]).numpy()
            sc=np.stack(list(scores(p,g[ii],f).values()),1);assert np.isfinite(sc).all();ch=sc.argmin(2)
            d,end=fast(np.array([pos[i,hs[0]] for (i,_),hs in jobs]),xy[ii,1],a[ii])
            for j,((i,_),hs) in enumerate(jobs):
                sel=ch[j,hs];picks[i,hs]=sel;hit[i,hs]=d[j,sel]<16;pos[i,hs]=end[j,sel]
        save(file,names=names,start=start,pos=pos,hit=hit,picks=picks)
if __name__=='__main__':live(sys.argv[1])
