from extra import *
from table import interval
@torch.inference_mode()
def repeat(name):
 folder=runs/('new'+name);folder.mkdir(exist_ok=True);bundle=load(name);f=filedata(runs/name/'fit.npz');file=folder/'fit.npz'
 if not file.exists():
    x,y,st=calibration(*bundle,200000,512);u,v,w=fit(x,y);save(file,states=st,u=u,v=v,w=w)
 other=dict(filedata(file),P=f['P']);a,b=four(f),four(other);xy=pairs(211070,120);assert len(np.unique(np.vstack([xy.reshape(-1,4),np.load(runs/name/'s0.npz')['xy'].reshape(-1,4),other['states'][:,:4].numpy()]),axis=0))==1232
 simulate(folder,bundle,xy,lambda p,g:torch.cat([a(p,g),b(p,g)],1),policies=8,seed=216000,base=220000,cache=False)
 h=np.load(folder/'s5.npz')['hit'];v=contrast(h[:,:4]);q=contrast(h[:,4:]);
 with open(folder/'summary.csv','w') as fp:
    w=csv.writer(fp);w.writerow('fit metric mean lo hi'.split())
    for mode,d in [('base',v),('new',q),('difference',{k:q[k]-v[k] for k in q})]:
        for key,x in d.items():w.writerow([mode,key,*interval(x)])
if __name__=='__main__':repeat(sys.argv[1])
