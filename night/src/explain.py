from extra import *

def decompose(e):
    avg=e.mean(1,keepdim=True)
    return [t.square().sum(-1).mean(1) for t in [e,avg,e-avg]]

def crossing(path,x):
    return np.where((x<112)[:,None,None],path[...,0]>=124,path[...,0]<=100).any(2)

def behavior(name):
    door=np.zeros((600,4),bool);rows=[]
    for t in range(6):
        z=np.load(runs/name/f's{t}.npz');xy=z['xy'];path=z['paths'];start=xy[:,0,0];goal=xy[:,1,0]
        mask=((start<=100)&(goal>=124))|((start>=124)&(goal<=100))
        ds=np.linalg.norm(path[:,:,1:]-xy[:,None,None,1],axis=3)
        path[:,:,1:][np.cumsum(ds<16,axis=2)-(ds<16).astype(int)>0]=np.nan
        door|=crossing(path,start)
        for k in range(4):
            rows.append([name,t+1,'ABCD'[k],mask.sum(),door[mask,k].sum(),z['hit'][mask,k].sum(),np.sum(z['hit'][mask,k]&~door[mask,k])])
    return rows

def true_codes(name,end):
    file=runs/name/'real.npz'
    if not file.exists():
        m=load(name)[0];e=scene(130000);ys=[]
        for chunk in torch.tensor(end.reshape(-1,2)).split(128):
            ys.append(c.encode(m,[e._render_frame(a).permute(1,2,0).numpy() for a in chunk]))
        save(file,y=torch.cat(ys).reshape(*end.shape[:2],-1))
    return torch.tensor(np.load(file)['y'])

def err(name):
    first=np.load('night/models/raw/first.npz');z=np.load(runs/name/'s0.npz');assert np.array_equal(z['xy'],first['xy']);assert np.array_equal(z['ids'][:,0],np.arange(600))
    f=filedata(runs/name/'fit.npz');P=f['P'];p=torch.tensor(z['p']);q=(p-f['u'])@f['w']+f['v'];y=true_codes(name,first['end']);g=torch.tensor(z['g'])[:,None];rows=[]
    for label,proj in [('L2',torch.eye(192)/np.sqrt(192)),('SFA',P),('slow4',P[:,:4]),('rest',P[:,4:])]:
        target=y@proj;center=target-target.mean(1,keepdim=True);a,b=0,0
        for key,x in [('raw',p),('corr',q),('real',y)]:
            d=x@proj;dc=d-d.mean(1,keepdim=True);cs=torch.nn.functional.cosine_similarity(dc.flatten(1),center.flatten(1))
            pick=((x-g)@proj).square().sum(-1).argmin(1).numpy();loss=first['geod'][np.arange(600),pick]
            rows.append([name,label,key,*[h.mean().item() for h in decompose(d-target)],dc.square().sum(2).mean().item(),cs.mean().item(),loss.mean()])
    return rows

@torch.inference_mode()
def start():
    if len(sys.argv)>1:
        name=sys.argv[1];true_codes(name,np.load('night/models/raw/first.npz')['end']);return
    names=['3073','3074','3072','lewm']
    for file,fn,head in [('crossing',behavior,'model stage method n_opposite crossed hit hit_not_crossed'),('real_errors',err,'model metric prediction total common centered spread cos selected_geod')]:
        with open(runs/(file+'.csv'),'w') as o:
            w=csv.writer(o);w.writerow(head.split())
            for name in names:w.writerows(fn(name));o.flush()
if __name__=='__main__':start()
