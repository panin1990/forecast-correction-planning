import control as c, torch,numpy as np,sys
from env_tworoom import TwoRoomEnv
c.device='mps';torch.set_num_threads(2)

def scene(i):
    e=TwoRoomEnv();e.reset(seed=i);return e

def execute(e,seq,stop):
    for a in seq:
        _,_,done,_,info=e.step(a)
        if done and stop:break
    return done,info['distance_to_target']

@torch.inference_mode()
def run(m,name,std=None,mu=0):
    use=[];a=c.actions(75000,640)
    if std is None:std=float(a[:512].std())
    def rollout(z,acts):
        u=torch.tensor(((acts-mu)/std).astype('f'),device=c.device)
        return c.roll(m,z.to(c.device),u,1.).cpu()
    for start in range(0,640,32):
        scenes=[scene(22000+i) for i in range(start,start+32)]
        x=c.encode(m,[e.render() for e in scenes]);u=a[start:start+32]
        for e,seq in zip(scenes,u):execute(e,seq,False)
        y=c.encode(m,[e.render() for e in scenes]);use.append(torch.stack([rollout(x,u[:,None])[:,0],y]))
    p,y=torch.cat(use,1);co=c.correctors(p[:512],y[:512]);print(name,std,{k:float((f(p[512:])-y[512:]).square().mean()) for k,f in co.items()})
    results={};N=128
    for k in ['raw','ridge','shift','random']:
        scenes=[scene(32000+i) for i in range(N)];done=np.zeros(N,bool);dist=np.zeros(N)
        goal=c.encode(m,[e._target_img.permute(1,2,0).numpy() for e in scenes]);chosen=[]
        for t in range(2):
            acts=c.actions(91000+t,N*64).reshape(N,64,25,2)
            if k=='random':idx=np.zeros(N,int)
            else:
                z=c.encode(m,[e.render() for e in scenes]);pred=torch.cat([rollout(z[i:i+4],acts[i:i+4]) for i in range(0,N,4)])
                idx=c.choose(pred,goal,co[k]).numpy()
            chosen.append(idx)
            for i,e in enumerate(scenes):
                if not done[i]:done[i],dist[i]=execute(e,acts[i,idx[i]],True)
        print(k,done.sum(),dist.mean());results[k]=dist;results[k+'idx']=chosen
    np.savez(name+'.npz',p=p.numpy(),y=y.numpy(),**results)
if __name__=='__main__':
    import model
    run(model.load(device=c.device),'lewm')
