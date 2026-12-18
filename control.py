import torch,numpy as np

def roll(m,z,a,std):
    b,k=a.shape[:2];u=a.reshape(b*k,5,10)/std
    h=z.repeat_interleave(k,0)[:,None]
    for i in range(5):
        new=m.predict(h,u[:,max(0,i-2):i+1])[:,-1:]
        h=torch.cat([h[:,-2:],new],1)
    return new.reshape(b,k,-1)

def correctors(x,y):
    u=x.mean(0);v=y.mean(0);g=(x-u).double()
    w=torch.linalg.solve(g.T@g+.01*torch.eye(g.size(1)),g.T@(y-v).double()).float()
    return dict(raw=lambda p:p,shift=lambda p:p-u+v,ridge=lambda p:(p-u)@w+v)

def choose(p,goal,c):
    return (c(p)-goal[:,None]).square().sum(-1).argmin(1)

def actions(seed,n):
    rng=np.random.default_rng(seed);base=rng.normal(size=(n,1,2));blocks=base+.85*rng.normal(size=(n,5,2))
    return np.clip(blocks.repeat(5,axis=1)+rng.normal(0,.22,(n,25,2)),-1,1).astype('f')

def encode(m,images):
    t=torch.tensor(np.stack(images)).permute(0,3,1,2).float()/255
    t=(t-t.new_tensor([.485,.456,.406])[None,:,None,None])/t.new_tensor([.229,.224,.225])[None,:,None,None]
    return torch.cat([m.encode(z.to(device)).cpu() for z in t.split(16)])
