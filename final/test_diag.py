import torch,numpy as np

def test_policy():
 from run_final import scores,roll,c,s
 m=s.load();z=torch.randn(2,192);a=torch.randn(2,4,25,2);p=roll(m,z,a);assert torch.equal(p[:,:,-1],c.roll(m,z,a,1.))
 g=torch.randn_like(z);r=scores(p,g);assert torch.equal(r[:,0],(p[:,:,-1]-g[:,None]).square().sum(-1));assert (r[:,2]<=r[:,0]).all();assert (r[:,3]<=r[:,1]).all()
