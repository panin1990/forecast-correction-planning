import torch,numpy as np

def test_roll_uses_all_actions_in_order():
    from control import roll
    class Add:
        def predict(self,z,a):
            assert z.shape[1]<=3
            return z+a.sum(-1,keepdim=True)
    p=roll(Add(),torch.ones(2,1),torch.ones(2,4,25,2),1.)
    assert p.shape==(2,4,1) and (p==51).all()

def test_rank_and_control():
    from control import correctors,choose
    x=torch.linspace(-1,1,512)[:,None];c=correctors(x,-x+2)
    p=torch.tensor([[[-1.],[0.],[1.]]]);goal=torch.tensor([[3.]])
    assert choose(p,goal,c['raw']).item()==2 and choose(p,goal,c['ridge']).item()==0
