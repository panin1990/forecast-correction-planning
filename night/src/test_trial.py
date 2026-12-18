from trial import *
def test_ridge():
 x,y=torch.randn(2,40,8);u,v,w=fit(x,y)
 assert torch.equal((x-u)@w+v,c.correctors(x,y)['ridge'](x))
def test_tasks():
 q=pairs(121070,12);d=geo(*q.astype(float).transpose(1,0,2));assert ((d>=175)&(d<250)).all()
def test_contrast():
 assert np.array_equal(contrast(np.eye(4))['interaction'],[1,-1,-1,1])
