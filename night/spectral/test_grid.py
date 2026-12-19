import numpy as np
from grid import grid

def test_scores():
 r=np.random.default_rng(2);v=r.normal(size=(6,6));a,b=r.normal(size=(2,3,8,6));lam=np.arange(1,7);s=grid(a,b,v,lam)
 assert len(s)==104
 for k in range(1,5):
    d=a+((b-a)@v)[:,:,:k]@np.linalg.inv(v)[:k]
    for beta in np.arange(0,3.1,.5):
        for prefix,x in [('partial',d),('trunc',a),('both',b)]:
            m=6 if prefix=='partial' else k
            assert np.allclose(s[beta,prefix,k],(((x@v)[:,:,:m])**2*lam[:m]**(-beta)).sum(2))
        assert np.allclose((d@v)[:,:,:k],(b@v)[:,:,:k])
    assert np.allclose(s['raw','partial',k],(d**2).sum(2))
