import numpy as np
from measure import rho,latent,estimate

def test_ties():
 assert np.isclose(rho(np.array([1,2,2]),np.arange(3)),np.sqrt(.75));assert np.isnan(rho(np.ones(3),np.arange(3)))
def test_common():
 y=np.arange(24.).reshape(3,2,4);q=latent(y+3,y,np.zeros(4));assert np.allclose(q['common'],9);assert np.allclose(q['center'],0);assert np.allclose(q['cos'],1)
def test_clusters():
 m,b=estimate(np.array([1.,1.,0.])[:,None],np.array([0,0,1]),2);assert m.item()==2/3 and set(b.ravel())=={0.,2/3,1.}
