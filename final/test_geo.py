from geometry import *
def test_path():
 a=np.array([[50.,49],[50,150],[105,50],[50,100]]);b=np.array([[150.,49],[150,150],[155,50],[50,150]])
 d=geo(a,b);assert np.allclose(d,[100,np.hypot(50,85.25)+24+np.hypot(26,85.25),50,50]);assert np.allclose(d,geo(b,a))
