from opportunities import *
def test_fast():
 f=np.load('night/models/raw/first.npz');a=c.actions(126000,600*64).reshape(600,64,25,2);d,end=fast(f['xy'][:,0],f['xy'][:,1],a);assert np.array_equal(end,f['end']);assert np.allclose(d,f['dist'],atol=2e-5)
