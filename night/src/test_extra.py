from extra import *
def test_transform():
 x=np.array([[40,67],[175,123]],'f');assert np.array_equal(transform(x,'swap'),x[:,::-1]);assert np.array_equal(transform(x,'flip'),[[40,157],[175,101]])
 for t in ('swap','flip'):
    assert np.array_equal(transform(transform(x,t),t),x)
def test_budget():
 a=c.actions(126001,600*64).reshape(600,64,25,2)[:3]
 assert np.array_equal(proposals(1,3,32),a[:,:32]);assert np.array_equal(proposals(1,3,128)[:,:64],a)
def test_nojump():
 e=scene(130000);e.agent_position=torch.tensor([111.,64.]);e.step([0,1]);assert e.agent_position[0]<100
 e=scene(130000);smooth(e);e.agent_position=torch.tensor([111.,64.]);e.step([0,1]);assert e.agent_position.tolist()==[111.,64.]
