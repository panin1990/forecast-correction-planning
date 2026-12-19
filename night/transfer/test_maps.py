from maps import *

def test_maps():
 for h,y in door.items():
    e=world(h,1);wall,opening=e._wall_and_door_masks();im=e._render_frame(torch.tensor([30.,130.]))
    assert not (wall&opening).any() and int(opening.sum())==11*29
    for j in range(21,204):
        assert bool(opening[j,112])==(abs(j-y)<=14)
        assert bool(wall[j,112])==(abs(j-y)>14)
        typ='door' if abs(j-y)<=14 else 'wall'
        assert np.array_equal(im[:,j,112].numpy(),e.variation_space[typ]['color'].value)
        for x,dx in [(100,5),(124,-5)]:
            z=e._apply_collisions(torch.tensor([float(x),j]),torch.tensor([float(x+dx),j]))
            assert (z[0].item()==x+dx)==(abs(j-y)<=15.75)
    p=np.array([[50.,y],[50.,180 if y<100 else 30]])
    d,v=measure(h,p,p+[120,0]);assert np.allclose(d[0],120) and d[1]>120 and list(v)==[True,False]
    x=tasks(h);d,v=measure(h,*x.transpose(1,0,2));assert len(x)==600 and d.min()>=175 and d.max()<250
    assert route(h,x).max()<=150

def test_score():
 from run_transfer import evaluate,spaces
 r=np.random.default_rng(0);v=r.normal(size=(192,192));lam=np.arange(1.,193);f=dict(u=r.normal(size=192),v=r.normal(size=192),w=r.normal(size=(192,192)),V=v,lam=lam,P=v/lam)
 a=r.normal(size=(2,64,192));g=r.normal(size=(2,192));x=(a-g[:,None])@v;y=((a-f['u'])@f['w']+f['v']-g[:,None])@v
 sc=evaluate(a,g,{'O':f},['CO','DOO','top4','rest4','rand0']);q=spaces[0];assert np.allclose(q.T@q,np.eye(4))
 for i,z in enumerate([x,y,np.concatenate([y[...,:4],x[...,4:]],2),np.concatenate([x[...,:4],y[...,4:]],2),x+((y-x)@q)@q.T]):
    assert np.allclose(sc[:,i],((z@np.linalg.inv(v)@f['P'])**2).sum(-1))

def test_parity():
 from run_transfer import dynamics,render,tr
 for h in door:
    x=tasks(h)[:64];a=tr.c.actions(seed(h)+100,600*64).reshape(600,64,25,2)[:64,:1];e=world(h,seed(h)+1000);end,ds=dynamics(h,x[:,0],x[:,1],a)
    for i,(p,g) in enumerate(x):
        e.agent_position=torch.tensor(p);e.target_position=torch.tensor(g);assert np.array_equal(e.render(),render(e,p));path,d=tr.execute(e,a[i,0]);assert np.array_equal(path[-1],end[i,0]) and np.isclose(ds[i,0],d.min())

def test_calibration_border():
 for h in door:
    for i in range(32):
        e=world(h,seed(h)+2000+i);xy=e._get_obs().numpy()[:4].reshape(2,2);assert (xy>=21).all() and (xy<=203).all() and free(h,xy).all()
