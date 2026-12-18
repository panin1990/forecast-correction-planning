from geometry import *
for b,tag in enumerate(['near','far']):
 z=dict(np.load(out/(tag+'.npz')));a,g=z['xy'].transpose(1,0,2).astype(float);d=geo(a,g);print(tag,d.min(),d.max());l,h=[(25,75),(175,250)][b];assert np.all((l<=d)&(d<h));assert np.array_equal(z['scores'].argmin(2),z['picks']);assert (z['mask'][z['stage']==0]==15).all();assert (z['stage']==0).sum()==600
 hit=np.zeros((600,4),int);prev=np.zeros_like(hit);pos=np.repeat(a[:,None,:],4,axis=1);actions=np.load(out/(tag+'_actions.npy'));assert np.allclose(np.linalg.norm(z['path'][:,1:]-g[z['i'],None],axis=-1),z['distances'],atol=2e-5)
 for i,k,t,x,ds in zip(*[z[key] for key in ['i','k','t','path','distances']]):
    assert t==prev[i,k] and hit[i,k]==0 and np.array_equal(x[0],pos[i,k]);prev[i,k]+=1;pos[i,k]=x[-1];hit[i,k]=int(ds.min()<16)
    if t==0:assert z['first'][i,k]==ds.min()
 assert np.array_equal(hit,z['hit']);assert (prev[hit==0]==len(actions)).all()
 for j,k in [(0,1),(2,3),(0,2),(1,3)]:
    change=hit[:,k]-hit[:,j];print(j,k,'gain/loss',(change>0).sum(),(change<0).sum())
 v0=hit@np.array([1,-1,-1,1]);boots=np.random.default_rng(81028).integers(600,size=(5000,600));print('interaction',v0.sum(),np.percentile(v0[boots].mean(1),[2.5,97.5]));print('selected',len(z['i']))
