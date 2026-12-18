from cem import *
import os, pytest
c.device='cpu'

class Fake(torch.nn.Module):
 # Линейная модель: конечный латент = z + сумма нормированных блоков действий.
 def encode(self,x):return torch.nn.functional.adaptive_avg_pool2d(x,(2,5)).mean(1).flatten(1)
 def predict(self,h,u):return h+u

def fake_fit(seed=0):
 g=torch.Generator().manual_seed(seed);q,_=torch.linalg.qr(torch.randn(10,10,generator=g))
 return dict(u=torch.randn(10,generator=g)*.1,v=torch.randn(10,generator=g)*.1,w=torch.eye(10)*.5,P=q[:,:2]@q[:,:2].T)

def quad(target):
 # Синтетика без среды: оценка политики p = ||сумма действий - target[группа,p]||^2.
 calls=[]
 def predict(groups,acts):
    calls.append(len(groups));s=torch.tensor(acts).sum(2)
    return (s[:,:,None]-torch.tensor(target)[groups][:,None]).square().sum(-1)
 return predict,calls

def setup(m=4,k=16,rounds=3,G=2,P=2,seed=1):
 rng=np.random.default_rng(seed);first=c.actions(seed,G*k).reshape(G,k,25,2);noise=rng.standard_normal((m,rounds-1,k,25,2)).astype('f')
 return first,noise,rng.uniform(-8,8,(G,P,2))

def test_first_round_is_shared_and_later_rounds_use_common_noise():
 first,noise,t=setup();gid=np.array([0,0,1,1]);own=np.array([0,1,0,1]);noise[1]=noise[0];predict,_=quad(t)
 r=search(gid,own,first,noise,predict,elite=4)
 assert np.array_equal(r['samples'][:,:16],first[gid])
 for j in range(4):
    for q in range(2):
        assert np.array_equal(r['samples'][j,16*(q+1):16*(q+2)],np.clip(r['mean'][j,q]+r['std'][j,q]*noise[j,q],-1,1))
 assert not np.array_equal(r['mean'][0],r['mean'][1])

def test_elites_ranked_by_own_terminal_score():
 first,noise,t=setup();gid=np.array([0,0,1,1]);own=np.array([0,1,0,1]);predict,_=quad(t)
 r=search(gid,own,first,noise,predict,elite=4)
 for j in range(4):
    for q in range(2):
        sc=r['scores'][j,16*q:16*(q+1),own[j]];x=r['samples'][j,16*q:16*(q+1)][np.argsort(sc,kind='stable')[:4]]
        assert np.allclose(r['mean'][j,q],x.mean(0)) and np.allclose(r['std'][j,q],x.std(0))

def test_choice_is_first_argmin_over_whole_budget():
 first,noise,t=setup();gid=np.array([0,0,1,1]);own=np.array([0,1,0,1]);predict,_=quad(t)
 r=search(gid,own,first,noise,predict,elite=4)
 assert np.array_equal(r['choice'],r['scores'][np.arange(4),:,own].argmin(1)) and r['scores'].shape==(4,48,2)

def test_identical_searches_are_predicted_once():
 first,noise,t=setup();t[:,1]=t[:,0];gid=np.array([0,0,1,1]);own=np.array([0,1,0,1]);noise[1]=noise[0];noise[3]=noise[2];predict,calls=quad(t)
 r=search(gid,own,first,noise,predict,elite=4)
 assert calls==[2,2,2] and r['rollouts']==2*16*3

def test_adaptation_lowers_own_score_on_quadratic():
 first,noise,t=setup(m=2,k=64,rounds=4,G=1,P=2);predict,_=quad(t)
 r=search(np.zeros(2,int),np.arange(2),first,noise,predict,elite=8)
 own=r['scores'][np.arange(2),:,np.arange(2)].reshape(2,4,64)
 assert (own[:,-1].mean(1)<own[:,0].mean(1)/2).all()

def test_far_tasks():
 q=pairs(154000,144);d=geo(*q.astype(float).transpose(1,0,2));assert len(q)==144 and ((d>=175)&(d<250)).all()

def small(tmp_path):
 xy=pairs(154000,3);f=fake_fit();bundle=(Fake(),torch.zeros(2),torch.ones(2));kw=dict(seed=7000,base=155000,stages=2)
 return xy,f,bundle,kw

@torch.inference_mode()
def test_adaptive_shares_first_round_with_fixed_and_caches(tmp_path):
 xy,f,bundle,kw=small(tmp_path)
 hit=adaptive(tmp_path/'cem',bundle,xy,four(f),k=8,rounds=3,elite=2,noise=8000,**kw)
 simulate(tmp_path/'fixed',bundle,xy,four(f),k=24,**kw)
 a,b=np.load(tmp_path/'cem/s0.npz'),np.load(tmp_path/'fixed/s0.npz')
 assert np.allclose(a['scores'][:,:,:8],b['scores'][:,None,:,:8].repeat(4,1).transpose(0,1,3,2),atol=1e-5)
 assert np.array_equal(a['samples'][:,:,:8],c.actions(7000,3*24).reshape(3,24,25,2)[:,None,:8].repeat(4,1))
 assert np.array_equal(a['executed'],np.take_along_axis(a['samples'],a['choice'][:,:,None,None,None],2)[:,:,0])
 for key in ['hit','pos','choice','executed','paths','mean','std','seconds','elapsed','rollouts','xy','ids']:assert key in a
 assert a['rollouts']<=3*8+3*4*2*8
 mt=[os.stat(p).st_mtime_ns for p in sorted((tmp_path/'cem').iterdir())]
 assert np.array_equal(adaptive(tmp_path/'cem',bundle,xy,four(f),k=8,rounds=3,elite=2,noise=8000,**kw),hit)
 assert mt==[os.stat(p).st_mtime_ns for p in sorted((tmp_path/'cem').iterdir())]
 with pytest.raises(AssertionError):save(tmp_path/'cem/s0.npz',x=1)

@torch.inference_mode()
def test_executed_paths_replay(tmp_path):
 xy,f,bundle,kw=small(tmp_path);adaptive(tmp_path/'cem',bundle,xy,four(f),k=8,rounds=3,elite=2,noise=8000,**kw)
 a=np.load(tmp_path/'cem/s0.npz')
 for i in range(3):
    for h in range(4):
        e=scene(155000+i);e.target_position=torch.tensor(xy[i,1]);e.agent_position=torch.tensor(xy[i,0]);path,ds=execute(e,a['executed'][i,h])
        assert np.array_equal(path,a['paths'][i,h]) and a['hit'][i,h]==(ds.min()<16)

def test_table_paired_effects(tmp_path):
 rng=np.random.default_rng(0);x=rng.random((50,4))<.5;y=rng.random((50,4))<.6
 rows=table(x,y,tmp_path/'t.csv',boot=500)
 r={(q['planner'],q['metric']):q for q in rows}
 assert np.isclose(r['fixed256','interaction']['mean'],contrast(x)['interaction'].mean())
 assert np.isclose(r['cem-fixed','interaction']['mean'],contrast(y)['interaction'].mean()-contrast(x)['interaction'].mean())
 assert np.isclose(r['cem4x64','A']['mean'],y[:,0].mean())
 assert all(q['lo']<=q['mean']<=q['hi'] for q in rows) and len(rows)==30
 with pytest.raises(AssertionError):table(x,y,tmp_path/'t.csv',boot=500)

def test_main_end_to_end_on_fake(tmp_path,monkeypatch):
 import cem as module
 f=fake_fit();rng=np.random.default_rng(5);fit=tmp_path/'fit.npz';np.savez(fit,**{k:v.numpy() for k,v in f.items()},states=rng.random((4,10)),sstates=rng.random((4,10)))
 monkeypatch.setattr(module,'load',lambda name:(Fake().eval(),torch.zeros(2),torch.ones(2)))
 main(fit,tmp_path/'out',n=2)
 a=np.load(tmp_path/'out/cem4x64/s0.npz');b=np.load(tmp_path/'out/fixed256/executed.npz')['executed']
 assert a['samples'].shape==(2,4,256,25,2) and b.shape==(2,6,4,25,2)
 s0=np.load(tmp_path/'out/fixed256/s0.npz');assert np.array_equal(b[:,0],c.actions(ACTIONS,2*256).reshape(2,256,25,2)[np.arange(2)[:,None],s0['picks']])
 assert len(list(csv.DictReader(open(tmp_path/'out/table.csv'))))==30
 main(fit,tmp_path/'out',n=2)
