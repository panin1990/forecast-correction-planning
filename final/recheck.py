from geometry import *
@torch.inference_mode()
def audit():
 m=s.load(device=c.device);mu,std=s.action_stats();P=torch.tensor(np.load(out/'basis.npz')['P']);torch.set_num_threads(2)
 for b,tag in enumerate(['near','far']):
    z=dict(np.load(out/(tag+'.npz')));acts=np.load(out/(tag+'_actions.npy'));ids=np.where(z['stage']==0)[0];assert np.array_equal(z['task'][ids],np.arange(600));envs=[scene(60000+b*600+i) for i in range(600)]
    for e,(a,g) in zip(envs,z['xy']):e.agent_position=torch.tensor(a);e.target_position=torch.tensor(g)
    for j in range(0,600,16):
        es=envs[j:j+16];goal=c.encode(m,[e._render_frame(e.target_position).permute(1,2,0).numpy() for e in es]);obs=c.encode(m,[e.render() for e in es]);args=(torch.tensor(acts[0,j:j+16])-mu)/std
        p=torch.cat([c.roll(m,x.to(c.device),y.to(c.device),1.).cpu() for x,y in zip(obs.split(4),args.split(4))]);diff=[v0-goal[:,None] for v0 in (p,R(p))];scores=torch.stack([h.square().sum(-1) for h in diff+[r@P for r in diff]],1);assert np.array_equal(scores.argmin(-1).numpy(),z['picks'][ids[j:j+16]])
    lookup={(i,k,t):p[k] for i,t,p,w in zip(z['task'],z['stage'],z['picks'],z['mask']) for k in range(4) if w&(1<<k)}
    for i,k,t,x in zip(z['i'],z['k'],z['t'],z['path']):
        e=envs[i];e.agent_position=torch.tensor(x[0]);p=lookup.pop((i,k,t));assert np.array_equal(execute(e,acts[t,i,p])[0],x)
    assert not lookup;print(tag,'initial picks and all paths OK')
audit()
