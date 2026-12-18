from run_final import *
@torch.inference_mode()
def collect(folder,base,stage,m):
 plan=dict(np.load(folder/f'plan{stage}.npz'));acts=np.load(folder/'actions.npy')[stage];out=folder/f'obs{stage}';out.mkdir(exist_ok=True);clock=time.time()
 for r,i in enumerate(plan['task']):
    path=out/f'{r}.npz'
    if path.exists():
        with np.load(path) as f:assert f['y'].shape==(64,5,192)
        continue
    e=scene(base+int(i));assert np.array_equal(e.target_position.numpy(),plan['goal'][r]);xy=[];dist=[];frames=[];y=[]
    for a in acts[i]:
        e.agent_position=torch.tensor(plan['pos'][r]);x,d=execute(e,a);xy.append(x);dist.append(d)
        for pos in x[5::5]:
            e.agent_position=torch.tensor(pos);frames.append(e.render())
            if len(frames)==16:
                y.append(c.encode(m,frames).numpy());frames=[]
    np.savez(path,xy=np.array(xy),dist=np.array(dist),y=np.concatenate(y).reshape(64,5,192));
    if r%20==0:print(folder,stage,r,len(plan['task']),round(time.time()-clock,2),flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);m=s.load(device=c.device)
 for name,base in [('old',32000),('fresh',42000)]:
    for t in range(2):collect(root/name,base,t,m)
