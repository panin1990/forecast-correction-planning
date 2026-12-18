# Exploratory, after factorial results. No new rollouts or fitting.
from geometry import *
P=torch.tensor(np.load(out/'basis.npz')['P']);torch.set_num_threads(1)
for stage in [0,1]:
 r=root/'fresh';plan=np.load(r/f'plan{stage}.npz');subset=np.arange(len(plan['task'])) if not stage else np.unique(np.load(r/'episodes.npz')['links'][:,:2]);rows=[]
 for i in subset[subset>=0]:
    y=torch.tensor(np.load(r/f'obs{stage}/{i}.npz')['y'][:,-1]);p=torch.tensor(plan['p'][i,:,-1]);row=[]
    for q in [p,R(p)]:
        e=(q-y)@P;row.extend([e.square().sum(1).mean().item(),e.mean(0).square().sum().item(),(e-e.mean(0)).square().sum(1).mean().item()])
    rows.append([plan['task'][i],*row])
 print(stage,len(rows),np.mean(rows,0)[1:]);np.savetxt(out/f'error{stage}.csv',rows,delimiter=',',header='task,raw,common,center,R,Rcommon,Rcenter',comments='')
