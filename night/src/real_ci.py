from explain import *
from table import interval
@torch.inference_mode()
def compare(name,w):
    z=np.load(runs/name/'s0.npz');f=filedata(runs/name/'fit.npz');p=torch.tensor(z['p']);q=(p-f['u'])@f['w']+f['v'];y=torch.tensor(np.load(runs/name/'real.npz')['y'])
    for label,P in [('L2',torch.eye(192)/np.sqrt(192)),('SFA',f['P'])]:
        a,b=[decompose((x-y)@P) for x in [p,q]]
        for key,x,t in zip(['total','common','centered'],a,b):w.writerow([name,label,key,x.mean().item(),t.mean().item(),*interval((t-x).double().numpy())])
if __name__=='__main__':
 with open(runs/'real_ci.csv','w') as fp:
    w=csv.writer(fp);w.writerow('model metric component raw corrected delta lo hi'.split())
    for name in ['3073','3074','3072','lewm']:
        if (runs/name/'real.npz').exists():compare(name,w)
