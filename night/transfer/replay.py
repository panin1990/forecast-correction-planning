from maps import *
from trial import c,execute
import csv

def validate(name,h,summary):
    stages=[np.load(cache/f'{name}{h}_{t}.npz') for t in range(6)];xy=tasks(h);names=list(stages[0]['names']);active=np.ones((600,len(names)),bool);seen=~active;old=np.repeat(xy[:,0,None],len(names),1);wrong=0;checked=0;e=world(h,seed(h)+1000)
    for t,z in enumerate(stages):
        assert np.array_equal(z['start'],old) and np.array_equal(z['xy'],xy) and list(z['names'])==names
        picks=z['picks'];assert np.array_equal(active,picks>=0);ii,jj=np.where(active);a=c.actions(seed(h)+100+t,600*64).reshape(600,64,25,2);hit=z['hit'];pos=z['pos'];assert hit[~active].all() and np.array_equal(pos[~active],old[~active]);seen|=z['covered'];assert np.all(~hit|seen)
        # Reimplement collision predicates, candidate set minimum and executed argmin independently
        for offset in range(0,len(ii),128):
            ix=ii[offset:offset+128];jx=jj[offset:offset+128];x=old[ix,jx,None,0];y=old[ix,jx,None,1];b=a[ix];dist=np.full((len(ix),64),np.inf)
            for k in range(25):
                y=np.clip(y+5*b[:,:,k,1],21,203);u=np.clip(x+5*b[:,:,k,0],21,203);closed=(y<door[h]-15.75)|(y>door[h]+15.75);x=np.where(closed,np.where(x<112,np.where(u>100,99.5,u),np.where(u<124,124.5,u)),u).astype('f');dist=np.minimum(dist,np.sqrt((x-xy[ix,1,None,0])**2+(y-xy[ix,1,None,1])**2))
            sel=np.arange(len(ix)),picks[ix,jx];assert np.array_equal(pos[ix,jx],np.column_stack([x[sel],y[sel]]));assert np.array_equal(hit[ix,jx],dist[sel]<16);assert np.array_equal(z['covered'][ix,jx],dist.min(1)<16)
        for i,j in zip(ii[::137],jj[::137]):
            e.agent_position=torch.tensor(old[i,j]);e.target_position=torch.tensor(xy[i,1]);path,d=execute(e,a[i,picks[i,j]]);checked+=1;wrong+=int(not np.array_equal(path[-1],pos[i,j]) or (d.min()<16)!=hit[i,j])
        active=~hit;old=pos
    assert wrong==0
    with open(root/f'paired{name}{h}.csv','w') as fp:
        w=csv.writer(fp);w.writerow(['id',*names]);w.writerows([[i,*row.astype(int)] for i,row in enumerate(hit)])
    for j,n in enumerate(names):summary.writerow([name,h,n,hit[:,j].sum(),seen[:,j].sum(),sum(z['covered'][:,j].sum() for z in stages)])
    print(name,h,len(names),checked,wrong,round(sum(float(z['elapsed']) for z in stages),2))
if __name__=='__main__':
 with open(root/'coverage.csv','w') as fp:
    w=csv.writer(fp);w.writerow('model map arm success ever_covered covered_stages'.split())
    for name in ['3073','3074']:
        for h in door:validate(name,h,w)
