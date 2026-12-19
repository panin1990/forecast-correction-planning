from maps import *
import csv
from statistics import NormalDist
if __name__=='__main__':
 z=NormalDist().inv_cdf(1-.05/12)
 for q in [.05,.1,.2,.3]:print(q,NormalDist().cdf(.05*np.sqrt(600/q)-z))
 with open(root/'tasks.csv','w') as fp:
    w=csv.writer(fp);w.writerow('map id x y gx gy distance detour side goal_side feasible_steps'.split());allxy=[]
    for h in door:
        xy=tasks(h);allxy.extend(xy.reshape(600,4));a,b=xy.transpose(1,0,2);d,v=measure(h,a,b);n=route(h,xy);side=lambda x:np.where(x[:,0]<=100,'left',np.where(x[:,0]>=124,'right','channel'));s=side(a);t=side(b)
        for i in range(600):w.writerow([h,i,*a[i],*b[i],d[i],int(not v[i]),s[i],t[i],n[i]])
        print(h,np.round([d.mean(),d.std(),d.min(),d.max()],2),sum(~v),np.unique(s,return_counts=True),n.max(),np.histogram(d,[175,200,225,250])[0])
 assert len(np.unique(allxy,axis=0))==1800
