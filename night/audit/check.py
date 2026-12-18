from geo_check import geodesic
from trial import *
with open('night/audit/geodesic.csv','w') as out:
 w=csv.writer(out);w.writerow('name mismatches over_max out_of_band I_original I_exact_subset'.split())
 for name in ['3073','3074','3072','lewm','distance']:
    z=np.load(runs/name/'s5.npz');a,b=z['xy'].astype(float).transpose(1,0,2);d=geodesic(a,b);delta=geo(a,b)-d;ok=(d>=175)&(d<250) if name!='distance' else d//25==1+np.arange(900)//100;v=contrast(z['hit'])['interaction'];w.writerow([name,(abs(delta)>1e-6).sum(),delta.max(),(~ok).sum(),v.mean(),v[ok].mean()])
