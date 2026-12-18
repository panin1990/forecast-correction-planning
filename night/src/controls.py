from table import *
z=np.load(runs/'ablate/s5.npz');byname=dict(zip(z['names'],z['hit'].T.astype(float)))
with open(runs/'controls.csv','w') as out:
 w=csv.writer(out);w.writerow('left right mean lo hi'.split())
 for k in [4,8,16,32,64]:
    for a in ['rand','rest']:
        l='slow%d_SFA'%k;r=a+str(k)+'_SFA';w.writerow([l,r,*interval(byname[l]-byname[r])])
 for a in ['mean','setmean','contrast','both','shuffle','linear','procrustes','slow4']:
    l='affine_SFA';r=a+'_SFA';w.writerow([l,r,*interval(byname[l]-byname[r])])
