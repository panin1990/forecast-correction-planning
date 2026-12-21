import fresh as fr
import sys
import torch
from pathlib import Path
out=Path('mechanism')
@torch.inference_mode()
def run(n):
    # Same loop, no switches, four correction components under both metrics.
    fr.labels=list('ABCDEFGH');fr.out=out/'factor';fr.out.mkdir(exist_ok=True)
    original=fr.scores
    def expanded(p,g,f):
        raw=p-g[:,None];y=(p-f['u'])@f['w']+f['v']-g[:,None];delta=(y-raw).mean(1,keepdim=True)
        return torch.cat([original(p,g,f),torch.stack([(u*u).sum(2) for u in (raw+delta,y-delta)],1)],1)
    fr.scores=expanded;fr.run(n)
if __name__=='__main__':run(sys.argv[1])
