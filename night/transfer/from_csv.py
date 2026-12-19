"""Rebuild primary statistics using only delivered episode CSVs, numpy and scipy."""
import csv,tempfile
import numpy as np
from pathlib import Path
from stats_transfer import main
root=Path(__file__).parent
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    for f in root.glob('paired*.csv'):
        with f.open() as fp:
            reader=csv.reader(fp);names=next(reader)[1:];a=np.array(list(reader),int)
        assert np.array_equal(a[:,0],np.arange(600)) and np.isin(a[:,1:],[0,1]).all()
        np.savez(p/(f.stem[6:]+'_5.npz'),names=names,hit=a[:,1:].astype(bool))
    main(p,p)
    for k in ['contrasts.csv','power.csv','random.csv']:
        assert (root/k).read_text()==(p/k).read_text(),k
    print('All three statistics tables reproduced.')
