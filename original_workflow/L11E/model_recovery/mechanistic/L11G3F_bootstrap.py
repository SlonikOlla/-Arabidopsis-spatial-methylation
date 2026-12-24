import sys
from pathlib import Path
import pandas as pd,numpy as np
p=Path(sys.argv[1]);o=pd.read_csv(p/'oof.tsv.gz',sep='\t');base=o.query('model=="C1"').set_index('TE_ID');rng=np.random.default_rng(20261218);rows=[]
for name in ['C2_CG','C3_CHG','C4_CHH','C5_body','C6_all','C7_nonCG']:
 q=o.query('model==@name').set_index('TE_ID').reindex(base.index);assert np.allclose(q.observed,base.observed)
 for size in [100000,500000,1000000]:
  z=base[['chrom','start','observed']].copy();z['block']=z.start//size;z['n']=1;z['y2']=z.observed**2;z['e0']=(z.observed-base.predicted)**2;z['e1']=(z.observed-q.predicted)**2
  b=z.groupby(['chrom','block'])[['n','observed','y2','e0','e1']].sum();vals=[]; point=[]
  for c,t in b.groupby(level=0):
   a=t.to_numpy();tot=a.sum(0);point.append((tot[3]-tot[4])/(tot[2]-tot[1]**2/tot[0]));s=a[rng.integers(len(a),size=(5000,len(a)))].sum(1);vals.append((s[:,3]-s[:,4])/(s[:,2]-s[:,1]**2/s[:,0]))
  v=np.mean(vals,axis=0);rows.append(dict(model=name,block_bp=size,delta=np.mean(point),lo=np.quantile(v,.025),hi=np.quantile(v,.975)))
pd.DataFrame(rows).to_csv(p/'bootstrap.tsv',sep='\t',index=False);print(pd.DataFrame(rows).to_string(index=False))
