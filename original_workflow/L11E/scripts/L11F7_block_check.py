import numpy as np,pandas as pd
from pathlib import Path
p=Path('/mnt/data'); x=pd.read_csv(p/'L11F6/oof.tsv.gz',sep='\t'); b=pd.read_csv(p/'L11D_TE_family_signals.tsv',sep='\t',usecols=['TE_ID','chrom','part','start','end']).query('part=="body"'); x=x[x.model.isin(['N4','N5'])]; w=x.pivot(index=['chrom','tissue','TE_ID','observed'],columns='model',values='predicted').reset_index().merge(b[['TE_ID','chrom','start','end']],on=['TE_ID','chrom'],validate='many_to_one'); assert len(w)==31133*3
rng=np.random.default_rng(20261216); rows=[]
for t in ['ML','YS','ML_to_YS']:
 a=w[w.tissue==t].copy(); a['gain']=(a.observed-a.N4)**2-(a.observed-a.N5)**2; a['y2']=a.observed**2
 for size in [100000,500000,1000000]:
  boot=[]; obs=[]; counts=[]
  for c,d in a.groupby('chrom'):
   d=d.copy();d['block']=((d.start+d.end)//2)//size; z=d.groupby('block').agg(n=('gain','size'),g=('gain','sum'),y=('observed','sum'),y2=('y2','sum')).to_numpy(); counts.append(len(z)); v=z.sum(axis=0);obs.append(v[1]/(v[3]-v[2]**2/v[0])); sample=z[rng.integers(0,len(z),size=(5000,len(z)))].sum(axis=1);boot.append(sample[:,1]/(sample[:,3]-sample[:,2]**2/sample[:,0]))
  q=np.quantile(np.mean(boot,axis=0),[.025,.975]);rows.append([t,size,sum(counts),np.mean(obs),*q])
r=pd.DataFrame(rows,columns=['tissue','block_bp','blocks','mean_delta_R2','lower_95','upper_95']);r.to_csv(p/'L11F7_block_check.tsv',sep='\t',index=False);print(r.to_string(index=False))
