from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]
D=R/'source_data'; E=R/'results/L12E1_spatial_specificity'
o=pd.read_csv(E/'oof.tsv.gz',sep='\t'); b=pd.read_csv(E/'TE_biological_features.tsv.gz',sep='\t')
assert len(b)==31189 and b.TE_ID.is_unique
assert len(o)==31189*8 and not o.duplicated(['TE_ID','tissue','model']).any()
assert np.isfinite(o[['observed','predicted']]).all().all()
assert set(o.TE_ID)==set(b.TE_ID)
rows=[]
for (t,m,c),q in o.groupby(['tissue','model','chrom']):
 y=q.observed.to_numpy(); p=q.predicted.to_numpy(); rows.append((t,m,c,1-((y-p)**2).sum()/((y-y.mean())**2).sum()))
f=pd.DataFrame(rows,columns=['tissue','model','chrom','R2']); assert len(f)==40
s=f.groupby(['tissue','model']).R2.mean().rename('actual').reset_index()
a=s.merge(pd.read_csv(E/'summary.tsv',sep='\t'),on=['tissue','model'],validate='one_to_one'); assert len(a)==8
np.testing.assert_allclose(a.actual,a.mean_chromosome_R2,atol=1e-10,rtol=0)
old=pd.read_csv(D/'01_primary_chromatin/folds.tsv',sep='\t'); old=old[(old.target=='difference')&old.model.isin(['P1','P2'])]
q=f[f.model.isin(['P1','P2'])].merge(old,on=['tissue','model','chrom'],suffixes=('_new','_old'),validate='one_to_one'); assert len(q)==20
np.testing.assert_allclose(q.R2_new,q.R2_old,atol=1e-10,rtol=0)
inc=pd.read_csv(E/'increments.tsv',sep='\t'); score=s.set_index(['tissue','model']).actual
for row in inc.itertuples():
 assert abs(score[row.tissue,row.full_model]-score[row.tissue,row.reduced_model]-row.delta_R2)<1e-10
boot=pd.read_csv(E/'bootstrap.tsv',sep='\t'); z=boot.merge(inc,on=['tissue','comparison'],suffixes=('_boot','_point'),validate='many_to_one'); assert len(z)==30
np.testing.assert_allclose(z.delta_R2_boot,z.delta_R2_point,rtol=0,atol=1e-10)
print(a[['tissue','model','actual']].to_string(index=False)); print('PASS: 31,189 TEs, 249,512 predictions, 40 fold scores, 20 original fold matches, 10 incremental comparisons, 30 bootstrap point estimates.')
