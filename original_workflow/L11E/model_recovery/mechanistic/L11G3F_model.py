import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
p=argparse.ArgumentParser();p.add_argument('--regional',required=True);p.add_argument('--screen',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
cs=['CG','CHG','CHH'];comps=['TE','genic_nonTE','intergenic_nonTE'];keys=['TE_ID','chrom','part','start','end']; cols=keys+[f'{g}_{c}_d5_{f}' for g in ['all']+comps for c in cs for f in ['common','wt_total','met1_total','wt_site_mean','loss_site_mean']]+[f'{g}_{c}_reference_sites' for g in ['all']+comps for c in cs]
r=pd.concat([pd.read_csv(Path(a.regional)/f'chr{i}.tsv.gz',sep='\t',usecols=cols) for i in range(1,6)],ignore_index=True);assert len(r)==218322 and not r.duplicated(keys).any()
s=pd.read_csv(a.screen,sep='\t');x=s.query('part=="body" and discovery_near==0').copy().set_index('TE_ID');assert len(x)==31133 and x.index.is_unique
b=r.query('part=="body"');assert len(b.merge(s.query('part=="body"'),on=keys))==31189
x['loglen']=np.log(x.end-x.start);x['position']=x.start/x.chrom.map({1:30427671,2:19698289,3:23459830,4:18585056,5:26975502});base=['loglen','position','ML_H3K27me3_WT','ML_H3K9me2_WT'];feat={};basal=[];ctrl=[];loss={c:[] for c in cs};local={c:[] for c in cs};reg=[]; stats=[]
for side in ['left','right']:
 q=s.query('part==@side').set_index('TE_ID')
 for mark in ['H3K27me3','H3K9me2']:
  k=side+'_'+mark;feat[k]=q['ML_'+mark+'_WT'].reindex(x.index);base.append(k)
for part,z in r.groupby('part'):
 z=z.set_index('TE_ID');assert z.index.is_unique
 for g in (['all'] if part=='body' else comps):
  for c in cs:
   pre=f'{g}_{c}';n=z[f'{pre}_d5_common'];ref=z[f'{pre}_reference_sites'];w=z[f'{pre}_d5_wt_site_mean'];l=z[f'{pre}_d5_loss_site_mean'];k=f'{part}_{pre}'
   for name,v in [('density',ref/(z.end-z.start)),('callable',n/ref.replace(0,np.nan)),('depth_wt',z[f'{pre}_d5_wt_total']/n.replace(0,np.nan)),('depth_met1',z[f'{pre}_d5_met1_total']/n.replace(0,np.nan))]:
    col=k+'_'+name;feat[col]=v.reindex(x.index);ctrl.append(col)
   col=k+'_basal';feat[col]=w.reindex(x.index);basal.append(col)
   col=k+'_loss';feat[col]=l.reindex(x.index);loss[c].append(col);(local[c] if part=='body' else reg).append(col)
   ok=(n>0)&w.notna()&l.notna();stats.append(dict(part=part,compartment=g,context=c,n=int(ok.sum()),median_WT=w[ok].median(),median_loss=l[ok].median(),r=w[ok].corr(l[ok])))
x=pd.concat([x,pd.DataFrame(feat,index=x.index)],axis=1); pd.DataFrame(stats).to_csv(out/'regional_summary.tsv',sep='\t',index=False)
# Baseline controls identical for all models; no duplicated basal/loss features in the null comparison.
c0=base+ctrl;c1=c0+basal;allloss=sum(loss.values(),[]);bodyloss=sum(local.values(),[])
models={'C0':c0,'C1':c1,'C2_CG':c1+loss['CG'],'C3_CHG':c1+loss['CHG'],'C4_CHH':c1+loss['CHH'],'C5_body':c1+bodyloss,'C6_all':c1+allloss,'C7_nonCG':c1+loss['CHG']+loss['CHH']}
for g in comps: models['C6_no_'+g]=c1+[k for k in allloss if k.startswith('body_') or ('_'+g+'_') not in k]
# Fit training-only transforms, residualize additional loss variables against their own matched basal feature in training folds to reduce duplicate-feature ridge effects.
from scipy.linalg import solve
rows=[];pred=[];y=x['ML_input_met1-3'].to_numpy();assert np.isfinite(y).all();names=list(dict.fromkeys(c1+allloss))
for ch in range(1,6):
 tr=x.chrom.to_numpy()!=ch;te=~tr; A=x.loc[tr,names].to_numpy(copy=True);B=x.loc[te,names].to_numpy(copy=True)
 for k in allloss:
  i=names.index(k);j=names.index(k[:-5]+'_basal');ok=np.isfinite(A[:,i])&np.isfinite(A[:,j]);v=A[ok,j];u=A[ok,i]; slope=np.cov(v,u,ddof=0)[0,1]/v.var() if len(v)>1 and v.var()>1e-15 else 0.;A[:,i]-=slope*A[:,j];B[:,i]-=slope*B[:,j]
 im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True);A=im.fit_transform(A);B=im.transform(B);nn=list(im.get_feature_names_out(names));sc=StandardScaler();A=sc.fit_transform(A);B=sc.transform(B); enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False);E=enc.fit_transform(x.loc[tr,['family_label']]);F=enc.transform(x.loc[te,['family_label']]);A=np.column_stack([A,E]);B=np.column_stack([B,F]);cat=list(range(len(nn),A.shape[1]));mu=A.mean(0);A-=mu;B-=mu;G=A.T@A;H=A.T@(y[tr]-y[tr].mean())
 for name,cl in models.items():
  wanted=set(cl);ix=[i for i,n in enumerate(nn) if n in wanted or (n.startswith('missingindicator_') and n[17:] in wanted)]+cat;M=G[np.ix_(ix,ix)].copy();M.flat[::len(ix)+1]+=100;q=B[:,ix]@solve(M,H[ix],assume_a='pos')+y[tr].mean();rows.append(dict(model=name,chrom=ch,n=int(te.sum()),R2=r2_score(y[te],q),rho=spearmanr(y[te],q).statistic));pred.append(pd.DataFrame(dict(model=name,chrom=ch,TE_ID=x.index[te],start=x.start[te].to_numpy(),observed=y[te],predicted=q)))
 print('chromosome',ch,flush=True)
f=pd.DataFrame(rows);f.to_csv(out/'folds.tsv',sep='\t',index=False);f.groupby('model')[['R2','rho']].mean().to_csv(out/'summary.tsv',sep='\t');pd.concat(pred).to_csv(out/'oof.tsv.gz',sep='\t',index=False);print(f.groupby('model').R2.mean().to_string());print('PASS')
