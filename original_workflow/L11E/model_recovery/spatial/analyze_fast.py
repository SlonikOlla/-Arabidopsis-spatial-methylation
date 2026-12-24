import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score,mean_squared_error
from scipy.stats import spearmanr
p=argparse.ArgumentParser();p.add_argument('--screen',required=True);p.add_argument('--distance',required=True);p.add_argument('--out',required=True);args=p.parse_args();out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
s=pd.read_csv(args.screen,sep='\t'); cs=['CG','CHG','CHH']; fields=['callable_fraction','mean_depth','callable_sites']; keys=['TE_ID','chrom','part','start','end']; cols=keys+[f'{c}_reference_sites' for c in cs]+[f'{c}_d5_{f}' for c in cs for f in fields+['weighted']]; w=pd.read_csv(args.distance,sep='\t',usecols=cols); assert len(w)==343074 and not w.duplicated(['TE_ID','part']).any(); assert w.TE_ID.nunique()==31189
x=s.query("part=='body' and discovery_near==0").merge(w.query("part=='body'"),on=keys,validate='one_to_one');assert len(x)==31133
x['loglen']=np.log(x.TE_end-x.TE_start); x['position']=x.TE_start/x.chrom.map({1:30427671,2:19698289,3:23459830,4:18585056,5:26975502}); base=['loglen','position'];hist=base+['ML_H3K27me3_WT','ML_H3K9me2_WT']; bm=[];bc=[]
for c in cs:
 bm.append(f'{c}_d5_weighted');bc += [f'{c}_d5_{f}' for f in fields];x[f'{c}_density']=x[f'{c}_reference_sites']/(x.end-x.start);bc.append(f'{c}_density')
bands=['0_250','250_500','500_1000','1000_2000','2000_5000']; print(w.part.value_counts().to_string(),flush=True)
feat={}; fm={};fc={}
for band in bands:
 fm[band]=[];fc[band]=[]
 for side in ['left','right']:
  part=side+'_'+band; a=w.query('part==@part').set_index('TE_ID'); assert len(a)>31000
  for c in cs:
   for f in fields+['weighted','density']:
    name=f'{part}_{c}_{f}'; v=a[f'{c}_reference_sites']/(a.end-a.start) if f=='density' else a[f'{c}_d5_{f}'];feat[name]=x.TE_ID.map(v);(fm if f=='weighted' else fc)[band].append(name)
for ch in range(1,6):
 a=s.query("part=='body' and chrom==@ch").sort_values('start'); unions=[]
 for l,r in zip(a.start,a.end):
  if unions and l<=unions[-1][1]:unions[-1][1]=max(r,unions[-1][1])
  else:unions.append([l,r])
 l,r=np.array(unions).T; cum=np.r_[0,np.cumsum(r-l)]
 def covered(z):
  i=np.searchsorted(r,z,side='right');return cum[i]+np.where(i<len(l),np.maximum(0,z-l[np.minimum(i,len(l)-1)]),0)
 mask=x.chrom==ch
 for band in bands:
  for side in ['left','right']:
   part=side+'_'+band;a=w.query('chrom==@ch and part==@part').set_index('TE_ID');v=pd.Series((covered(a.end.to_numpy())-covered(a.start.to_numpy()))/(a.end-a.start).to_numpy(),index=a.index); name=part+'_TE_fraction'
   if name not in feat:feat[name]=pd.Series(np.nan,index=x.index)
   feat[name].loc[mask]=x.loc[mask,'TE_ID'].map(v).to_numpy()
x=pd.concat([x,pd.DataFrame(feat,index=x.index)],axis=1); body=hist+bc+bm; allm=sum(fm.values(),[]);allc=sum(fc.values(),[]); neigh=[c for c in feat if c.endswith('_TE_fraction')]; models={'M0':base,'M3':hist,'M5C':body,'all_coverage':body+allc,'all_methylation':body+allc+allm,'neighborhood_control':body+allc+neigh,'neighborhood_full':body+allc+neigh+allm}
for i,b in enumerate(bands):
 models['band_control_'+b]=body+fc[b];models['band_meth_'+b]=body+fc[b]+fm[b]; models['cumulative_control_'+b]=body+sum([fc[t] for t in bands[:i+1]],[]);models['cumulative_meth_'+b]=models['cumulative_control_'+b]+sum([fm[t] for t in bands[:i+1]],[])
for c in cs:
 models['only_'+c]=body+allc+[v for v in allm if '_'+c+'_' in v];models['omit_'+c]=body+allc+[v for v in allm if '_'+c+'_' not in v]
rows=[];pred=[]
# One shared training-only preprocessing per chromosome; columnwise transforms
# are identical to fitting each model separately. Reuse centered Gram matrices.
from scipy.linalg import solve
allcols=list(dict.fromkeys(sum(models.values(),[])))
for ch in range(1,6):
 a=x.chrom!=ch;b=~a
 im=SimpleImputer(strategy='median',add_indicator=True); A=im.fit_transform(x.loc[a,allcols]);B=im.transform(x.loc[b,allcols]);sc=StandardScaler();A=sc.fit_transform(A);B=sc.transform(B)
 names=list(im.get_feature_names_out(allcols)); enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False); C=enc.fit_transform(x.loc[a,['family_label']]);D=enc.transform(x.loc[b,['family_label']]); A=np.column_stack([A,C]);B=np.column_stack([B,D]); catidx=list(range(len(names),A.shape[1])); mu=A.mean(axis=0);A-=mu;B-=mu
 Y=np.column_stack([(x[f'{t}_input_met1-3']-x[f'{t}_input_ddcc'])[a] for t in ['ML','YS']]);ym=Y.mean(axis=0); G=A.T@A; H=A.T@(Y-ym)
 zml=(x['ML_input_met1-3']-x['ML_input_ddcc'])[b];zys=(x['YS_input_met1-3']-x['YS_input_ddcc'])[b]
 for name,cols in models.items():
  wanted=set(cols); idx=[i for i,n in enumerate(names) if n in wanted or (n.startswith('missingindicator_') and n[len('missingindicator_'):] in wanted)]+catidx; mat=G[np.ix_(idx,idx)].copy();mat.flat[::len(idx)+1]+=100; coef=solve(mat,H[idx],assume_a='pos'); q=B[:,idx]@coef+ym
  for target,z,j in [('ML',zml,0),('YS',zys,1),('ML_to_YS',zys,0)]:
   v=q[:,j];rows.append(dict(model=name,chrom=ch,tissue=target,n=len(z),R2=r2_score(z,v),RMSE=mean_squared_error(z,v)**.5,rho=spearmanr(z,v).statistic))
   if name in ['M0','M3','M5C','all_coverage','all_methylation','neighborhood_control','neighborhood_full']:pred.append(pd.DataFrame(dict(model=name,chrom=ch,tissue=target,TE_ID=x.loc[b,'TE_ID'],observed=z,predicted=v)))
 print('chromosome',ch,flush=True);pd.DataFrame(rows).to_csv(out/'folds_fast.tsv',sep='\t',index=False)
pd.concat(pred).to_csv(out/'oof.tsv.gz',sep='\t',index=False);pd.DataFrame(rows).groupby(['model','tissue'])[['R2','RMSE','rho']].mean().to_csv(out/'summary.tsv',sep='\t');print('PASS',flush=True)
