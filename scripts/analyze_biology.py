import pandas as pd,numpy as np, matplotlib.pyplot as plt, tarfile, pathlib,sys
from scipy.stats import spearmanr
from matplotlib.colors import TwoSlopeNorm
root=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]); out.mkdir(exist_ok=True,parents=True)
x=pd.read_csv(root/'TE_biological_features.tsv.gz',sep='\t'); o=pd.read_csv(root/'oof.tsv.gz',sep='\t'); assert x.TE_ID.is_unique and len(x)==31189; assert not o.duplicated(['TE_ID','tissue','model']).any(); assert len(o)==31189*8; assert np.isfinite(o[['observed','predicted']]).all().all()
y=o[o.tissue=='ML']; m=y[['TE_ID','chrom','start','observed']].drop_duplicates(); assert len(m)==len(x); z=x.merge(m,on=['TE_ID','chrom','start'],validate='one_to_one').merge(y.pivot(index='TE_ID',columns='model',values='predicted'),on='TE_ID',validate='one_to_one'); assert len(z)==31189
z['length']=z.end-z.start; assert (z.length>0).all(); z['gain_total']=(z.observed-z.P1)**2-(z.observed-z.P2)**2; z['gain_distance']=(z.observed-z.Pavg)**2-(z.observed-z.P2)**2; z['gain_average']=(z.observed-z.P1)**2-(z.observed-z.Pavg)**2
# Occupied blocks, common resampling across groups; descriptive subgroup comparisons, not multiplicity-adjusted.
blocks=z[['chrom','start']].assign(block=z.start//500000)[['chrom','block']]; keys=blocks.drop_duplicates().sort_values(['chrom','block']).reset_index(drop=True); keys['idx']=np.arange(len(keys)); ix=blocks.merge(keys,on=['chrom','block'],how='left',sort=False).idx.to_numpy(); rng=np.random.default_rng(20261222); W=np.zeros((5000,len(keys)),np.int16)
for ch in range(1,6):
 ids=keys.loc[keys.chrom==ch,'idx'].to_numpy(); W[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=5000)
def sums(v):return np.bincount(ix,weights=v,minlength=len(keys))
def boot(k,v):
 n=W@sums(k.astype(float)); a=W@sums(np.where(k,v,0.)); vals=np.divide(a,n,out=np.full(len(n),np.nan),where=n>0);return np.nanquantile(vals,[.025,.975])
# fixed bins, missing separate, family >=500, length quartiles computed from full population.
def bins(v):return pd.cut(v,[-1e-9,.25,.5,.75,1.000001],labels=['0–25%','25–50%','50–75%','75–100%'],include_lowest=True).astype(object).fillna('Missing')
z['body_CG']=bins(z.CG_d5_weighted); z['flank_CG']=bins(z.flank_all_CG_weighted);z['length_group']=pd.qcut(z.length,4,duplicates='drop').astype(str);z['K27_group']=pd.qcut(z.ML_H3K27me3_WT,4,duplicates='drop').astype(str);z['K9_group']=pd.qcut(z.ML_H3K9me2_WT,4,duplicates='drop').astype(str);z['position_group']=pd.cut(z.position,[0,.2,.4,.6,.8,1],include_lowest=True,labels=['0–20%','20–40%','40–60%','60–80%','80–100%']).astype(str)
counts=z.family_label.value_counts(); z['family_group']=z.family_label.where(z.family_label.map(counts)>=500,'Other families'); rows=[]
for feature in ['body_CG','flank_CG','length_group','K27_group','K9_group','position_group','family_group']:
 for label,q in z.groupby(feature,sort=False):
  k=(z[feature]==label).to_numpy(); row={'feature':feature,'group':label,'n':len(q),'blocks':len(np.unique(ix[k])),'mean_observed':q.observed.mean(),'median_observed':q.observed.median()}
  for g in ['total','average','distance']:
   v=z['gain_'+g].to_numpy();lo,hi=boot(k,v); row.update({g+'_mean_gain':v[k].mean(),g+'_CI_low':lo,g+'_CI_high':hi,g+'_SSE_gain':v[k].sum(),g+'_fraction_improved':(v[k]>0).mean()})
  rows.append(row)
s=pd.DataFrame(rows);s.to_csv(out/'subgroup_error_gain.tsv',sep='\t',index=False)
# direction: body and flank methylation fixed quartile-width categories, complete case. bootstrap means of observed response and P1 residual (observed minus baseline prediction).
z['baseline_residual']=z.observed-z.P1; rows=[]
for b in ['0–25%','25–50%','50–75%','75–100%']:
 for f in ['0–25%','25–50%','50–75%','75–100%']:
  k=((z.body_CG==b)&(z.flank_CG==f)).to_numpy();q=z[k]; row={'body_CG':b,'flank_CG':f,'n':len(q),'blocks':len(np.unique(ix[k]))}
  for col in ['observed','baseline_residual','gain_total','gain_distance']:
   v=z[col].to_numpy();lo,hi=boot(k,v);row.update({col+'_mean':v[k].mean(),col+'_low':lo,col+'_high':hi})
  rows.append(row)
d=pd.DataFrame(rows);d.to_csv(out/'CG_stratified_response.tsv',sep='\t',index=False)
# descriptive paired high vs low flank within body strata, common spatial draws
rows=[]
for b in ['0–25%','25–50%','50–75%','75–100%']:
 a=((z.body_CG==b)&(z.flank_CG=='0–25%')).to_numpy();h=((z.body_CG==b)&(z.flank_CG=='75–100%')).to_numpy();row={'body_CG':b,'n_low':a.sum(),'n_high':h.sum()}
 for col in ['observed','baseline_residual']:
  v=z[col].to_numpy(); na=W@sums(a);nh=W@sums(h); vv=(W@sums(np.where(h,v,0)))/nh-(W@sums(np.where(a,v,0)))/na; lo,hi=np.quantile(vv,[.025,.975]);row.update({col+'_high_minus_low':v[h].mean()-v[a].mean(),col+'_low':lo,col+'_high':hi})
 rows.append(row)
pd.DataFrame(rows).to_csv(out/'CG_high_low_contrasts.tsv',sep='\t',index=False)
print('complete pairs',((z.body_CG!='Missing')&(z.flank_CG!='Missing')).sum());print('overall mean gains',z[['gain_total','gain_average','gain_distance']].mean());print(s[['feature','group','n','total_mean_gain','total_CI_low','total_CI_high','distance_mean_gain']].to_string(index=False));print(d[['body_CG','flank_CG','n','observed_mean','baseline_residual_mean']].to_string(index=False));print(pd.DataFrame(rows).to_string(index=False))
# plot figure with equal panels; descriptive point estimates and block intervals.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'}); fig,axs=plt.subplots(2,2,figsize=(11,8.2),layout='constrained')
labels=['0–25%','25–50%','50–75%','75–100%']; colors=['#4575b4','#66a182','#d69a47','#7a5195']
for ax,col,title in [(axs[0,0],'observed','Observed differential enrichment'),(axs[0,1],'baseline_residual','Residual after body-based prediction')]:
 for b,c in zip(labels,colors):
  q=d[d.body_CG==b].set_index('flank_CG').loc[labels]; yy=q[col+'_mean'].to_numpy(); ax.errorbar(np.arange(4),yy,yerr=[yy-q[col+'_low'],q[col+'_high']-yy],marker='o',capsize=3,label=b,color=c)
 ax.axhline(0,color='0.6',lw=.8);ax.set_xticks(range(4),labels);ax.set_xlabel('Surrounding CG methylation');ax.set_ylabel('H3K27me3 difference (log₂ units)');ax.set_title(title)
axs[0,0].legend(title='TE-body CG',frameon=False,fontsize=8,ncol=2)
for ax,feature,title in [(axs[1,0],'body_CG','Prediction gain by TE-body CG'),(axs[1,1],'flank_CG','Prediction gain by surrounding CG')]:
 q=s[s.feature==feature].set_index('group').reindex(labels+['Missing']); ii=np.arange(len(q));
 for offset,g,label,c in [(-.12,'total','P2 vs P1','#258D8D'),(.12,'distance','P2 vs Pavg','#7A5195')]:
  v=q[g+'_mean_gain'].to_numpy(); ax.errorbar(ii+offset,v,yerr=[v-q[g+'_CI_low'],q[g+'_CI_high']-v],fmt='o',capsize=3,color=c,label=label)
 ax.axhline(0,color='0.6',lw=.8);ax.set_xticks(ii,labels+['Missing'],rotation=20);ax.set_ylabel('Mean squared-error reduction');ax.set_title(title);ax.legend(frameon=False,fontsize=8)
for ax,letter in zip(axs.flat,'ABCD'):ax.text(-.12,1.04,letter,transform=ax.transAxes,fontweight='bold',fontsize=14)
for fmt in ['png','pdf','svg']:fig.savefig(out/f'Figure_biological_interpretation.{fmt}',dpi=600)
