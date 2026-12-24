#!/usr/bin/env python3
"""Local-only TAIR10 fixed-bin profiling; no downloads. Run from project root."""
from pathlib import Path
import csv, math
import numpy as np
import pandas as pd
import pyBigWig
P=Path('L11D'); O=Path('L11E'); O.mkdir(exist_ok=True)
S={'1':30427671,'2':19698289,'3':23459830,'4':18585056,'5':26975502}
B=100; PAD=2000; PC=.1
x=pd.read_csv(O/'L11D_TE_candidates.tsv',sep='\t',dtype={'chrom':str})
x=x[x.discovery_near==0].sort_values(['chrom','start','end'])
assert len(x)==120
clusters=[]
for r in x.itertuples():
    c=r.chrom.lower().removeprefix('chr'); s=int(r.start); e=int(r.end)
    assert 0<=s<e<=S[c]
    if clusters and clusters[-1]['chrom']==c and s<=clusters[-1]['end']+2000:
        q=clusters[-1]; q['end']=max(q['end'],e); q['members'].append((s,e)); q['directions'].add(r.direction); q['TEs'].add(r.TE_ID)
    else: clusters.append(dict(chrom=c,start=s,end=e,members=[(s,e)],directions={r.direction},TEs={r.TE_ID}))
assert len(clusters)==60 and all(len(q['directions'])==1 for q in clusters)
rows=[]; meta=[]
for i,q in enumerate(clusters,1):
    c,s,e=q['chrom'],q['start'],q['end']; cid=f'R{i:03d}'; direction=next(iter(q['directions']))
    meta.append(dict(cluster=cid,chrom=c,start=s,end=e,direction=direction,member_intervals=len(q['members']),TE_ids=';'.join(sorted(q['TEs']))))
    # anchor to chromosome-wide 100bp grid; same coordinates for every track
    lo=max(0,(s-PAD)//B*B); hi=min(S[c],math.ceil((e+PAD)/B)*B)
    for a in range(lo,hi,B):
        z=min(a+B,hi); overlaps=sorted((max(a,j),min(z,k)) for j,k in q['members'] if j<z and k>a)
        covered=0; last=a
        for j,k in overlaps:
            covered+=max(0,k-max(j,last));last=max(last,k)
        rows.append(dict(cluster=cid,chrom=c,start=a,end=z,direction=direction,core_fraction=covered/(z-a),zone='core' if covered else ('left' if z<=s else 'right' if a>=e else 'internal_gap')))
df=pd.DataFrame(rows); m=pd.DataFrame(meta)
m.to_csv(O/'L11E_clusters.tsv',sep='\t',index=False)
manifest=pd.read_csv(P/'cross_tissue_manifest.tsv',sep='\t'); assert len(manifest)==42
ref=pd.read_csv(P/'L11D_reference_bins.tsv',sep='\t')
for r in manifest.itertuples():
    key=f'{r.tissue}_{r.genotype}_{r.mark}_r{r.replicate}'; path=P/'tracks'/r.file
    means=[]; covs=[]
    with pyBigWig.open(str(path)) as bw:
        names=bw.chroms(); mapping={c:next(k for k in (c,'Chr'+c,'chr'+c) if names.get(k)==n) for c,n in S.items()}
        for v in df.itertuples():
            c=mapping[v.chrom]; a=bw.stats(c,v.start,v.end,type='mean',exact=True)[0]; b=bw.stats(c,v.start,v.end,type='coverage',exact=True)[0]
            means.append(np.nan if a is None else a);covs.append(0 if b is None else b)
    df[key]=means;df[key+'_coverage']=covs
    print('OK',key,flush=True)
df.to_csv(O/'L11E_profile_signals.tsv.gz',sep='\t',index=False,compression='gzip')
# fixed candidate directions; same prior normalization and fold change rules.
for pc in (.05,.1,.2):
    flags=[]
    for t in ('ML','YS'):
        for mode in ('raw','input','centered_raw','centered_input'):
            vals={}
            for g in ('Col-0','ddcc','met1-3'):
                cols=[f'{t}_{g}_H3K27me3_r{r}' for r in (1,2)]; ins=[f'{t}_{g}_INPUT_r{r}' for r in (1,2)]
                a=np.log2(df[cols].to_numpy()+pc); z=np.log2(ref[cols].to_numpy()+pc)
                ok=(df[[k+'_coverage' for k in cols]].to_numpy()>=.95)
                if 'input' in mode:
                    a-=np.log2(df[ins].to_numpy()+pc);z-=np.log2(ref[ins].to_numpy()+pc);ok &= df[[k+'_coverage' for k in ins]].to_numpy()>=.95
                if mode.startswith('centered'):a-=np.nanmedian(z,axis=0)
                a[~ok]=np.nan;vals[g]=a
            d=vals['ddcc'][:,:,None]-vals['Col-0'][:,None,:]; h=vals['met1-3'][:,:,None]-vals['Col-0'][:,None,:]
            sign=np.where(df.direction.eq('dd_gain_met_loss'),1,-1)
            ds=d*sign[:,None,None]; hs=-h*sign[:,None,None]
            good=(ds.min((1,2))>0)&(hs.min((1,2))>0)&(ds.mean((1,2))>=np.log2(1.5))&(hs.mean((1,2))>=np.log2(1.5))
            flags.append(good)
            if pc==PC:
                df[f'{t}_{mode}_ddcc_logFC']=d.mean((1,2));df[f'{t}_{mode}_met1_logFC']=h.mean((1,2));df[f'{t}_{mode}_pass']=good
    df[f'pass_pc{pc}']=np.logical_and.reduce(flags)
df['pass_all_pc']=df[[f'pass_pc{pc}' for pc in (.05,.1,.2)]].all(axis=1)
keep=['cluster','chrom','start','end','direction','core_fraction','zone']+[c for c in df if c.endswith('_logFC') or c.endswith('_pass') or c.startswith('pass_')]
df[keep].to_csv(O/'L11E_profile_effects.tsv.gz',sep='\t',index=False,compression='gzip')
summary=[]
for cid,v in df.groupby('cluster',sort=False):
    good=v.pass_all_pc.to_numpy();core=v.core_fraction.to_numpy()>0
    run=longest=0
    for j in good:run=run+1 if j else 0;longest=max(longest,run)
    summary.append(dict(cluster=cid,bins=len(v),core_bins=int(core.sum()),passing_core_bins=int((good&core).sum()),passing_noncore_bins=int((good&~core).sum()),longest_passing_run_bins=longest,passing_core_fraction=float(good[core].mean())))
a=pd.DataFrame(summary);m.merge(a,on='cluster').to_csv(O/'L11E_profile_summary.tsv',sep='\t',index=False)
print('Clusters',len(m),'bins',len(df),'clusters with passing core bin',int((a.passing_core_bins>0).sum()),flush=True)
print('NOTE: profile bins overlap between some clusters; do not count as independent. Screening, not statistical significance.')
