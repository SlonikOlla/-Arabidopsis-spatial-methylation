#!/usr/bin/env python3
"""Compare complete Bismark CX reports in lockstep; fail on reference mismatch.
Run from Predictive_Epigenetics. Store compact matched nuclear count arrays for later spatial/dyad aggregation.
"""
import argparse, csv, itertools, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

COLS=['chrom','pos','strand','m','u','context','tri']
DTYPES={'chrom':str,'pos':'int32','strand':str,'m':'int64','u':'int64','context':str,'tri':str}
CHROMS=['1','2','3','4','5','Mt','Pt']
CONTEXTS=['CG','CHG','CHH']
DEPTHS=[1,3,5,10]
FIELDS=['ref','wt_callable','met1_callable','common','wt_m','wt_total','met1_m','met1_total','sum_wt','sum_met1','sum_loss','sum_wt2','sum_loss2','sum_wt_loss']

def chunks(path,n):
    return pd.read_csv(path,sep='\t',header=None,names=COLS,dtype=DTYPES,chunksize=n,keep_default_na=False)

def main():
    p=argparse.ArgumentParser()
    base=Path('L11E/WGBS/processed')
    p.add_argument('--wt',type=Path,default=base/'SRR15859981_Q30.deduplicated.CX_report.txt.gz')
    p.add_argument('--met1',type=Path,default=base/'SRR15859983_Q30.deduplicated.CX_report.txt.gz')
    p.add_argument('--out',type=Path,default=base/'L11G3A_common_callable')
    p.add_argument('--chunk',type=int,default=500000)
    p.add_argument('--fixture',action='store_true',help='Allow partial reference only for synthetic tests')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    stats={}; seen=set(); index=[]; total_rows=0; last_chrom=None; last_pos=0
    for i,(w,m) in enumerate(itertools.zip_longest(chunks(a.wt,a.chunk),chunks(a.met1,a.chunk))):
        if w is None or m is None or len(w)!=len(m): raise ValueError('Report row counts differ')
        for key in ['chrom','pos','strand','context','tri']:
            if not np.array_equal(w[key].to_numpy(),m[key].to_numpy()):
                raise ValueError(f'Reference mismatch chunk {i}, key {key}; do not join by row order without resolving')
        if not w.chrom.isin(CHROMS).all() or not w.context.isin(CONTEXTS).all() or not w.strand.isin(['+','-']).all():
            raise ValueError('Unexpected chromosome, context or strand')
        if (w.pos<1).any() or (w[['m','u']]<0).any().any() or (m[['m','u']]<0).any().any(): raise ValueError('Invalid counts or coordinates')
        for chrom, ix in w.groupby('chrom',sort=False).indices.items():
            ix=np.asarray(ix); seen.add(chrom)
            pos=w.pos.to_numpy()[ix]
            if np.any(np.diff(pos)<=0): raise ValueError(f'Non-increasing positions in {chrom}, chunk {i}')
            if chrom==last_chrom and pos[0]<=last_pos: raise ValueError('Duplicate or unordered boundary position')
            if chrom!=last_chrom and any(r['chrom']==chrom for r in index): raise ValueError('Chromosome appears in noncontiguous blocks')
            last_chrom=chrom; last_pos=int(pos[-1])
            ctx=w.context.to_numpy()[ix]; strand=w.strand.to_numpy()[ix]
            wm=w.m.to_numpy()[ix]; wu=w.u.to_numpy()[ix]; mm=m.m.to_numpy()[ix]; mu=m.u.to_numpy()[ix]
            wd=wm+wu; md=mm+mu
            for c in CONTEXTS:
                cm=ctx==c
                for d in DEPTHS:
                    wc=cm & (wd>=d); mc=cm & (md>=d); both=wc&mc
                    x=wm[both]/wd[both]; y=mm[both]/md[both]; z=x-y
                    v=np.array([cm.sum(),wc.sum(),mc.sum(),both.sum(),wm[both].sum(),wd[both].sum(),mm[both].sum(),md[both].sum(),x.sum(),y.sum(),z.sum(),np.dot(x,x),np.dot(z,z),np.dot(x,z)],dtype=np.float64)
                    k=(chrom,c,d); stats[k]=stats.get(k,np.zeros(len(FIELDS)))+v
            # Store all reference rows, including zero coverage, for independent dyad pooling later.
            if chrom in CHROMS[:5]:
                name=f'{chrom}_{i:04d}.npz'
                np.savez_compressed(a.out/name,pos=pos,strand=(strand=='-').astype('uint8'),context=pd.Categorical(ctx,categories=CONTEXTS).codes.astype('uint8'),wt_m=wm,wt_u=wu,met1_m=mm,met1_u=mu)
                index.append({'chrom':chrom,'file':name,'rows':len(ix),'first_pos':int(pos[0]),'last_pos':int(pos[-1])})
        total_rows+=len(w)
        if i%10==0: print(f'Chunk {i}: {total_rows:,} matched reference rows',flush=True)
    if not a.fixture and seen!=set(CHROMS): raise ValueError(f'Incomplete chromosome set: {seen}')
    for c in CONTEXTS:
        for d in DEPTHS:
            stats['nuclear',c,d]=sum((stats.get((ch,c,d),np.zeros(len(FIELDS))) for ch in CHROMS[:5]),np.zeros(len(FIELDS)))
    def ratio(x,y): return x/y if y else float('nan')
    rows=[]
    for (chrom,c,d),v in stats.items():
        r=dict(zip(FIELDS,v)); n=r['common']; sx=r['sum_wt']; sz=r['sum_loss']
        vx=r['sum_wt2']-ratio(sx*sx,n); vz=r['sum_loss2']-ratio(sz*sz,n)
        cov=r['sum_wt_loss']-ratio(sx*sz,n)
        row=dict(chrom=chrom,context=c,min_depth=d,**{k:int(r[k]) for k in FIELDS[:8]},common_fraction=ratio(n,r['ref']),common_over_union=ratio(n,r['wt_callable']+r['met1_callable']-n),wt_weighted=ratio(r['wt_m'],r['wt_total']),met1_weighted=ratio(r['met1_m'],r['met1_total']),wt_site_mean=ratio(sx,n),met1_site_mean=ratio(r['sum_met1'],n),loss_site_mean=ratio(sz,n),wt_loss_pearson=cov/np.sqrt(vx*vz) if vx>0 and vz>0 else float('nan'))
        row['loss_weighted']=row['wt_weighted']-row['met1_weighted']; rows.append(row)
    df=pd.DataFrame(rows); df.to_csv(a.out/'summary.tsv',sep='\t',index=False)
    pd.DataFrame(index).to_csv(a.out/'chunk_index.tsv',sep='\t',index=False)
    manifest={'reference_rows':total_rows,'chromosomes':sorted(seen),'inputs':[str(a.wt),str(a.met1)],'context_codes':dict(enumerate(CONTEXTS)),'strand_codes':{'0':'+','1':'-'},'coordinate_system':'1-based cytosine coordinate','fixture':a.fixture}
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(df[df.chrom=='nuclear'].to_string(index=False),flush=True)
    (a.out/'COMPLETE').write_text('Exact reference identity and count validation PASS\n')
    print('COMMON CALLABLE PASS',total_rows,flush=True)
if __name__=='__main__': main()
