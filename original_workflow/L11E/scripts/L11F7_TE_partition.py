#!/usr/bin/env python3
"""Partition WT cytosine counts by membership in union of annotated TE bodies.
Run from Predictive_Epigenetics. Coordinates: BED half-open, CX 1-based.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import gzip
R=Path.cwd(); O=R/'L11E/WGBS/processed'; O.mkdir(parents=True,exist_ok=True)
keys=['TE_ID','chrom','part','start','end']; cs=['CG','CHG','CHH']; ds=[3,5,10]
lengths={1:30427671,2:19698289,3:23459830,4:18585056,5:26975502}
te=pd.read_csv(R/'L11D/L11D_TE_family_signals.tsv',sep='\t',usecols=keys).query('part=="body"').copy();te.chrom=te.chrom.astype(int)
assert len(te)==31189 and te.TE_ID.is_unique
old=pd.read_csv(O/'L11F_WT_distance_methylation.tsv.gz',sep='\t',usecols=keys+[f'{c}_reference_sites' for c in cs]+[f'{c}_d{d}_{f}' for c in cs for d in ds for f in ['callable_sites','methylated_reads','total_reads']]);old.chrom=old.chrom.astype(int)
# Focus on matched 1kb chromatin neighborhood, with three non-overlapping bands.
old=old[old.part.isin([f'{s}_{b}' for s in ['left','right'] for b in ['0_250','250_500','500_1000']])].copy()
assert not old.duplicated(keys).any()

def union(a):
    z=[]
    for l,r in sorted(a):
        if z and l<=z[-1][1]:z[-1][1]=max(r,z[-1][1])
        else:z.append([l,r])
    return np.array(z,dtype=np.int64).T

def inside(pos,l,r):
    i=np.searchsorted(l,pos,side='right')-1
    return (i>=0)&(pos<r[np.maximum(i,0)])

def sums(v,left,right):
    p=np.empty(len(v)+1,dtype=np.int64);p[0]=0;np.cumsum(v,dtype=np.int64,out=p[1:]);return p[right]-p[left]

def div(a,b):return np.divide(a,b,out=np.full(len(a),np.nan),where=b>0)

def aggregate(ch,df):
    r=old[old.chrom==ch].reset_index(drop=True); l,u=union(zip(te.loc[te.chrom==ch,'start'],te.loc[te.chrom==ch,'end'])); starts=r.start.to_numpy(); ends=r.end.to_numpy(); assert np.all(starts<ends)
    # Exact union base coverage; adjacent or overlapping annotations counted once.
    cum=np.r_[0,np.cumsum(u-l)]
    def covered(z):
        i=np.searchsorted(u,z,side='right');return cum[i]+np.where(i<len(l),np.maximum(0,z-l[np.minimum(i,len(l)-1)]),0)
    nte=covered(ends)-covered(starts); features={'TE_bp':nte,'nonTE_bp':ends-starts-nte}; assert (nte>=0).all() and (nte<=ends-starts).all()
    assert df.position.between(1,lengths[ch]).all() and not df.duplicated(['position','strand']).any()
    for c in cs:
        a=df[df.context==c].sort_values('position');pos=a.position.to_numpy(dtype=np.int64)-1;m=a.methylated.to_numpy(dtype=np.int64);depth=m+a.unmethylated.to_numpy(dtype=np.int64); assert (m>=0).all() and (depth>=m).all()
        L=np.searchsorted(pos,starts);U=np.searchsorted(pos,ends);mask=inside(pos,l,u)
        for name,keep in [('TE',mask),('nonTE',~mask)]:
            pref=f'{name}_{c}';ref=sums(keep,L,U);features[pref+'_reference_sites']=ref
            for d in ds:
                ok=keep&(depth>=d);n=sums(ok,L,U);nm=sums(np.where(ok,m,0),L,U);nd=sums(np.where(ok,depth,0),L,U);k=f'{pref}_d{d}'
                features[k+'_callable_sites']=n;features[k+'_methylated_reads']=nm;features[k+'_total_reads']=nd;features[k+'_weighted']=div(nm,nd);features[k+'_callable_fraction']=div(n,ref);features[k+'_mean_depth']=div(nd,n)
        for f in [f'{c}_reference_sites']+[f'{c}_d{d}_{f}' for d in ds for f in ['callable_sites','methylated_reads','total_reads']]:
            assert np.array_equal(features['TE_'+f]+features['nonTE_'+f],r[f].to_numpy()),f'Conservation failed: {ch} {f}'
    print('Chromosome',ch,'intervals',len(r),'count conservation PASS',flush=True)
    return pd.concat([r[keys],pd.DataFrame(features)],axis=1)

def main():
    path=O/'SRR15859981_Q30.deduplicated.CX_report.txt.gz';cols=['chrom','position','strand','methylated','unmethylated','context','trinucleotide']; parts=[];out=[];cur=None;seen=set()
    for chunk in pd.read_csv(path,sep='\t',header=None,names=cols,dtype={'chrom':str,'position':np.int32,'strand':str,'methylated':np.int32,'unmethylated':np.int32,'context':str,'trinucleotide':str},chunksize=500000):
        for c,b in chunk.groupby('chrom',sort=False):
            if c not in {'1','2','3','4','5'}:continue
            c=int(c)
            if cur is not None and c!=cur:
                assert cur not in seen;out.append(aggregate(cur,pd.concat(parts,ignore_index=True)));seen.add(cur);parts=[]
            cur=c;parts.append(b.copy())
    if parts:assert cur not in seen;out.append(aggregate(cur,pd.concat(parts,ignore_index=True)));seen.add(cur)
    assert seen==set(lengths);result=pd.concat(out,ignore_index=True);assert len(result)==len(old) and not result.duplicated(keys).any()
    result.to_csv(O/'L11F7_TE_partition.tsv.gz',sep='\t',index=False,compression='gzip')
    for part,a in result.groupby('part'):
        print(part,'n=',len(a),'median nonTE bp=',a.nonTE_bp.median(),flush=True)
        for c in cs:
            print(c,[(k,int(a[f'{k}_{c}_d5_weighted'].notna().sum()),float(a[f'{k}_{c}_d5_weighted'].median())) for k in ['TE','nonTE']],flush=True)
    print('PARTITION PASS',len(result),flush=True)
if __name__=='__main__':main()
