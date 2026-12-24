#!/usr/bin/env python3
"""Regional common-callable WT/met1 methylation, strand and strict CG dyads.
Run from Predictive_Epigenetics. All coordinates BED half-open in output.
"""
import gzip, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
O=Path('L11E/WGBS/processed'); P=O/'L11G3A_common_callable'; OUT=O/'L11G3BE_regional_loss'
KEY=['TE_ID','chrom','part','start','end']; CS=['CG','CHG','CHH']; DS=[3,5,10]
LENS={1:30427671,2:19698289,3:23459830,4:18585056,5:26975502}
NAMES=['TE','genic_nonTE','intergenic_nonTE']
def union(a):
    z=[]
    for l,r in sorted(a):
        if z and l<=z[-1][1]: z[-1][1]=max(r,z[-1][1])
        else: z.append([l,r])
    return np.asarray(z,dtype=np.int64).reshape(-1,2).T

def inside(p,l,r):
    if not len(l): return np.zeros(len(p),bool)
    i=np.searchsorted(l,p,side='right')-1
    return (i>=0)&(p<r[np.maximum(i,0)])

def sums(v,L,U):
    q=np.empty(len(v)+1,dtype=np.float64 if v.dtype.kind=='f' else np.int64); q[0]=0
    np.cumsum(v,out=q[1:]); return q[U]-q[L]

def div(a,b): return np.divide(a,b,out=np.full(len(a),np.nan),where=b>0)

def aggregate(pos,endpos,wm,wd,mm,md,mask,starts,ends,eligible=None):
    # endpos is inclusive zero-based last base (same as pos for strand sites).
    L=np.searchsorted(pos,starts); U=np.maximum(L,np.searchsorted(endpos,ends))
    if eligible is None: eligible=np.ones(len(pos),bool)
    f={'reference_sites':sums(mask & eligible,L,U)}
    for d in DS:
        wc=mask & eligible & (wd>=d); mc=mask & eligible & (md>=d); ok=wc&mc
        n=sums(ok,L,U); w=sums(np.where(ok,wm,0),L,U); x=sums(np.where(ok,wd,0),L,U)
        m=sums(np.where(ok,mm,0),L,U); y=sums(np.where(ok,md,0),L,U)
        sw=sums(np.where(ok,div(wm,wd),0.),L,U); sm=sums(np.where(ok,div(mm,md),0.),L,U)
        vals=dict(wt_callable=sums(wc,L,U),met1_callable=sums(mc,L,U),common=n,wt_m=w,wt_total=x,met1_m=m,met1_total=y,wt_site_mean=div(sw,n),met1_site_mean=div(sm,n),loss_site_mean=div(sw-sm,n),wt_weighted=div(w,x),met1_weighted=div(m,y),loss_weighted=div(w,x)-div(m,y))
        f.update({f'd{d}_{k}':v for k,v in vals.items()})
    return f

def main():
    assert (P/'COMPLETE').is_file()
    man=json.loads((P/'manifest.json').read_text()); assert man['context_codes']=={'0':'CG','1':'CHG','2':'CHH'} and man['strand_codes']=={'0':'+','1':'-'} and not man['fixture']
    idx=pd.read_csv(P/'chunk_index.tsv',sep='\t'); assert not idx.file.duplicated().any()
    summary=pd.read_csv(P/'summary.tsv',sep='\t',dtype={'chrom':str})
    te=pd.read_csv('L11D/L11D_TE_family_signals.tsv',sep='\t',usecols=KEY).query('part=="body"').copy(); te.chrom=te.chrom.astype(int)
    assert len(te)==31189 and te.TE_ID.is_unique
    prior=pd.read_csv(O/'L11F11_gene_partition.tsv.gz',sep='\t',usecols=KEY+[n+'_bp' for n in NAMES]+[f'{n}_{c}_reference_sites' for n in NAMES for c in CS]); prior.chrom=prior.chrom.astype(int)
    assert len(prior)==187133 and not prior.duplicated(KEY).any()
    gff=Path('L11D/reference/Araport11.20241001.gff.gz'); assert hashlib.md5(gff.read_bytes()).hexdigest()=='c72c998d26ef28180409370d74229a92'
    genes={c:[] for c in LENS}
    with gzip.open(gff,"rt", encoding="utf-8", errors="surrogateescape") as h:
        for line in h:
            if line.startswith('##FASTA'): break
            if line.startswith('#'): continue
            a=line.rstrip('\n').split('\t')
            if len(a)==9 and a[2]=='gene':
                ch=a[0].lower().removeprefix('chr')
                if ch in '12345' and ch: genes[int(ch)].append((int(a[3])-1,int(a[4])))
    assert sum(map(len,genes.values()))==33056
    OUT.mkdir(exist_ok=False); tables=[]; dyads=[]; total=0
    for ch in LENS:
        rows=idx[idx.chrom==ch]; arrays={k:[] for k in ['pos','strand','context','wt_m','wt_u','met1_m','met1_u']}
        for r in rows.itertuples():
            with np.load(P/r.file,allow_pickle=False) as a:
                assert len(a['pos'])==r.rows and a['pos'][0]==r.first_pos and a['pos'][-1]==r.last_pos
                for k in arrays: arrays[k].append(a[k])
        a={k:np.concatenate(v) for k,v in arrays.items()}; del arrays
        pos=a['pos'].astype(np.int64)-1; assert np.all(np.diff(pos)>0) and pos[0]>=0 and pos[-1]<LENS[ch]
        total+=len(pos); wd=a['wt_m']+a['wt_u']; md=a['met1_m']+a['met1_u']
        body=te[te.chrom==ch].reset_index(drop=True); flank=prior[prior.chrom==ch].reset_index(drop=True)
        r=pd.concat([body,flank[KEY]],ignore_index=True); starts=r.start.to_numpy(); ends=r.end.to_numpy(); nb=len(body)
        l,u=union(zip(body.start,body.end)); gl,gu=union(genes[ch]); t=inside(pos,l,u); g=inside(pos,gl,gu); compartment=np.where(t,0,np.where(g,1,2))
        features={}
        for ci,c in enumerate(CS):
            ix=a['context']==ci; p=pos[ix]; w=a['wt_m'][ix]; dw=wd[ix]; m=a['met1_m'][ix]; dm=md[ix]; co=compartment[ix]
            for d in DS:
                ok=(dw>=d)&(dm>=d); old=summary[(summary.chrom==str(ch))&(summary.context==c)&(summary.min_depth==d)].iloc[0]
                assert (len(p),ok.sum(),w[ok].sum(),dw[ok].sum(),m[ok].sum(),dm[ok].sum())==tuple(old[k] for k in ['ref','common','wt_m','wt_total','met1_m','met1_total'])
            full=aggregate(p,p,w,dw,m,dm,np.ones(len(p),bool),starts,ends)
            parts=[]
            for j,name in enumerate(NAMES):
                f=aggregate(p,p,w,dw,m,dm,co==j,starts,ends); parts.append(f)
                assert np.array_equal(f['reference_sites'][nb:],flank[f'{name}_{c}_reference_sites'])
                features.update({f'{name}_{c}_{k}':v for k,v in f.items()})
            for k,v in full.items():
                if v.dtype.kind!='f': assert np.array_equal(sum(f[k] for f in parts),v),(ch,c,k)
            features.update({f'all_{c}_{k}':v for k,v in full.items()})
            if c=='CG':
                st=a['strand'][ix]; plus=np.flatnonzero(st==0); minus=np.searchsorted(p,p[plus]+1); valid=minus<len(p); plus=plus[valid]; minus=minus[valid]; valid=(p[minus]==p[plus]+1)&(st[minus]==1); plus=plus[valid];minus=minus[valid]
                assert len(plus)*2==len(p), (ch,'unpaired reference CpG')
                dp=p[plus]; ep=p[minus]; same=co[plus]==co[minus]; dw2=dw[plus]+dw[minus]; dm2=dm[plus]+dm[minus]; w2=w[plus]+w[minus]; m2=m[plus]+m[minus]
                # Primary dyad: pooled depth >= threshold in each genotype; both reference bases inside window. Cross-compartment dyads excluded from partition, retained in all.
                for name,mask in [('all',np.ones(len(dp),bool)),*[(n,same&(co[plus]==j)) for j,n in enumerate(NAMES)]]:
                    f=aggregate(dp,ep,w2,dw2,m2,dm2,mask,starts,ends)
                    features.update({f'{name}_CGdyad_{k}':v for k,v in f.items()})
                for d in DS:
                    ok=(dw2>=d)&(dm2>=d); dyads.append(dict(chrom=ch,min_depth=d,reference=len(dp),common=int(ok.sum()),both_strands_common=int(((dw[plus]>=d)&(dw[minus]>=d)&(dm[plus]>=d)&(dm[minus]>=d)).sum()),cross_compartment=int((~same).sum()),wt_m=int(w2[ok].sum()),wt_total=int(dw2[ok].sum()),met1_m=int(m2[ok].sum()),met1_total=int(dm2[ok].sum())))
        frame=pd.concat([r,pd.DataFrame(features)],axis=1); filename=f'chr{ch}.tsv.gz'; frame.to_csv(OUT/filename,sep='\t',index=False,compression='gzip'); tables.append(filename)
        print('Chromosome',ch,'intervals',len(r),'global counts and partition reference PASS',flush=True)
        del a,frame,features
    assert total==int(summary.query('chrom=="nuclear" and min_depth==5').ref.sum())
    pd.DataFrame(dyads).to_csv(OUT/'dyad_summary.tsv',sep='\t',index=False)
    (OUT/'manifest.json').write_text(json.dumps(dict(files=tables,reference_rows=total,depths=DS,dyad='pooled depth per genotype; both bases in interval; cross-compartment excluded from partition only',primary='strand-specific site mean on common callable sites'),indent=2)+'\n')
    (OUT/'COMPLETE').write_text('Regional loss validation PASS\n'); print('REGIONAL LOSS PASS',total,flush=True)
if __name__=='__main__': main()
