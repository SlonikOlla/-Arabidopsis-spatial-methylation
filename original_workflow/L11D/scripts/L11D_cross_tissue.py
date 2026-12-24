#!/usr/bin/env python3
"""Acquire GSE183957 tracks and extract published intervals and fixed 20kb bins."""
import csv, hashlib, pathlib, shutil, time, urllib.request, math
import pyBigWig
p=pathlib.Path('L11D'); d=p/'tracks'; d.mkdir(parents=True,exist_ok=True)
sizes={'1':30427671,'2':19698289,'3':23459830,'4':18585056,'5':26975502}
with (p/'L11D_regions.tsv').open() as f:
    rows=list(csv.DictReader(f,delimiter='\t'))
assert len(rows)==2128
bins=[dict(chrom='Chr'+c,start=s,end=min(s+20000,n)) for c,n in sizes.items() for s in range(0,n,20000)]
tracks=[]
for tissue,prefix,groups in [('YS','young_shoots',[('Col-0',5574904),('ddcc',5574920),('met1-3',5574936)]),('ML','ML',[('Col-0',5574952),('ddcc',5574968),('met1-3',5574984),('mddcc',5575000)])]:
    for g,first in groups:
        for mark,offset in [('H3K27me3',0),('H3K9me2',8),('INPUT',12)]:
            for r in (1,2):
                gsm=f'GSM{first+offset+r-1}'
                name=f'{gsm}_{prefix}_{g}_{mark}_{r}.bw'
                tracks.append((tissue,g,mark,r,gsm,name))

def fetch(gsm,name):
    dest=d/name
    if dest.exists():
        try:
            with pyBigWig.open(str(dest)) as b:
                if b.isBigWig(): return dest
        except Exception: pass
    url=f'https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{name}'
    tmp=dest.with_suffix('.part')
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=90) as src,tmp.open('wb') as out:
                shutil.copyfileobj(src,out)
                expected=src.headers.get('Content-Length')
            if expected and tmp.stat().st_size!=int(expected): raise IOError('Incomplete download')
            with pyBigWig.open(str(tmp)) as b:
                if not b.isBigWig(): raise ValueError('Not BigWig')
            tmp.replace(dest); return dest
        except Exception:
            if attempt==3: raise
            time.sleep(3*(attempt+1))

def extract(b,records,key,mapping):
    for row in records:
        c=mapping[row['chrom'].lower().removeprefix('chr')]; s,e=int(row['start']),int(row['end'])
        if not 0<=s<e<=b.chroms(c): raise ValueError(row)
        v=b.stats(c,s,e,type='mean',exact=True)[0]
        cov=b.stats(c,s,e,type='coverage',exact=True)[0]
        if v is not None and (not math.isfinite(v) or v<0): raise ValueError((key,row,v))
        row[key]=v; row[key+'_coverage']=cov if cov is not None else 0

def write(path,records):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),delimiter='\t'); w.writeheader();w.writerows(records)
    tmp.replace(path)

with (p/'cross_tissue_manifest.tsv').open('w',newline='') as f:
    w=csv.writer(f,delimiter='\t');w.writerow(['tissue','genotype','mark','replicate','GSM','file','bytes','sha256'])
    for tissue,g,mark,r,gsm,name in tracks:
        dest=fetch(gsm,name); key=f'{tissue}_{g}_{mark}_r{r}'
        with pyBigWig.open(str(dest)) as b:
            ch=b.chroms(); mapping={}
            for c,n in sizes.items():
                matches=[k for k in (c,'Chr'+c,'chr'+c) if ch.get(k)==n]
                if len(matches)!=1: raise ValueError(f'TAIR10 mismatch: {name} {ch}')
                mapping[c]=matches[0]
            extract(b,rows,key,mapping); extract(b,bins,key,mapping)
        with dest.open('rb') as src: digest=hashlib.file_digest(src,'sha256').hexdigest()
        w.writerow([tissue,g,mark,r,gsm,name,dest.stat().st_size,digest]);f.flush()
        print('OK',key,round(dest.stat().st_size/1024**2,2),'MiB',flush=True)
write(p/'L11D_cross_tissue_signals.tsv',rows)
write(p/'L11D_reference_bins.tsv',bins)
print('EXPORTED',len(rows),'intervals;',len(bins),'reference bins;',len(tracks),'tracks')
