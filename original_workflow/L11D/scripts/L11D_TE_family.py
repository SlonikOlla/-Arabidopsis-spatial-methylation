#!/usr/bin/env python3
"""Local-only TE body/flank extraction; half-open TAIR10 coordinates."""
import csv,gzip,re,hashlib
from pathlib import Path
from urllib.parse import unquote
from collections import Counter
import numpy as np
import pyBigWig
P=Path('L11D'); sizes={'1':30427671,'2':19698289,'3':23459830,'4':18585056,'5':26975502}
def read(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def chrom(s):return s.lower().removeprefix('chr')
def write(p,rows):
 tmp=p.with_suffix('.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
 tmp.replace(p)
clusters=read(P/'L11D_candidate_clusters.tsv'); hits=read(P/'L11D_annotation_hits.tsv')
# Exclude all TEs overlapping or within 2 kb of any original candidate, not just the four strongest.
near={r['ID'] for r in hits if r['feature_type']=='transposable_element'}
rows=[]; seen=set(); labels=Counter()
gff=P/'reference/Araport11.20241001.gff.gz'
with gzip.open(gff,'rt',encoding='utf-8',errors='replace') as f:
 for line in f:
  if line.startswith('##FASTA'):break
  if line.startswith('#'):continue
  a=line.rstrip('\n').split('\t')
  if len(a)!=9 or a[2]!='transposable_element' or chrom(a[0]) not in sizes:continue
  c=chrom(a[0]);s,e=int(a[3])-1,int(a[4]);assert 0<=s<e<=sizes[c]
  at={k:unquote(v) for x in a[8].split(';') if '=' in x for k,v in [x.split('=',1)]}
  ident=at.get('ID',at.get('Name','')); alias=at.get('Alias',''); name=at.get('Name',''); label=alias or name
  k=(c,s,e,ident)
  if k in seen:continue
  seen.add(k);labels[label]+=1
  vandal=bool(re.search(r'(?<![A-Za-z0-9])VANDAL',label,re.I))
  overlap=[r['cluster'] for r in clusters if chrom(r['chrom'])==c and int(r['start'])<e and int(r['end'])>s]
  close=any(chrom(r['chrom'])==c and int(r['start'])<e+2000 and int(r['end'])>s-2000 for r in clusters)
  for part,x,y in [('body',s,e),('left',max(0,s-1000),s),('right',e,min(sizes[c],e+1000))]:
   if x>=y:continue
   rows.append(dict(TE_ID=ident,alias=alias,name=name,family_label=label,vandal=int(vandal),chrom=c,TE_start=s,TE_end=e,strand=a[6],TE_length=e-s,part=part,start=x,end=y,discovery_overlap=';'.join(overlap),discovery_near=int(close or ident in near)))
assert len(seen)>1000 and any(r['vandal'] for r in rows),'TE annotation or family labels missing'
print('TEs:',len(seen),'VANDAL:',sum(r['vandal'] for r in rows if r['part']=='body'),'regions:',len(rows),flush=True)
print('Most common annotation labels:',labels.most_common(20),flush=True)
# Vectorized prefix sums: exact signal means over covered bases, plus coverage; no assumption missing = zero.
by={c:[r for r in rows if r['chrom']==c] for c in sizes}
idx={c:(np.array([r['start'] for r in rr]),np.array([r['end'] for r in rr])) for c,rr in by.items()}
def prefix(x,dtype):
 z=np.empty(len(x)+1,dtype=dtype);z[0]=0;np.cumsum(x,dtype=dtype,out=z[1:]);return z
def mapping(b,c):
 names=[k for k in (c,'Chr'+c,'chr'+c) if b.chroms().get(k)==sizes[c]]
 if len(names)!=1:raise ValueError(('TAIR10 mismatch',c,b.chroms()))
 return names[0]
manifest=read(P/'cross_tissue_manifest.tsv');assert len(manifest)==42
keys=set()
for m in manifest:
 key=f"{m['tissue']}_{m['genotype']}_{m['mark']}_r{m['replicate']}";assert key not in keys;keys.add(key)
 path=P/'tracks'/m['file'];assert path.stat().st_size==int(m['bytes'])
 with pyBigWig.open(str(path)) as b:
  for c,rr in by.items():
   v=b.values(mapping(b,c),0,sizes[c],numpy=True);ok=np.isfinite(v)
   if np.any(v[ok]<0):raise ValueError(('negative signal',key,c))
   v[~ok]=0;ps=prefix(v,np.float64);pc=prefix(ok,np.int32);s,e=idx[c];n=pc[e]-pc[s];total=ps[e]-ps[s]
   means=np.divide(total,n,out=np.full(len(n),np.nan),where=n>0)
   for r,mean,count in zip(rr,means,n):r[key]=float(mean) if np.isfinite(mean) else '';r[key+'_coverage']=int(count)/(r['end']-r['start'])
   del v,ok,ps,pc
 print('OK',key,flush=True)
# WT methylation signal density by strand-specific reference context. Not absolute methylation.
ref={};c=None
with gzip.open(P/'reference/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz','rt') as f:
 for line in f:
  if line.startswith('>'):c=line[1:].split()[0];ref[c]=[]
  else:ref[c].append(line.strip().upper())
path=next((P/'methylation').glob('GSM5575461*.bw'))
with pyBigWig.open(str(path)) as b:
 for c,rr in by.items():
  seq=np.frombuffer(''.join(ref[c]).encode('ascii'),dtype=np.uint8);assert len(seq)==sizes[c]
  # Cytosine on either strand; contexts from the two bases in the appropriate direction.
  ctx=np.zeros(len(seq),dtype=np.uint8);a,b1,b2=seq[:-2],seq[1:-1],seq[2:]
  valid=(a==67)&np.isin(b1,[65,67,71,84])&np.isin(b2,[65,67,71,84]);ctx[:-2][valid]=np.where(b1[valid]==71,1,np.where(b2[valid]==71,2,3))
  valid=(b2==71)&np.isin(b1,[65,67,71,84])&np.isin(a,[65,67,71,84]);ctx[2:][valid]=np.where(b1[valid]==67,1,np.where(a[valid]==67,2,3))
  v=b.values(mapping(b,c),0,sizes[c],numpy=True);ok=np.isfinite(v);v[~ok]=0
  s,e=idx[c]
  for code,label in [(1,'CG'),(2,'CHG'),(3,'CHH')]:
   mask=ctx==code;pn=prefix(mask,np.int32);po=prefix(mask&ok,np.int32);ps=prefix(np.where(mask,v,0),np.float64)
   n=pn[e]-pn[s];o=po[e]-po[s];t=ps[e]-ps[s]
   for r,n0,o0,t0 in zip(rr,n,o,t):
    r['WT_'+label+'_reference_sites']=int(n0);r['WT_'+label+'_observed_sites']=int(o0);r['WT_'+label+'_signal_density']=float(t0/n0) if n0 else ''
   del pn,po,ps,mask
  del seq,ctx,v,ok
 print('WT methylation: PASS',flush=True)
write(P/'L11D_TE_family_signals.tsv',rows)
print('EXPORTED',len(rows),'TE body/flank rows',flush=True)
