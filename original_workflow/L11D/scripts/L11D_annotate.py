#!/usr/bin/env python3
import csv,gzip,sys,hashlib,collections,bisect
from pathlib import Path
from urllib.parse import unquote
root=Path('L11D'); path=Path(sys.argv[1]); sizes={'1':30427671,'2':19698289,'3':23459830,'4':18585056,'5':26975502}
def chrom(x): return x.lower().removeprefix('chr')
def load(p):
 with open(p) as f:return list(csv.DictReader(f,delimiter='\t'))
regions=load(root/'L11D_regions.tsv'); cand=load(root/'L11D_switch_candidates.tsv')
def key(r):return tuple(r[k] for k in ('class','mutant','chrom','start','end'))
cs={key(r):r['switch'] for r in cand}
priority={('1',10929542,10929970),('1',10930262,10931024),('1',16551087,16551389),('3',15268950,15270366)}
features=collections.defaultdict(list); counts=collections.Counter(); seen=set()
with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
 for line in f:
  if line.startswith('#'):continue
  a=line.rstrip('\n').split('\t')
  if len(a)!=9:continue
  c=chrom(a[0]); t=a[2]
  if c not in sizes:continue
  counts[t]+=1
  if t not in {'gene','pseudogene','ncRNA_gene','lnc_RNA_gene','transposable_element','transposable_element_gene','TE','repeat_region'}:continue
  s,e=int(a[3])-1,int(a[4]); assert 0<=s<e<=sizes[c],a
  at={k:unquote(v) for x in a[8].split(';') if '=' in x for k,v in [x.split('=',1)]}
  ident=at.get('ID',at.get('Name','')); k=(c,s,e,t,ident)
  if k in seen:continue
  seen.add(k); features[c].append((s,e,t,a[6],ident,at.get('Name',''),a[8]))
print('Annotation feature counts:',dict(counts)); print('SHA256:',hashlib.sha256(path.read_bytes()).hexdigest())
assert sum(counts[t] for t in ('gene','pseudogene','ncRNA_gene','lnc_RNA_gene'))>10000,'Gene annotation incomplete'
assert counts['transposable_element']>1000,'Missing physical TE annotation; do not substitute TE genes'
for c in features:features[c].sort()
# Define candidate clusters by actual overlapping intervals, not nearest-neighbor gap.
clusters=[]
for r in sorted(cand,key=lambda r:(chrom(r['chrom']),int(r['start']),int(r['end']))):
 c,s,e=chrom(r['chrom']),int(r['start']),int(r['end'])
 if clusters and clusters[-1][0]==c and s<clusters[-1][2]:clusters[-1][2]=max(e,clusters[-1][2]);clusters[-1][3].append(r)
 else:clusters.append([c,s,e,[r]])
cluster_ids={key(r):f'C{i:02d}' for i,(_,_,_,rr) in enumerate(clusters,1) for r in rr}
def dist(s,e,x,y):return max(x-e,s-y,0)
def union_len(xs):
 z=[]
 for s,e in sorted(xs):
  if z and s<=z[-1][1]:z[-1][1]=max(e,z[-1][1])
  else:z.append([s,e])
 return sum(e-s for s,e in z)
fields=['class','mutant','chrom','start','end','switch','cluster','priority','TE_overlap_bp','TE_fraction','gene_overlap_bp','gene_fraction','TE_ids','gene_ids','TE_gene_ids','nearest_TE_distance','nearest_TE_ids','nearest_gene_distance','nearest_gene_ids','promoter_gene_ids','TE_boundary_within_250bp']
with open(root/'L11D_annotations.tsv','w',newline='') as f,open(root/'L11D_annotation_hits.tsv','w',newline='') as h:
 w=csv.DictWriter(f,fields,delimiter='\t');w.writeheader(); hw=csv.writer(h,delimiter='\t');hw.writerow(fields[:8]+['feature_type','feature_start','feature_end','strand','ID','Name','overlap_bp','distance_bp','attributes'])
 for r in regions:
  c,s,e=chrom(r['chrom']),int(r['start']),int(r['end']); assert 0<=s<e<=sizes[c]
  k=key(r); row={x:r[x] for x in fields[:5]};row.update(switch=cs.get(k,''),cluster=cluster_ids.get(k,''),priority=int((c,s,e) in priority)); fs=features[c]
  te=[a for a in fs if a[2]=='transposable_element']; genes=[a for a in fs if a[2] in {'gene','pseudogene','ncRNA_gene','lnc_RNA_gene'}]; tg=[a for a in fs if a[2]=='transposable_element_gene']
  for label,ff in [('TE',te),('gene',genes)]:
   hits=[a for a in ff if a[0]<e and a[1]>s]; bp=union_len([(max(s,a[0]),min(e,a[1])) for a in hits]); row[label+'_overlap_bp']=bp;row[label+'_fraction']=bp/(e-s);row[label+'_ids']=';'.join(sorted({a[4] for a in hits})); d=min((dist(s,e,a[0],a[1]) for a in ff),default=-1);row['nearest_'+label+'_distance']=d;row['nearest_'+label+'_ids']=';'.join(sorted({a[4] for a in ff if dist(s,e,a[0],a[1])==d}))
  row['TE_gene_ids']=';'.join(sorted({a[4] for a in tg if a[0]<e and a[1]>s})); row['promoter_gene_ids']=';'.join(sorted({a[4] for a in genes if (a[3]=='+' and max(0,a[0]-1000)<e and a[0]>s) or (a[3]=='-' and a[1]<e and min(sizes[c],a[1]+1000)>s)}));row['TE_boundary_within_250bp']=int(any(s-250<=b<=e+250 for a in te for b in a[:2]));w.writerow(row)
  if k in cs:
   for a in fs:
    d=dist(s,e,a[0],a[1]);
    if d<=2000:hw.writerow([row[x] for x in fields[:8]]+list(a[:6])+[max(0,min(e,a[1])-max(s,a[0])),d,a[6]])
with open(root/'L11D_candidate_clusters.tsv','w',newline='') as f:
 w=csv.writer(f,delimiter='\t');w.writerow(['cluster','chrom','start','end','intervals','directions','priority'])
 for i,(c,s,e,rr) in enumerate(clusters,1):w.writerow([f'C{i:02d}',c,s,e,len(rr),';'.join(sorted({r['switch'] for r in rr})),int(any((c,int(r['start']),int(r['end'])) in priority for r in rr))])
print('Annotated',len(regions),'intervals;',len(clusters),'candidate clusters')
for name in ['L11D_annotations.tsv','L11D_annotation_hits.tsv','L11D_candidate_clusters.tsv']:print(root/name)
