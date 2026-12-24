import csv, pathlib, urllib.request, hashlib, os, time
import pyBigWig
p=pathlib.Path('L11D'); p.mkdir(exist_ok=True); d=p/'tracks'; d.mkdir(exist_ok=True)
regions=list(csv.DictReader(open(p/'L11D_regions.tsv'),delimiter='\t'))
tracks=[]
for g,chip,inp in [('Col-0',5574952,5574964),('ddcc',5574968,5574980),('met1-3',5574984,5574996),('mddcc',5575000,5575012)]:
 for mark,start in [('H3K27me3',chip),('INPUT',inp)]:
  for r in (1,2):
   gsm=f'GSM{start+r-1}'; name=f'{gsm}_ML_{g}_{mark}_{r}.bw'; tracks.append((g,mark,r,gsm,name))
rows=[dict(x) for x in regions]; sizes={'1':30427671,'2':19698289,'3':23459830,'4':18585056,'5':26975502}
with open(p/'manifest.tsv','w') as mf:
 w=csv.writer(mf,delimiter='\t');w.writerow(['genotype','mark','rep','GSM','file','bytes','sha256'])
 for g,mark,r,gsm,name in tracks:
  dest=d/name; url=f'https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{name}'
  if not dest.exists():
   tmp=dest.with_suffix('.tmp')
   for attempt in range(3):
    try:
     with urllib.request.urlopen(url,timeout=60) as src,open(tmp,'wb') as out:
      import shutil
      shutil.copyfileobj(src,out)
      expected=src.headers.get('Content-Length')
     if expected and tmp.stat().st_size!=int(expected): raise IOError('Incomplete download')
     with pyBigWig.open(str(tmp)) as b:
      if not b.isBigWig(): raise ValueError('Not BigWig')
     tmp.replace(dest);break
    except Exception:
     if attempt==2: raise
     time.sleep(3)
  key=f'{g}_{mark}_r{r}'
  with pyBigWig.open(str(dest)) as b:
   ch=b.chroms(); mapping={}
   for n,size in sizes.items():
    matches=[k for k in (n,'Chr'+n,'chr'+n) if ch.get(k)==size]
    if len(matches)!=1: raise ValueError(f'Chromosome length mismatch {name}: {ch}')
    mapping[n]=matches[0]
   for row in rows:
    c=mapping[row['chrom'].lower().removeprefix('chr')]; s,e=int(row['start']),int(row['end'])
    if not 0<=s<e<=ch[c]: raise ValueError(row)
    row[key]=b.stats(c,s,e,type='mean',exact=True)[0]
    row[key+'_coverage']=b.stats(c,s,e,type='coverage',exact=True)[0]
  w.writerow([g,mark,r,gsm,name,dest.stat().st_size,hashlib.file_digest(open(dest,'rb'),'sha256').hexdigest()]);mf.flush()
  print('OK',key,round(dest.stat().st_size/1024**2,2),'MiB',flush=True)
with open(p/'L11D_signals.tsv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
print('EXPORTED',len(rows),'class-specific intervals',p/'L11D_signals.tsv')
