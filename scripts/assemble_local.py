#!/usr/bin/env python3
"""Author-side completion of the GitHub candidate from the frozen WSL project.
Does not initialize Git, publish, refit models, or modify the source project.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,sys,re,csv

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def verify_manifest(root, path):
    rows=[]
    for line in path.read_text().splitlines():
        if not line.strip(): continue
        digest,name=line.split('  ',1)
        p=(root/name).resolve()
        if not p.is_relative_to(root.resolve()): raise RuntimeError(f'Unsafe path: {name}')
        assert p.is_file() and sha(p)==digest, f'Checksum failed: {name}'
        rows.append(name)
    return rows

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--project',required=True,type=Path)
ap.add_argument('--repo',default=Path(__file__).resolve().parents[1],type=Path)
a=ap.parse_args(); root=a.project.resolve(); repo=a.repo.resolve(); frozen=root/'L12/Arabidopsis_frozen_v1'; latest=root/'L12/results/L12E1_spatial_specificity'
assert (frozen/'COMPLETE').is_file() and (latest/'COMPLETE').is_file()
assert (repo/'scripts/verify_results.py').is_file()
assert repo!=root and not repo.is_relative_to(frozen)
print('===== VERIFY FROZEN SNAPSHOT =====',flush=True)
checked=verify_manifest(frozen,frozen/'SHA256SUMS.txt'); print('Frozen files verified:',len(checked),flush=True)
print('===== VERIFY LATEST L12E INPUTS =====',flush=True)
for name in ['TE_biological_features.tsv.gz','oof.tsv.gz','summary.tsv','increments.tsv','bootstrap.tsv','manifest.json','reproduction_QC.tsv']:
    p=latest/name; q=repo/'results/L12E1_spatial_specificity'/name
    assert p.is_file() and q.is_file() and sha(p)==sha(q),f'Latest L12E mismatch: {name}'
print('Latest L12E files match the supplied package.',flush=True)
# Preserve the original project-relative script paths inside original_workflow.
# No logs, credentials, arbitrary inputs, cached files or whole home directories.
allowed={'.py','.r','.sh','.sbatch','.ipynb'}
plan={}
def add(src,dst):
    if not src.is_file(): raise FileNotFoundError(src)
    if src.stat().st_size>=50*1024**2: raise RuntimeError(f'File too large for this GitHub workflow: {src}')
    if dst in plan and sha(src)!=sha(plan[dst]): raise RuntimeError(f'Destination collision: {dst}')
    plan[dst]=src
for p in sorted((frozen/'scripts').rglob('*')):
    if p.is_file() and p.suffix.lower() in allowed:
        add(p,repo/'original_workflow'/p.relative_to(frozen/'scripts'))
# Recover current L12E model and consolidation code that postdate the frozen snapshot.
for name in ['L12E1_spatial_specificity.py','L12A1_consolidation.py','L12A2_publication_package.py']:
    p=root/'L12/scripts'/name
    if p.is_file(): add(p,repo/'original_workflow/L12/scripts'/name)
# Mandatory original core scripts: the frozen code may omit sbatch scripts or source files
# outside the archived script directories. Recover from the actual original project if necessary.
required=[
 'L11E/scripts/L11G5G_full_population.py',
 'L11E/scripts/L11G5G_bootstrap.py',
 'L11E/model_recovery/spatial/analyze_fast_full_population.py',
 'L11H/scripts/L11H4C_transcription_prediction.py',
 'L11H/scripts/L11H4D_final_assessment.py',
 'L12/scripts/L12E1_spatial_specificity.py',
]
for name in required:
    dest=repo/'original_workflow'/name
    if dest not in plan: add(root/name,dest)
# Original registered source-code checksums for the primary chromatin model.
manifest=json.loads((frozen/'results/01_primary_chromatin/manifest.json').read_text())
for name,digest in manifest['input_sha256'].items():
    if not name.endswith('.py'): continue
    name=str(name)
    if name.startswith('/'):
        # Historical absolute path in original manifest: normalize against the source root.
        name=str(Path(name).relative_to(root))
    p=plan[repo/'original_workflow'/name]
    assert sha(p)==digest,f'Original modeling script checksum mismatch: {name}'
# Include complete held-out matrices (compressed) and feature manifests for core analyses.
for folder,name in [('01_primary_chromatin','chromatin'),('11_transcription_prediction','transcription')]:
    src=frozen/'results'/folder
    add(src/'oof.tsv.gz',repo/'data/heldout'/f'{name}_oof.tsv.gz')
    add(src/'manifest.json',repo/'data/heldout'/f'{name}_manifest.json')
# Check for likely embedded credentials. Heuristic only; author still reviews staged code.
patterns=[re.compile(r'gh[pousr]_[A-Za-z0-9_]{20,}'),re.compile(r'github_pat_[A-Za-z0-9_]{20,}'),re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),re.compile(r'(?i)(?:token|api[_-]?key|password|secret)\s*=\s*[\"\'][A-Za-z0-9_\-]{24,}[\"\']')]
for dst,src in plan.items():
    if src.suffix.lower() in allowed:
        s=src.read_text(errors='replace')
        if any(p.search(s) for p in patterns): raise RuntimeError(f'Potential embedded secret; inspect locally before publication: {src}')
# Copy only after preflight passes; original files untouched. Existing identical staged files allowed.
print('===== STAGE ORIGINAL WORKFLOW AND HELD-OUT PREDICTIONS =====',flush=True)
for dst,src in sorted(plan.items()):
    if dst.exists(): assert sha(dst)==sha(src),f'Existing destination differs: {dst}'
    else:
        dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
    assert sha(dst)==sha(src)
# Check row counts with streaming gzip, no extra dependencies.
import gzip
for name,n in [('chromatin',1122804),('transcription',330981)]:
    p=repo/'data/heldout'/f'{name}_oof.tsv.gz'
    with gzip.open(p,'rt') as f: actual=sum(1 for _ in f)-1
    assert actual==n,(name,actual,n)
    print(name,'predictions:',actual,flush=True)
# Report all registered source inputs; check whether available, preserve the original registry.
registered=[]
with (frozen/'metadata/source_input_registry.tsv').open() as f:
    for row in csv.DictReader(f,delimiter='\t'):
        p=root/row['path']; registered.append({'path':row['path'],'exists':p.is_file(),'bytes':p.stat().st_size if p.is_file() else 0,'expected_sha256':row['sha256']})
# Registry is intentionally a size/existence check here; full input hashing belongs to archival verification.
report={'frozen_files_verified':len(checked),'staged_files':len(plan),'staged_bytes':sum(p.stat().st_size for p in plan),'core_predictions_verified':{'chromatin':1122804,'transcription':330981},'registered_source_inputs_checked_for_existence_only':registered,'missing_registered_inputs':[r['path'] for r in registered if not r['exists']],'publication_performed':False,'original_project_modified':False,'secret_scan':'heuristic; manual review required','raw_reconstruction':'not execution-tested in portable repository'}
(repo/'LOCAL_ASSEMBLY_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
# Full repository content integrity, excluding generated audit/working directories and Git internals.
checksum=repo/'SHA256SUMS.txt'
with checksum.open('w') as f:
    for p in sorted(repo.rglob('*')):
        if not p.is_file(): continue
        rel=p.relative_to(repo)
        if set(rel.parts)&{'.git','.venv','__pycache__','reproduced','publication'} or rel.name in {'SHA256SUMS.txt','LOCAL_ASSEMBLY_REPORT.json'}: continue
        f.write(f'{sha(p)}  {rel.as_posix()}\n')
verify_manifest(repo,checksum)
print('Staged files:',len(plan),'bytes:',report['staged_bytes'])
print('Missing registered source inputs:',report['missing_registered_inputs'])
print('===== LOCAL ASSEMBLY AND CHECKSUMS PASS =====')
print('No GitHub publication performed. Review staged scripts and confirm license before pushing.')
