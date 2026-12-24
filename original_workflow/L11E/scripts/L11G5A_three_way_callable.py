import gzip
import csv
import json
import hashlib
import numpy as np

from pathlib import Path
from collections import defaultdict

BASE = Path("WGBS/processed")
OUT = BASE / "L11G5A_three_way_callable"

RUNS = {
    "wt": "SRR15859981",
    "met1": "SRR15859983",
    "ddcc": "SRR15859982"
}

GENOTYPES = list(RUNS)
CONTEXTS = {"CG":0, "CHG":1, "CHH":2}
NAMES = ["CG","CHG","CHH"]
DEPTHS = [1,3,5,10]

CHROMS = {
    "1":30427671,
    "2":19698289,
    "3":23459830,
    "4":18585056,
    "5":26975502
}

FILES = {
    g: BASE / f"{r}_Q30.deduplicated.CX_report.txt.gz"
    for g,r in RUNS.items()
}

for g,p in FILES.items():
    assert p.is_file(), p
    print(g,p,flush=True)

if OUT.exists():
    raise RuntimeError(f"Output directory already exists: {OUT}")

OUT.mkdir()

def normalize_chrom(c):
    return c.lower().removeprefix("chr")

def sha256(p):
    h = hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):
            h.update(b)
    return h.hexdigest()

# Retain nuclear cytosines only.
# Key incorporates genomic coordinate and strand.

def records(path):
    with gzip.open(path,"rt") as f:
        previous_chrom = None
        previous_key = -1
        seen_chroms = set()

        for line in f:
            a = line.rstrip("\n").split("\t")
            assert len(a) >= 7

            c = normalize_chrom(a[0])

            if c not in CHROMS:
                continue

            pos = int(a[1])

            assert 1 <= pos <= CHROMS[c]
            assert a[2] in ("+","-")
            assert a[5] in CONTEXTS

            strand = 0 if a[2] == "+" else 1
            key = pos*2 + strand

            m,u = int(a[3]),int(a[4])

            assert m >= 0 and u >= 0

            if c != previous_chrom:
                assert c not in seen_chroms
                seen_chroms.add(c)
                previous_key = -1
                previous_chrom = c

            assert key > previous_key, (path,c,pos)
            previous_key = key

            yield c,key,CONTEXTS[a[5]],m,u

def chromosome_blocks(path):
    current = None
    rows = []

    for c,k,ctx,m,u in records(path):
        if current is not None and c != current:
            yield current,np.asarray(rows,dtype=np.int64)
            rows = []

        current = c
        rows.append((k,ctx,m,u))

    if rows:
        yield current,np.asarray(rows,dtype=np.int64)

streams = {
    g: chromosome_blocks(p)
    for g,p in FILES.items()
}

summary = []
totals = defaultdict(lambda:defaultdict(int))
chunk_index = []

def ratio(a,b):
    return a/b if b else float("nan")

for ch in CHROMS:

    print(f"\n===== CHROMOSOME {ch} =====",flush=True)

    blocks = {}

    for g in GENOTYPES:
        observed,arr = next(streams[g])

        assert observed == ch, (g,observed,ch)

        blocks[g] = arr

        print(g,"ROWS",len(arr),flush=True)

    keys = blocks["wt"][:,0]

    for g in ("met1","ddcc"):
        keys = np.intersect1d(
            keys,
            blocks[g][:,0],
            assume_unique=True
        )

    aligned = {}

    for g,arr in blocks.items():
        idx = np.searchsorted(arr[:,0],keys)
        assert np.array_equal(arr[idx,0],keys)
        aligned[g] = arr[idx]

    ctx = aligned["wt"][:,1]

    for g in ("met1","ddcc"):
        assert np.array_equal(
            aligned[g][:,1],ctx
        ), (g,ch,"CONTEXT MISMATCH")

    counts = {}

    for g in GENOTYPES:
        counts[g] = (
            aligned[g][:,2],
            aligned[g][:,3]
        )

    depths = {
        g:m+u for g,(m,u) in counts.items()
    }

    common_depth = np.minimum.reduce(
        [depths[g] for g in GENOTYPES]
    )

    print("MATCHED ROWS",len(keys),flush=True)

    for code,name in enumerate(NAMES):

        for d in DEPTHS:

            mask = (ctx == code) & (common_depth >= d)

            n = int(mask.sum())

            result = {
                "chrom":ch,
                "context":name,
                "min_depth":d,
                "common_sites":n
            }

            total = totals[(name,d)]
            total["common_sites"] += n

            for g,(m,u) in counts.items():

                mm = int(m[mask].sum())
                tt = int((m[mask]+u[mask]).sum())

                result[g+"_methylated"] = mm
                result[g+"_total"] = tt
                result[g+"_weighted"] = ratio(mm,tt)

                total[g+"_methylated"] += mm
                total[g+"_total"] += tt

            result["met1_loss"] = (
                result["wt_weighted"]
                - result["met1_weighted"]
            )

            result["ddcc_loss"] = (
                result["wt_weighted"]
                - result["ddcc_weighted"]
            )

            summary.append(result)

            if d == 5:
                print(
                    name,
                    "COMMON D5",n,
                    "WT",round(result["wt_weighted"],6),
                    "MET1",round(result["met1_weighted"],6),
                    "DDCC",round(result["ddcc_weighted"],6),
                    flush=True
                )

    # Store smaller chunks to reduce memory during aggregation.

    CHUNK = 1_000_000

    for i,start in enumerate(range(0,len(keys),CHUNK)):

        end = min(start+CHUNK,len(keys))
        sl = slice(start,end)

        payload = {
            "pos":(keys[sl]//2).astype(np.int32),
            "strand":(keys[sl]%2).astype(np.uint8),
            "context":ctx[sl].astype(np.uint8)
        }

        for g,(m,u) in counts.items():
            assert m.max() <= np.iinfo(np.uint32).max
            assert u.max() <= np.iinfo(np.uint32).max

            payload[g+"_m"] = m[sl].astype(np.uint32)
            payload[g+"_u"] = u[sl].astype(np.uint32)

        name = f"chr{ch}_{i:03d}.npz"

        np.savez_compressed(OUT/name,**payload)

        chunk_index.append({
            "chrom":ch,
            "file":name,
            "rows":end-start,
            "first_pos":int(payload["pos"][0]),
            "last_pos":int(payload["pos"][-1])
        })

    del blocks,aligned,counts,depths
    del keys,ctx,common_depth

for g,stream in streams.items():
    assert next(stream,None) is None, g

global_summary = []

print("\n===== GLOBAL THREE-WAY COMPARISON =====")

for name in NAMES:

    for d in DEPTHS:

        r = {
            "chrom":"ALL",
            "context":name,
            "min_depth":d,
            **totals[(name,d)]
        }

        for g in GENOTYPES:
            r[g+"_weighted"] = ratio(
                r[g+"_methylated"],
                r[g+"_total"]
            )

        for g in ("met1","ddcc"):
            r[g+"_loss"] = (
                r["wt_weighted"]-r[g+"_weighted"]
            )

            r[g+"_relative_loss"] = ratio(
                r[g+"_loss"],r["wt_weighted"]
            )

        global_summary.append(r)

        if d == 5:
            print(
                name,
                "COMMON",r["common_sites"],
                "WT",r["wt_weighted"],
                "MET1",r["met1_weighted"],
                "DDCC",r["ddcc_weighted"],
                "MET1_LOSS",r["met1_relative_loss"],
                "DDCC_LOSS",r["ddcc_relative_loss"],
                flush=True
            )

def write_tsv(path,rows):
    with open(path,"w") as f:
        w = csv.DictWriter(
            f,fieldnames=list(rows[0]),
            delimiter="\t"
        )
        w.writeheader()
        w.writerows(rows)

write_tsv(OUT/"chromosome_summary.tsv",summary)
write_tsv(OUT/"global_summary.tsv",global_summary)
write_tsv(OUT/"chunk_index.tsv",chunk_index)

manifest = {
    "runs":RUNS,
    "depth_thresholds":DEPTHS,
    "primary_depth":5,
    "nuclear_chromosomes":CHROMS,
    "input_sha256":{
        g:sha256(p) for g,p in FILES.items()
    },
    "matched_rows":sum(r["rows"] for r in chunk_index),
    "chunks":len(chunk_index),
    "context_encoding":CONTEXTS,
    "strand_encoding":{"+":0,"-":1}
}

(OUT/"manifest.json").write_text(
    json.dumps(manifest,indent=2)
)

(OUT/"COMPLETE").touch()

print("\nMATCHED ROWS",manifest["matched_rows"])
print("CHUNKS",manifest["chunks"])
print("L11G5A THREE-WAY CALLABLE PASS")
