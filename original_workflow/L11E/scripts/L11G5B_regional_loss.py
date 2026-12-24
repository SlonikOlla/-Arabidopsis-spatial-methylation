#!/usr/bin/env python3

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from L11G3BE_regional_loss import (
    union, inside, sums, div,
    KEY, CS, DS, LENS, NAMES
)

O = Path("L11E/WGBS/processed")
P = O / "L11G5A_three_way_callable"
OUT = O / "L11G5B_regional_loss"

GS = ["wt", "met1", "ddcc"]

assert (P/"COMPLETE").is_file()

man = json.loads((P/"manifest.json").read_text())

assert man["context_encoding"] == {
    "CG":0, "CHG":1, "CHH":2
}

assert man["strand_encoding"] == {"+":0,"-":1}

idx = pd.read_csv(P/"chunk_index.tsv", sep="\t")

assert not idx.file.duplicated().any()

summary = pd.read_csv(
    P/"chromosome_summary.tsv", sep="\t"
)

te = pd.read_csv(
    "L11D/L11D_TE_family_signals.tsv",
    sep="\t", usecols=KEY
).query('part=="body"').copy()

te.chrom = te.chrom.astype(int)

assert len(te) == 31189
assert te.TE_ID.is_unique

prior = pd.read_csv(
    O/"L11F11_gene_partition.tsv.gz",
    sep="\t",
    usecols=KEY + [
        f"{n}_{c}_reference_sites"
        for n in NAMES for c in CS
    ]
)

prior.chrom = prior.chrom.astype(int)

assert len(prior) == 187133
assert not prior.duplicated(KEY).any()

gff = Path("L11D/reference/Araport11.20241001.gff.gz")

assert hashlib.md5(gff.read_bytes()).hexdigest() == \
    "c72c998d26ef28180409370d74229a92"

genes = {c:[] for c in LENS}

with gzip.open(
    gff, "rt", encoding="utf-8",
    errors="surrogateescape"
) as h:
    for line in h:
        if line.startswith("##FASTA"):
            break

        if line.startswith("#"):
            continue

        a = line.rstrip("\n").split("\t")

        if len(a) == 9 and a[2] == "gene":
            ch = a[0].lower().removeprefix("chr")

            if ch in {"1","2","3","4","5"}:
                genes[int(ch)].append(
                    (int(a[3])-1,int(a[4]))
                )

assert sum(map(len,genes.values())) == 33056

def aggregate(pos,endpos,ms,ds,mask,starts,ends):

    L = np.searchsorted(pos,starts)
    U = np.maximum(
        L,np.searchsorted(endpos,ends)
    )

    f = {
        "reference_sites":sums(mask,L,U)
    }

    for d in DS:

        callable_masks = {
            g: mask & (ds[g]>=d)
            for g in GS
        }

        ok = np.logical_and.reduce(
            list(callable_masks.values())
        )

        n = sums(ok,L,U)

        vals = {"common":n}

        for g in GS:

            m = sums(
                np.where(ok,ms[g],0),L,U
            )

            depth = sums(
                np.where(ok,ds[g],0),L,U
            )

            sm = sums(
                np.where(
                    ok,div(ms[g],ds[g]),0.
                ),L,U
            )

            vals[g+"_callable"] = sums(
                callable_masks[g],L,U
            )

            vals[g+"_m"] = m
            vals[g+"_total"] = depth
            vals[g+"_site_mean"] = div(sm,n)
            vals[g+"_weighted"] = div(m,depth)

        for g in ("met1","ddcc"):

            vals[g+"_loss_site_mean"] = (
                vals["wt_site_mean"]
                - vals[g+"_site_mean"]
            )

            vals[g+"_loss_weighted"] = (
                vals["wt_weighted"]
                - vals[g+"_weighted"]
            )

        f.update({
            f"d{d}_{k}":v for k,v in vals.items()
        })

    return f

OUT.mkdir(exist_ok=False)

total = 0
interval_total = 0
tables = []
dyads = []
compact = []

for ch in LENS:

    print(f"\n===== CHROMOSOME {ch} =====",flush=True)

    rows = idx[idx.chrom==ch]

    fields = ["pos","strand","context"] + [
        f"{g}_{k}" for g in GS for k in ("m","u")
    ]

    arrays = {k:[] for k in fields}

    for r in rows.itertuples():

        with np.load(P/r.file,allow_pickle=False) as a:

            assert len(a["pos"]) == r.rows
            assert a["pos"][0] == r.first_pos
            assert a["pos"][-1] == r.last_pos

            for k in arrays:
                arrays[k].append(a[k])

    a = {
        k:np.concatenate(v)
        for k,v in arrays.items()
    }

    del arrays

    pos = a["pos"].astype(np.int64)-1

    assert np.all(np.diff(pos)>0)
    assert pos[0]>=0 and pos[-1]<LENS[ch]

    total += len(pos)

    body = te[te.chrom==ch].reset_index(drop=True)
    flank = prior[prior.chrom==ch].reset_index(drop=True)

    r = pd.concat(
        [body,flank[KEY]],ignore_index=True
    )

    assert not r.duplicated(KEY).any()

    starts = r.start.to_numpy()
    ends = r.end.to_numpy()

    assert np.all(starts>=0)
    assert np.all(ends>starts)
    assert np.all(ends<=LENS[ch])

    nb = len(body)
    interval_total += len(r)

    l,u = union(zip(body.start,body.end))
    gl,gu = union(genes[ch])

    t = inside(pos,l,u)
    g = inside(pos,gl,gu)

    compartment = np.where(
        t,0,np.where(g,1,2)
    ).astype(np.uint8)

    features = {}

    for ci,c in enumerate(CS):

        ix = a["context"]==ci
        p = pos[ix]

        ms = {
            g:a[g+"_m"][ix].astype(np.int64)
            for g in GS
        }

        ds = {
            g:ms[g]+a[g+"_u"][ix]
            for g in GS
        }

        co = compartment[ix]

        # Verify exact conservation against L11G5A.

        for d in DS:

            ok = np.logical_and.reduce(
                [ds[g]>=d for g in GS]
            )

            old = summary[
                (summary.chrom==ch) &
                (summary.context==c) &
                (summary.min_depth==d)
            ]

            assert len(old)==1
            old = old.iloc[0]

            assert int(ok.sum()) == old.common_sites

            for g in GS:

                assert ms[g][ok].sum() == \
                    old[g+"_methylated"]

                assert ds[g][ok].sum() == \
                    old[g+"_total"]

        full = aggregate(
            p,p,ms,ds,
            np.ones(len(p),bool),
            starts,ends
        )

        parts = []

        for j,name in enumerate(NAMES):

            f = aggregate(
                p,p,ms,ds,co==j,
                starts,ends
            )

            parts.append(f)

            assert np.array_equal(
                f["reference_sites"][nb:],
                flank[f"{name}_{c}_reference_sites"]
            )

            features.update({
                f"{name}_{c}_{k}":v
                for k,v in f.items()
            })

        for k,v in full.items():

            if v.dtype.kind!="f":

                assert np.array_equal(
                    sum(f[k] for f in parts),v
                ),(ch,c,k)

        features.update({
            f"all_{c}_{k}":v
            for k,v in full.items()
        })

        # Complementary CG strands pooled into dyads.

        if c=="CG":

            st = a["strand"][ix]

            plus = np.flatnonzero(st==0)

            minus = np.searchsorted(
                p,p[plus]+1
            )

            valid = minus<len(p)

            plus = plus[valid]
            minus = minus[valid]

            valid = (
                (p[minus]==p[plus]+1) &
                (st[minus]==1)
            )

            plus = plus[valid]
            minus = minus[valid]

            assert len(plus)*2 == len(p)

            dp = p[plus]
            ep = p[minus]

            same = co[plus]==co[minus]

            ms2 = {
                g:ms[g][plus]+ms[g][minus]
                for g in GS
            }

            ds2 = {
                g:ds[g][plus]+ds[g][minus]
                for g in GS
            }

            masks = [
                ("all",np.ones(len(dp),bool))
            ] + [
                (name,same&(co[plus]==j))
                for j,name in enumerate(NAMES)
            ]

            for name,mask in masks:

                f = aggregate(
                    dp,ep,ms2,ds2,mask,
                    starts,ends
                )

                features.update({
                    f"{name}_CGdyad_{k}":v
                    for k,v in f.items()
                })

            for d in DS:

                ok = np.logical_and.reduce(
                    [ds2[g]>=d for g in GS]
                )

                both = np.logical_and.reduce([
                    ds[g][j]>=d
                    for g in GS
                    for j in (plus,minus)
                ])

                rec = {
                    "chrom":ch,
                    "min_depth":d,
                    "reference":len(dp),
                    "common":int(ok.sum()),
                    "both_strands_common":int(both.sum()),
                    "cross_compartment":int((~same).sum())
                }

                for g in GS:

                    rec[g+"_m"] = int(
                        ms2[g][ok].sum()
                    )

                    rec[g+"_total"] = int(
                        ds2[g][ok].sum()
                    )

                dyads.append(rec)

        print(c,"conservation PASS",flush=True)

    frame = pd.concat(
        [r,pd.DataFrame(features)],axis=1
    )

    name = f"chr{ch}.tsv.gz"

    frame.to_csv(
        OUT/name,sep="\t",
        index=False,compression="gzip"
    )

    tables.append(name)

    # Compact summaries preserve comparable regional
    # methylation values for all three genotypes.

    for c in CS+["CGdyad"]:

        for comp in ["all"]+NAMES:

            pre = f"{comp}_{c}_d5_"

            for part,rr in frame.groupby("part"):

                ok = rr[pre+"common"]>0

                for g in GS:

                    values = rr.loc[
                        ok,pre+g+"_site_mean"
                    ]

                    compact.append({
                        "chrom":ch,
                        "part":part,
                        "compartment":comp,
                        "context":c,
                        "genotype":g,
                        "intervals":len(rr),
                        "callable_intervals":int(ok.sum()),
                        "median_site_mean":values.median(),
                        "mean_site_mean":values.mean()
                    })

    print(
        "Chromosome",ch,
        "intervals",len(r),
        "reference and partition QC PASS",
        flush=True
    )

    del a,frame,features

assert total == 42859747
assert interval_total == 218322

pd.DataFrame(dyads).to_csv(
    OUT/"dyad_summary.tsv",sep="\t",index=False
)

pd.DataFrame(compact).to_csv(
    OUT/"regional_summary.tsv",sep="\t",index=False
)

(OUT/"manifest.json").write_text(
    json.dumps({
        "files":tables,
        "reference_rows":total,
        "intervals":interval_total,
        "genotypes":GS,
        "depths":DS,
        "primary_depth":5,
        "primary_metric":"common-callable site mean",
        "dyad":"pooled depth; both bases inside interval",
        "partition_priority":NAMES,
        "input_manifest":man
    },indent=2)+"\n"
)

(OUT/"COMPLETE").write_text(
    "Three-genotype regional loss validation PASS\n"
)

print("\nREFERENCE CYTOSINES",total)
print("TOTAL INTERVALS",interval_total)
print("L11G5B REGIONAL LOSS PASS")
