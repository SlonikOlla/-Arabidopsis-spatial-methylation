#!/usr/bin/env python3

from pathlib import Path
from urllib.parse import unquote

import gzip
import hashlib
import json
import re

import numpy as np
import pandas as pd

ROOT=Path.cwd()

OUT=ROOT/"L11H/processed/L11H4A2_gene_architecture"

GFF=ROOT/"L11D/reference/Araport11.20241001.gff.gz"

CX=ROOT/(
    "L11E/WGBS/processed/"
    "SRR15859981_Q30.deduplicated.CX_report.txt.gz"
)

TE=ROOT/"L11D/L11D_TE_family_signals.tsv"

RNA=ROOT/(
    "L11H/processed/results/"
    "L11H3_gene_expression"
)

LENGTHS={
    1:30427671,
    2:19698289,
    3:23459830,
    4:18585056,
    5:26975502
}

CONTEXTS=["CG","CHG","CHH"]

BANDS=[
    (0,250),
    (250,500),
    (500,1000),
    (1000,2000),
    (2000,5000)
]

PARTS=["body"]+[
    f"{side}_{a}_{b}"
    for side in ["upstream","downstream"]
    for a,b in BANDS
]

def checksum(path,algorithm="sha256"):

    h=hashlib.new(algorithm)

    with path.open("rb") as f:

        for block in iter(
            lambda:f.read(2**20),b""
        ):
            h.update(block)

    return h.hexdigest()

def divide(a,b):

    a=np.asarray(a)
    b=np.asarray(b)

    return np.divide(
        a,b,
        out=np.full(a.shape,np.nan,dtype=float),
        where=b>0
    )

def union(intervals):

    z=[]

    for s,e in sorted(intervals):

        if z and s<=z[-1][1]:
            z[-1][1]=max(e,z[-1][1])
        else:
            z.append([s,e])

    if not z:
        return (
            np.array([],dtype=np.int64),
            np.array([],dtype=np.int64)
        )

    return np.asarray(z,dtype=np.int64).T

def overlap_bp(starts,ends,l,u):

    if len(l)==0:
        return np.zeros(len(starts),dtype=np.int64)

    prefix=np.r_[0,np.cumsum(u-l)]

    def covered(z):

        i=np.searchsorted(u,z,side="right")

        partial=np.where(
            i<len(l),
            np.maximum(
                0,z-l[np.minimum(i,len(l)-1)]
            ),
            0
        )

        return prefix[i]+partial

    return covered(ends)-covered(starts)

def interval_sums(v,left,right):

    prefix=np.empty(len(v)+1,dtype=np.int64)

    prefix[0]=0

    np.cumsum(
        v,dtype=np.int64,out=prefix[1:]
    )

    return prefix[right]-prefix[left]

for p in [
    GFF,CX,TE,
    RNA/"gene_filter.tsv",
    RNA/"gene_TPM.tsv"
]:

    assert p.is_file(),p

assert checksum(GFF,"md5")==(
    "c72c998d26ef28180409370d74229a92"
)

assert not OUT.exists(),(
    "Output directory already exists. "
    "Inspect before rerunning."
)

OUT.mkdir(parents=True)

print("===== INPUT VALIDATION PASS =====",flush=True)

# ---------------------------------------------------
# 1. Recover the previously frozen WT-only population.
# ---------------------------------------------------

f=pd.read_csv(
    RNA/"gene_filter.tsv",
    sep="\t"
)

eligible=set(
    f.loc[
        f.eligible_basal_prediction,
        "gene"
    ].astype(str)
)

assert len(eligible)==15841

tpm=pd.read_csv(
    RNA/"gene_TPM.tsv",
    sep="\t",
    usecols=[
        "gene",
        "SRR15859987",
        "SRR15859988",
        "SRR15859989"
    ]
)

assert tpm.gene.is_unique

WT_COLS=[
    "SRR15859987",
    "SRR15859988",
    "SRR15859989"
]

tpm=tpm.loc[
    tpm.gene.isin(eligible)
].copy()

assert len(tpm)==15841

tpm["WT_mean_TPM"]=tpm[WT_COLS].mean(axis=1)

tpm["WT_log2_TPM"]=np.log2(
    tpm.WT_mean_TPM+1
)

assert np.isfinite(tpm.WT_log2_TPM).all()

print(
    "Basal eligible genes:",len(eligible),
    flush=True
)

# ---------------------------------------------------
# 2. Recover gene coordinates from Araport11.
# ---------------------------------------------------

records=[]

with gzip.open(
    GFF,"rt",
    encoding="utf-8",
    errors="replace"
) as h:

    for line in h:

        if line.startswith("##FASTA"):
            break

        if line.startswith("#"):
            continue

        a=line.rstrip("\n").split("\t")

        if len(a)!=9:
            continue

        if a[2] not in [
            "gene",
            "pseudogene",
            "transposable_element_gene",
            "ncRNA_gene",
            "protein_coding_gene"
        ]:
            continue

        chrom=a[0].lower().removeprefix("chr")

        if chrom not in {"1","2","3","4","5"}:
            continue

        ch=int(chrom)

        attrs={}

        for field in a[8].split(";"):

            if "=" in field:

                k,v=field.split("=",1)
                attrs[k]=unquote(v)

        raw=attrs.get("ID","")

        match=re.fullmatch(
            r"(?:gene:)?(AT[1-5]G[0-9]{5})",
            raw.upper().replace("GENE:","gene:")
        )

        if match is None:
            continue

        gene=match.group(1)

        s=int(a[3])-1
        e=int(a[4])

        assert 0<=s<e<=LENGTHS[ch]

        if a[6] not in {"+","-"}:
            continue

        records.append(dict(
            gene=gene,
            chrom=ch,
            gene_start=s,
            gene_end=e,
            strand=a[6],
            gene_class=attrs.get(
                "gene_biotype",
                attrs.get("biotype",a[2])
            )
        ))

g=pd.DataFrame(records).drop_duplicates()

assert len(g)>0

# Exclude ambiguous gene coordinate assignments
# rather than choosing an arbitrary record.

ambiguous=set(
    g.loc[
        g.gene.duplicated(keep=False),
        "gene"
    ]
)

g=g.loc[
    ~g.gene.isin(ambiguous)
].copy()

assert g.gene.is_unique

g=g.loc[g.gene.isin(eligible)].copy()

missing=eligible-set(g.gene)

pd.DataFrame({
    "gene":sorted(missing),
    "reason":[
        "ambiguous_annotation"
        if x in ambiguous
        else "no_unique_nuclear_gene_annotation"
        for x in sorted(missing)
    ]
}).to_csv(
    OUT/"excluded_annotation_genes.tsv",
    sep="\t",index=False
)

g=g.merge(
    tpm[[
        "gene",
        "WT_mean_TPM",
        "WT_log2_TPM"
    ]],
    on="gene",
    validate="one_to_one"
)

g["gene_length"]=g.gene_end-g.gene_start

g["log_gene_length"]=np.log(
    g.gene_length
)

g["relative_position"]=(
    (g.gene_start+g.gene_end)/2
)/g.chrom.map(LENGTHS)

g=g.sort_values(
    ["chrom","gene_start","gene_end","gene"]
).reset_index(drop=True)

assert len(g)+len(missing)==15841

print(
    "Unique nuclear genes recovered:",
    len(g),
    flush=True
)

print(
    "Annotation exclusions:",
    len(missing),
    flush=True
)

print(
    g.groupby("chrom").size(),
    flush=True
)

print(
    "Gene classes:",
    g.gene_class.value_counts().to_dict(),
    flush=True
)

g.to_csv(
    OUT/"gene_population.tsv",
    sep="\t",index=False
)

# ---------------------------------------------------
# 3. Construct eleven strand-aware intervals per gene.
# ---------------------------------------------------

records=[]

for row in g.itertuples(index=False):

    s=row.gene_start
    e=row.gene_end
    L=LENGTHS[row.chrom]

    records.append(dict(
        gene=row.gene,
        chrom=row.chrom,
        part="body",
        start=s,
        end=e
    ))

    for side in ["upstream","downstream"]:

        left_side=(
            (side=="upstream" and row.strand=="+")
            or
            (side=="downstream" and row.strand=="-")
        )

        for a,b in BANDS:

            if left_side:
                st,en=s-b,s-a
            else:
                st,en=e+a,e+b

            st=max(0,min(st,L))
            en=max(0,min(en,L))

            assert st<=en

            records.append(dict(
                gene=row.gene,
                chrom=row.chrom,
                part=f"{side}_{a}_{b}",
                start=st,
                end=en
            ))

regions=pd.DataFrame(records)

regions["interval_bp"]=(
    regions.end-regions.start
)

assert len(regions)==11*len(g)

assert not regions.duplicated(
    ["gene","part"]
).any()

print(
    "Gene-centered intervals:",
    len(regions),
    flush=True
)

print(
    "Empty boundary intervals:",
    int((regions.interval_bp==0).sum()),
    flush=True
)

# ---------------------------------------------------
# 4. Recover TE coordinates and exact union overlap.
# ---------------------------------------------------

te=pd.read_csv(
    TE,
    sep="\t",
    usecols=[
        "TE_ID","chrom","part","start","end"
    ]
)

te=te.loc[te.part=="body"].copy()

te["chrom"]=te.chrom.astype(int)

assert len(te)==31189
assert te.TE_ID.is_unique

for ch,L in LENGTHS.items():

    q=te.loc[te.chrom==ch]

    assert (q.start>=0).all()
    assert (q.end<=L).all()
    assert (q.end>q.start).all()

# ---------------------------------------------------
# 5. Aggregate validated WT methylome.
# ---------------------------------------------------

def aggregate(ch,df):

    q=regions.loc[
        regions.chrom==ch
    ].reset_index(drop=True)

    st=q.start.to_numpy(dtype=np.int64)
    en=q.end.to_numpy(dtype=np.int64)

    width=en-st

    a=te.loc[te.chrom==ch]

    l,u=union(zip(a.start,a.end))

    nte=overlap_bp(st,en,l,u)

    assert (nte>=0).all()
    assert (nte<=width).all()

    features={
        "TE_bp":nte,
        "TE_fraction":divide(nte,width)
    }

    assert df.position.between(
        1,LENGTHS[ch]
    ).all()

    assert not df.duplicated(
        ["position","strand"]
    ).any()

    assert df.context.isin(CONTEXTS).all()

    for c in CONTEXTS:

        a=df.loc[df.context==c].sort_values(
            "position"
        )

        pos=a.position.to_numpy(
            dtype=np.int64
        )-1

        m=a.methylated.to_numpy(
            dtype=np.int64
        )

        d=m+a.unmethylated.to_numpy(
            dtype=np.int64
        )

        assert (m>=0).all()
        assert (d>=m).all()

        left=np.searchsorted(
            pos,st,side="left"
        )

        right=np.searchsorted(
            pos,en,side="left"
        )

        ref=right-left

        ok=d>=5

        n=interval_sums(ok,left,right)

        nm=interval_sums(
            np.where(ok,m,0),left,right
        )

        nd=interval_sums(
            np.where(ok,d,0),left,right
        )

        assert (n<=ref).all()
        assert (nm<=nd).all()
        assert (nd>=5*n).all()

        features[f"{c}_reference_sites"]=ref

        features[f"{c}_density"]=divide(
            ref,width
        )

        features[f"{c}_d5_callable_sites"]=n

        features[f"{c}_d5_methylated_reads"]=nm

        features[f"{c}_d5_total_reads"]=nd

        features[f"{c}_d5_weighted"]=divide(
            nm,nd
        )

        features[f"{c}_d5_callable_fraction"]=divide(
            n,ref
        )

        features[f"{c}_d5_mean_depth"]=divide(
            nd,n
        )

        weighted=features[f"{c}_d5_weighted"]

        assert (
            (weighted[np.isfinite(weighted)]>=0)
            &
            (weighted[np.isfinite(weighted)]<=1)
        ).all()

    result=pd.concat(
        [q,pd.DataFrame(features)],
        axis=1
    )

    print(
        "Chromosome",ch,
        "cytosines",f"{len(df):,}",
        "intervals",f"{len(result):,}",
        "PASS",
        flush=True
    )

    return result

cols=[
    "chrom",
    "position",
    "strand",
    "methylated",
    "unmethylated",
    "context",
    "trinucleotide"
]

dtype={
    "chrom":str,
    "position":np.int32,
    "strand":str,
    "methylated":np.int32,
    "unmethylated":np.int32,
    "context":str,
    "trinucleotide":str
}

parts=[]
results=[]
seen=set()
cur=None

for chunk in pd.read_csv(
    CX,
    sep="\t",
    header=None,
    names=cols,
    dtype=dtype,
    chunksize=500000
):

    for ch,b in chunk.groupby(
        "chrom",sort=False
    ):

        if ch not in {"1","2","3","4","5"}:
            continue

        ch=int(ch)

        if cur is not None and ch!=cur:

            assert cur not in seen

            results.append(
                aggregate(
                    cur,
                    pd.concat(
                        parts,
                        ignore_index=True
                    )
                )
            )

            seen.add(cur)
            parts=[]

        cur=ch

        parts.append(b.copy())

if parts:

    assert cur not in seen

    results.append(
        aggregate(
            cur,
            pd.concat(
                parts,
                ignore_index=True
            )
        )
    )

    seen.add(cur)

assert seen==set(LENGTHS)

z=pd.concat(results,ignore_index=True)

assert len(z)==11*len(g)

assert not z.duplicated(
    ["gene","part"]
).any()

z.to_csv(
    OUT/"gene_architecture_long.tsv.gz",
    sep="\t",index=False,
    compression="gzip"
)

# ---------------------------------------------------
# 6. Construct one row per gene.
# ---------------------------------------------------

control_cols=[]
methyl_cols=[]

for c in CONTEXTS:

    control_cols.extend([
        f"{c}_density",
        f"{c}_d5_callable_sites",
        f"{c}_d5_callable_fraction",
        f"{c}_d5_mean_depth"
    ])

    methyl_cols.append(
        f"{c}_d5_weighted"
    )

feature_cols=[
    "interval_bp",
    "TE_fraction"
]+control_cols+methyl_cols

wide=z.set_index(
    ["gene","part"]
)[feature_cols].unstack("part")

wide.columns=[
    f"{part}__{feature}"
    for feature,part in wide.columns
]

wide=wide.reset_index()

x=g.merge(
    wide,
    on="gene",
    validate="one_to_one"
)

assert len(x)==len(g)
assert x.gene.is_unique

x.to_csv(
    OUT/"gene_architecture_wide.tsv.gz",
    sep="\t",index=False,
    compression="gzip"
)

# ---------------------------------------------------
# 7. Freeze feature groups.
# ---------------------------------------------------

genomic=[
    "WT_log2_TPM",
    "log_gene_length",
    "relative_position"
]

categorical=[
    "gene_class",
    "strand"
]

body_features=[
    f"body__{c}"
    for c in feature_cols
]

neighborhood_controls=[
    f"{p}__{c}"
    for p in PARTS
    if p!="body"
    for c in (
        ["interval_bp","TE_fraction"]
        +control_cols
    )
]

spatial={
    c:[
        f"{p}__{c}_d5_weighted"
        for p in PARTS
        if p!="body"
    ]
    for c in CONTEXTS
}

T0=(
    genomic
    +body_features
    +neighborhood_controls
)

T1=T0+sum(spatial.values(),[])

assert len(T1)==len(set(T1))
assert set(T1+categorical).issubset(x.columns)

groups=dict(
    T0_numeric=T0,
    categorical=categorical,
    T1_numeric=T1,
    spatial_CG=spatial["CG"],
    spatial_CHG=spatial["CHG"],
    spatial_CHH=spatial["CHH"]
)

for c in CONTEXTS:

    groups[f"T1_no{c}_numeric"]=[
        k for k in T1
        if k not in spatial[c]
    ]

(OUT/"feature_definitions.json").write_text(
    json.dumps(groups,indent=2)
)

# ---------------------------------------------------
# 8. Quality assessment.
# ---------------------------------------------------

rows=[]

for part in PARTS:

    q=z.loc[z.part==part]

    for c in CONTEXTS:

        a=q[f"{c}_d5_weighted"]

        rows.append(dict(
            part=part,
            context=c,
            regions=len(q),
            nonempty_intervals=int(
                (q.interval_bp>0).sum()
            ),
            callable_regions=int(
                a.notna().sum()
            ),
            callable_fraction=float(
                a.notna().mean()
            ),
            median_weighted_methylation=float(
                a.median()
            )
        ))

qc=pd.DataFrame(rows)

qc.to_csv(
    OUT/"region_QC.tsv",
    sep="\t",index=False
)

missingness=pd.DataFrame({
    "feature":T1,
    "missing_n":[
        int(x[c].isna().sum())
        for c in T1
    ],
    "missing_fraction":[
        float(x[c].isna().mean())
        for c in T1
    ]
})

missingness.to_csv(
    OUT/"feature_missingness.tsv",
    sep="\t",index=False
)

print("\n===== REGION QC =====")

print(
    qc.round(5).to_string(index=False)
)

print("\n===== POPULATION QC =====")

print("Basal expression eligible:",len(eligible))
print("Unique nuclear gene population:",len(x))
print("Excluded annotations:",len(missing))
print("Intervals:",len(z))
print("T0 numeric features:",len(T0))
print("T1 numeric features:",len(T1))
print("Categorical features:",len(categorical))

print("\n===== HIGHEST FEATURE MISSINGNESS =====")

print(
    missingness.sort_values(
        "missing_fraction",
        ascending=False
    ).head(15).to_string(index=False)
)

manifest=dict(
    expression_eligible=len(eligible),
    nuclear_population=len(x),
    annotation_excluded=len(missing),
    intervals=len(z),
    minimum_depth=5,
    interval_coordinates="BED half-open",
    flank_orientation="transcription-relative",
    bands=BANDS,
    methylome="WT SRR15859981",
    mutant_features_used=False,
    response_values_used=False,
    T0_numeric_features=len(T0),
    T1_numeric_features=len(T1),
    basal_histone_features_included=False,
    inputs={
        str(p.relative_to(ROOT)):checksum(p)
        for p in [
            GFF,CX,TE,
            RNA/"gene_filter.tsv",
            RNA/"gene_TPM.tsv"
        ]
    }
)

(OUT/"manifest.json").write_text(
    json.dumps(manifest,indent=2)
)

(OUT/"COMPLETE").touch()

print("\n===== L11H4A2 COMPLETE =====")
