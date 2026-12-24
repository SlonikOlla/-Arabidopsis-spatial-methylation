import json
import re
import numpy as np
import pandas as pd
import pyBigWig

from pathlib import Path
from scipy.stats import pearsonr,spearmanr

ROOT=Path("L11I")
OUT=ROOT/"processed/L11I3_signal_QC"
OUT.mkdir(exist_ok=True)

LENGTHS={
    1:30427671,
    2:19698289,
    3:23459830,
    4:18585056,
    5:26975502
}

# Use the entire frozen TE population.

te=pd.read_csv(
    "L11E/model_recovery/"
    "L11D_TE_screen_all_population.tsv",
    sep="\t",
    usecols=[
        "TE_ID","chrom","part","start",
        "end","family_label"
    ]
)

te=te.query('part=="body"').copy()

assert len(te)==31189
assert te.TE_ID.is_unique

te=te.sort_values(
    ["chrom","start","end"]
).reset_index(drop=True)

files=sorted(
    (ROOT/"processed/bigwig").glob("*.bigWig")
)

assert len(files)==6

signals=[]
headers=[]

for p in files:

    print("\n===== TRACK",p.name,"=====",flush=True)

    match=re.search(
        r"CHIP_(met1|drm2|rdd)_IP_R([12])",
        p.name
    )

    assert match,p.name

    genotype,replicate=match.groups()

    label=f"{genotype}_R{replicate}"

    bw=pyBigWig.open(str(p))

    assert bw.isBigWig()

    for ch,length in LENGTHS.items():
        assert bw.chroms()[f"Chr{ch}"]==length

    h=bw.header()

    headers.append(dict(
        sample=label,
        **h
    ))

    means=[]
    coverage=[]
    maxima=[]

    for ch,start,end in te[
        ["chrom","start","end"]
    ].itertuples(index=False,name=None):

        chrom=f"Chr{ch}"

        start=int(start)
        end=int(end)

        assert 0<=start<end<=LENGTHS[ch]

        m=bw.stats(
            chrom,start,end,
            type="mean",exact=True
        )[0]

        c=bw.stats(
            chrom,start,end,
            type="coverage",exact=True
        )[0]

        mx=bw.stats(
            chrom,start,end,
            type="max",exact=True
        )[0]

        means.append(
            np.nan if m is None else m
        )

        coverage.append(
            0. if c is None else c
        )

        maxima.append(
            np.nan if mx is None else mx
        )

    bw.close()

    means=np.asarray(means)
    coverage=np.asarray(coverage)
    maxima=np.asarray(maxima)

    te[label]=means
    te[label+"_coverage"]=coverage
    te[label+"_max"]=maxima

    # Quantify potential saturation at
    # the track's reported maximum.

    at_max=np.isclose(
        maxima,h["maxVal"]
    )

    print("TEs with signal:",np.isfinite(means).sum())

    print(
        "TEs with >=95% coverage:",
        (coverage>=.95).sum()
    )

    print(
        "Signal quantiles:",
        np.nanquantile(
            means,[0,.01,.25,.5,.75,.95,.99,1]
        )
    )

    print(
        "TEs reaching track maximum:",
        at_max.sum()
    )

    signals.append(label)

pd.DataFrame(headers).to_csv(
    OUT/"bigwig_headers.tsv",
    sep="\t",index=False
)

te.to_csv(
    OUT/"external_TE_signals.tsv.gz",
    sep="\t",index=False
)

# Replicate concordance using paired,
# adequately covered TE bodies.

results=[]

for genotype in ["met1","drm2","rdd"]:

    a=f"{genotype}_R1"
    b=f"{genotype}_R2"

    for chrom in ["all",1,2,3,4,5]:

        mask=(
            np.isfinite(te[a]) &
            np.isfinite(te[b]) &
            (te[a+"_coverage"]>=.95) &
            (te[b+"_coverage"]>=.95)
        )

        if chrom!="all":
            mask &= te.chrom==chrom

        x=te.loc[mask,a].to_numpy()
        y=te.loc[mask,b].to_numpy()

        assert len(x)>2

        nz=(x>0)&(y>0)

        results.append(dict(
            genotype=genotype,
            chrom=chrom,
            n=len(x),
            pearson=pearsonr(x,y).statistic,
            spearman=spearmanr(x,y).statistic,
            log_pearson=pearsonr(
                np.log2(x+0.1),
                np.log2(y+0.1)
            ).statistic,
            mean_R1=x.mean(),
            mean_R2=y.mean(),
            median_positive_ratio=(
                np.median(y[nz]/x[nz])
                if nz.any() else np.nan
            )
        ))

r=pd.DataFrame(results)

r.to_csv(
    OUT/"replicate_QC.tsv",
    sep="\t",index=False
)

print("\n===== REPLICATE CONCORDANCE =====")
print(r.to_string(index=False))

# Compare replicate-specific mutant contrasts
# descriptively, not as validated outcomes.

a,b="met1_R1","met1_R2"
c,d="drm2_R1","drm2_R2"

ok=np.ones(len(te),dtype=bool)

for k in [a,b,c,d]:
    ok &= (
        np.isfinite(te[k]) &
        (te[k+"_coverage"]>=.95)
    )

x=te.loc[ok]

print("\n===== EXPLORATORY CONTRAST AGREEMENT =====")

for pc in [.01,.1,1.]:

    contrast1=np.log2(
        (x[a]+pc)/(x[c]+pc)
    )

    contrast2=np.log2(
        (x[b]+pc)/(x[d]+pc)
    )

    print(
        "Pseudocount:",pc,
        "n:",len(x),
        "Pearson:",
        pearsonr(contrast1,contrast2).statistic,
        "Spearman:",
        spearmanr(contrast1,contrast2).statistic
    )

# Recover processing descriptions from GEO.

print("\n===== GEO PROCESSING METADATA =====")

soft=(
    ROOT/"metadata/GSE331299_family.soft"
).read_text()

records=re.split(
    r"(?m)^\^SAMPLE = ",soft
)

metadata=[]

for record in records[1:]:

    gsm=record.splitlines()[0].strip()

    if gsm not in {
        "GSM9743477","GSM9743478",
        "GSM9743479","GSM9743480",
        "GSM9743481","GSM9743482"
    }:
        continue

    metadata.append("\n"+gsm)

    for line in record.splitlines():

        if any(k in line for k in [
            "!Sample_data_processing",
            "!Sample_library_strategy",
            "!Sample_library_selection",
            "!Sample_extract_protocol_ch1",
            "!Sample_growth_protocol_ch1",
            "!Sample_description",
            "!Sample_characteristics_ch1",
            "!Sample_relation"
        ]):
            metadata.append(line)

text="\n".join(metadata)

print(text)

(OUT/"processing_metadata.txt").write_text(text)

(OUT/"manifest.json").write_text(
    json.dumps(dict(
        n_TE=len(te),
        tracks=signals,
        minimum_coverage=0.95,
        coordinate_system="BED 0-based half-open",
        exact_bigwig_statistics=True,
        contrast_status="Exploratory QC only"
    ),indent=2)
)

(OUT/"COMPLETE").touch()

print("\nL11I3 SIGNAL QC COMPLETE")
