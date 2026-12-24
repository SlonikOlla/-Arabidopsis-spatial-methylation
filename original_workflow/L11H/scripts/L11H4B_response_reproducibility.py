
from pathlib import Path
from itertools import combinations,permutations
import json

import numpy as np
import pandas as pd

from scipy.stats import pearsonr,spearmanr

ROOT=Path(
    "L11H/processed/results/"
    "L11H3_gene_expression"
)

OUT=Path(
    "L11H/processed/"
    "L11H4B_response_reproducibility"
)

OUT.mkdir(parents=True,exist_ok=False)

r=pd.read_csv(
    ROOT/"gene_response_targets_QC.tsv",
    sep="\t"
)

n=pd.read_csv(
    ROOT/"normalized_gene_counts.tsv",
    sep="\t"
)

assert r.gene.is_unique
assert n.gene.is_unique

r=r.loc[
    r.eligible_basal_prediction
].copy()

assert len(r)==15841

x=r.merge(
    n,
    on="gene",
    how="left",
    validate="one_to_one"
)

assert len(x)==15841

GROUPS={
    "WT":[
        "SRR15859987",
        "SRR15859988",
        "SRR15859989"
    ],
    "ddcc":[
        "SRR15859990",
        "SRR15859991",
        "SRR15859992"
    ],
    "met1":[
        "SRR15859993",
        "SRR15859994",
        "SRR15859995"
    ]
}

sample_cols=sum(GROUPS.values(),[])

assert np.isfinite(
    x[sample_cols].to_numpy()
).all()

assert (
    x[sample_cols]>=0
).all().all()

CONTRASTS=[
    ("met1","ddcc"),
    ("met1","WT"),
    ("ddcc","WT")
]

def correlations(u,v):

    return dict(
        pearson=pearsonr(u,v).statistic,
        spearman=spearmanr(u,v).statistic
    )

rows=[]
target_rows=[]

for A,B in CONTRASTS:

    label=f"{A}_vs_{B}"

    target=x[
        label+"_LFC"
    ].to_numpy()

    for pc in [.1,1.,5.]:

        # All nine possible single-replicate
        # contrasts for each genotype comparison.

        profiles={}

        for i,a in enumerate(GROUPS[A]):

            for j,b in enumerate(GROUPS[B]):

                z=np.log2(
                    (x[a].to_numpy()+pc)/
                    (x[b].to_numpy()+pc)
                )

                profiles[(i,j)]=z

                target_rows.append(dict(
                    contrast=label,
                    pseudocount=pc,
                    replicate_A=i+1,
                    replicate_B=j+1,
                    n=len(x),
                    **correlations(z,target)
                ))

        # Compare only contrasts sharing no
        # biological sample within either genotype.

        for (i,j),(k,l) in combinations(
            profiles.keys(),2
        ):

            if i==k or j==l:
                continue

            u=profiles[(i,j)]
            v=profiles[(k,l)]

            rows.append(dict(
                contrast=label,
                pseudocount=pc,
                A_rep1=i+1,
                B_rep1=j+1,
                A_rep2=k+1,
                B_rep2=l+1,
                n=len(x),
                sign_agreement=float(
                    np.mean(np.sign(u)==np.sign(v))
                ),
                **correlations(u,v)
            ))

q=pd.DataFrame(rows)

q.to_csv(
    OUT/"independent_contrast_correlations.tsv",
    sep="\t",index=False
)

t=pd.DataFrame(target_rows)

t.to_csv(
    OUT/"replicate_vs_DESeq2.tsv",
    sep="\t",index=False
)

summary=q.groupby(
    ["contrast","pseudocount"]
).agg(
    comparisons=("pearson","size"),
    pearson_min=("pearson","min"),
    pearson_median=("pearson","median"),
    pearson_max=("pearson","max"),
    spearman_min=("spearman","min"),
    spearman_median=("spearman","median"),
    spearman_max=("spearman","max"),
    sign_agreement_median=("sign_agreement","median")
).reset_index()

summary.to_csv(
    OUT/"reproducibility_summary.tsv",
    sep="\t",index=False
)

print("===== INDEPENDENT REPLICATE CONTRASTS =====")

print(summary.round(4).to_string(index=False))

print("\n===== REPLICATE CONTRASTS VS DESEQ2 =====")

target_summary=t.groupby(
    ["contrast","pseudocount"]
).agg(
    pearson_min=("pearson","min"),
    pearson_median=("pearson","median"),
    pearson_max=("pearson","max"),
    spearman_min=("spearman","min"),
    spearman_median=("spearman","median"),
    spearman_max=("spearman","max")
).reset_index()

print(
    target_summary.round(4).to_string(index=False)
)

target_summary.to_csv(
    OUT/"DESeq2_agreement_summary.tsv",
    sep="\t",index=False
)

# Additional check using mean profiles and
# independent permutations of the replicate order.
# These are descriptive rather than independent
# biological replication experiments.

rows=[]

for A,B in CONTRASTS:

    label=f"{A}_vs_{B}"

    a=x[GROUPS[A]].to_numpy()
    b=x[GROUPS[B]].to_numpy()

    for pc in [.1,1.,5.]:

        pooled=np.log2(
            (a.mean(axis=1)+pc)/
            (b.mean(axis=1)+pc)
        )

        target=x[label+"_LFC"].to_numpy()

        rows.append(dict(
            contrast=label,
            pseudocount=pc,
            **correlations(pooled,target)
        ))

p=pd.DataFrame(rows)

p.to_csv(
    OUT/"pooled_vs_DESeq2.tsv",
    sep="\t",index=False
)

print("\n===== POOLED CONTRAST VS DESEQ2 =====")

print(p.round(4).to_string(index=False))

manifest=dict(
    genes=len(x),
    population="WT basal eligible",
    normalization="DESeq2 length-corrected normalized counts",
    primary_pseudocount=1.,
    sensitivity_pseudocounts=[.1,5.],
    contrasts=[f"{a}_vs_{b}" for a,b in CONTRASTS],
    independent_pairs_per_configuration=18,
    primary_response="met1_vs_ddcc"
)

assert (
    summary.comparisons==18
).all()

(OUT/"manifest.json").write_text(
    json.dumps(manifest,indent=2)
)

(OUT/"COMPLETE").touch()

print("\n===== L11H4B COMPLETE =====")
