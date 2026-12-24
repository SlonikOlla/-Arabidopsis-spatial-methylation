#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT=Path("L11H/processed/L11H4C_prediction")
OUT=Path("L11H/processed/L11H4D_final_assessment")

assert (ROOT/"COMPLETE").is_file()

OUT.mkdir(parents=True,exist_ok=False)

NBOOT=5000
SIZES=[100000,500000,1000000]
SEED=20261220

rng=np.random.default_rng(SEED)

x=pd.read_csv(
    ROOT/"oof.tsv.gz",sep="\t"
)

assert len(x)==15761*7*3

assert not x.duplicated(
    ["gene","target","model"]
).any()

assert np.isfinite(
    x[["observed","predicted"]]
).all().all()

TARGETS=[
    "met1_vs_ddcc_LFC",
    "met1_vs_WT_LFC",
    "ddcc_vs_WT_LFC"
]

PAIRS={
    "spatial_methylation":
        ("T1","T0"),

    "unique_spatial_CG":
        ("T1","T1_noCG"),

    "unique_spatial_CHG":
        ("T1","T1_noCHG"),

    "unique_spatial_CHH":
        ("T1","T1_noCHH"),

    "spatial_without_histones":
        ("T1_noHist","T0_noHist"),

    "basal_histones":
        ("T0","T0_noHist")
}

# ---------------------------------------------
# 1. Prediction error decomposition
# ---------------------------------------------

rows=[]
extreme=[]

for (target,model),q in x.groupby(
    ["target","model"]
):

    q=q.copy()

    q["error"]=q.predicted-q.observed

    q["squared_error"]=q.error**2

    for ch,a in q.groupby("chrom"):

        e=a.error.to_numpy()

        sq=e**2

        ss=sq.sum()

        ordered=np.sort(sq)[::-1]

        n1=max(
            1,int(np.ceil(len(a)*.01))
        )

        n01=max(
            1,int(np.ceil(len(a)*.001))
        )

        train_mean=q.loc[
            q.chrom!=ch,"observed"
        ].mean()

        baseline_sse=np.sum(
            (a.observed-train_mean)**2
        )

        rows.append(dict(
            target=target,
            model=model,
            chromosome=ch,
            genes=len(a),

            observed_mean=a.observed.mean(),
            predicted_mean=a.predicted.mean(),

            mean_error=e.mean(),
            residual_variance=e.var(),

            RMSE=np.sqrt(sq.mean()),
            MAE=np.abs(e).mean(),

            observed_min=a.observed.min(),
            observed_max=a.observed.max(),

            predicted_min=a.predicted.min(),
            predicted_max=a.predicted.max(),

            maximum_absolute_error=
                np.abs(e).max(),

            top1percent_SSE_fraction=
                ordered[:n1].sum()/ss,

            top01percent_SSE_fraction=
                ordered[:n01].sum()/ss,

            SSE=ss,

            training_mean_baseline_SSE=
                baseline_sse,

            skill_vs_training_mean=
                1-ss/baseline_sse
        ))

        extreme.append(
            a.nlargest(
                20,"squared_error"
            )
        )

errors=pd.DataFrame(rows)

errors.to_csv(
    OUT/"error_decomposition.tsv",
    sep="\t",index=False
)

pd.concat(
    extreme,
    ignore_index=True
).to_csv(
    OUT/"extreme_predictions.tsv",
    sep="\t",index=False
)

print("===== ERROR DECOMPOSITION =====")

q=errors.loc[
    errors.model.isin(["T0","T1"])
]

cols=[
    "target",
    "model",
    "chromosome",
    "RMSE",
    "MAE",
    "mean_error",
    "maximum_absolute_error",
    "top1percent_SSE_fraction",
    "skill_vs_training_mean"
]

print(
    q[cols].round(5).to_string(index=False)
)

# Pooled skill relative to chromosome-specific
# training-set mean baselines.

pooled=errors.groupby(
    ["target","model"],
    as_index=False
)[[
    "SSE",
    "training_mean_baseline_SSE"
]].sum()

pooled["skill_vs_training_mean"]=(
    1-pooled.SSE/
    pooled.training_mean_baseline_SSE
)

pooled.to_csv(
    OUT/"training_mean_baseline.tsv",
    sep="\t",index=False
)

print("\n===== POOLED TRAINING MEAN BASELINE =====")

print(
    pooled.round(6).to_string(index=False)
)

# ---------------------------------------------
# 2. Recover the complete prediction matrices
# ---------------------------------------------

def target_matrix(target):

    q=x.loc[x.target==target].copy()

    meta=q[[
        "gene","chrom","start","end","observed"
    ]].drop_duplicates()

    assert len(meta)==15761
    assert meta.gene.is_unique

    pred=q.pivot(
        index="gene",
        columns="model",
        values="predicted"
    ).reset_index()

    z=meta.merge(
        pred,on="gene",
        validate="one_to_one"
    )

    assert len(z)==15761

    z=z.sort_values(
        ["chrom","start","gene"]
    ).reset_index(drop=True)

    return z

matrices={
    target:target_matrix(target)
    for target in TARGETS
}

base=matrices[TARGETS[0]]

for target,z in matrices.items():

    assert z.gene.equals(base.gene)

# ---------------------------------------------
# 3. Point estimates and descriptive
#    chromosome contributions
# ---------------------------------------------

rows=[]

for target,z in matrices.items():

    y=z.observed.to_numpy()

    sst=np.sum((y-y.mean())**2)

    for name,(full,reduced) in PAIRS.items():

        gain=(
            (y-z[reduced].to_numpy())**2
            -
            (y-z[full].to_numpy())**2
        )

        for ch in range(1,6):

            k=z.chrom.to_numpy()==ch

            rows.append(dict(
                target=target,
                comparison=name,
                chromosome=ch,
                genes=int(k.sum()),

                pooled_delta_R2_contribution=
                    gain[k].sum()/sst,

                SSE_improvement=
                    gain[k].sum()
            ))

contrib=pd.DataFrame(rows)

contrib.to_csv(
    OUT/"chromosome_contributions.tsv",
    sep="\t",index=False
)

print("\n===== CHROMOSOME CONTRIBUTIONS =====")

print(
    contrib.loc[
        contrib.comparison==
        "spatial_methylation"
    ].round(6).to_string(index=False)
)

# ---------------------------------------------
# 4. Paired spatial block bootstrap
# ---------------------------------------------
#
# Resample occupied genomic blocks separately
# within each chromosome.
#
# Hold all fitted predictions fixed.
#
# For each sampled block, retain every gene
# assigned to that block by its midpoint.
#
# Use the same block draws for all targets
# and model comparisons.

boot_rows=[]

original=pd.read_csv(
    ROOT/"increments.tsv",sep="\t"
)

for block_size in SIZES:

    print(
        "\n===== BOOTSTRAP",
        block_size,
        "bp =====",
        flush=True
    )

    meta=base[[
        "gene","chrom","start","end"
    ]].copy()

    meta["block"]=(
        ((meta.start+meta.end)//2)
        //block_size
    )

    block_keys=meta[[
        "chrom","block"
    ]].drop_duplicates().sort_values(
        ["chrom","block"]
    ).reset_index(drop=True)

    block_keys["block_index"]=np.arange(
        len(block_keys)
    )

    meta=meta.merge(
        block_keys,
        on=["chrom","block"],
        validate="many_to_one",
        sort=False
    )

    assert meta.gene.equals(base.gene)

    ix=meta.block_index.to_numpy()

    nblocks=len(block_keys)

    def sums(v):

        return np.bincount(
            ix,
            weights=np.asarray(v,dtype=float),
            minlength=nblocks
        )

    # One vector of block multiplicities
    # per bootstrap iteration.

    weights=np.zeros(
        (NBOOT,nblocks),
        dtype=np.int32
    )

    for ch in range(1,6):

        ids=block_keys.loc[
            block_keys.chrom==ch,
            "block_index"
        ].to_numpy()

        assert len(ids)>0

        weights[:,ids]=rng.multinomial(
            len(ids),
            np.full(
                len(ids),1/len(ids)
            ),
            size=NBOOT
        )

    block_counts=sums(
        np.ones(len(meta))
    )

    sample_n=weights@block_counts

    assert (sample_n>0).all()

    for target,z in matrices.items():

        y=z.observed.to_numpy()

        sy=weights@sums(y)

        sy2=weights@sums(y**2)

        sst=sy2-sy**2/sample_n

        assert (sst>0).all()

        original_sst=np.sum(
            (y-y.mean())**2
        )

        for name,(full,reduced) in PAIRS.items():

            gain=(
                (y-z[reduced].to_numpy())**2
                -
                (y-z[full].to_numpy())**2
            )

            point=gain.sum()/original_sst

            # Verify the original pooled increment.

            expected=original.loc[
                (original.target==target)&
                (original.full_model==full)&
                (original.reduced_model==reduced),
                "delta_R2"
            ]

            assert len(expected)==1

            assert abs(
                point-expected.iloc[0]
            )<1e-9

            values=(
                weights@sums(gain)
            )/sst

            lo,hi=np.quantile(
                values,[.025,.975]
            )

            boot_rows.append(dict(
                target=target,
                comparison=name,
                block_bp=block_size,
                occupied_blocks=nblocks,
                bootstrap_iterations=NBOOT,

                delta_R2=point,
                bootstrap_median=
                    np.median(values),

                CI95_low=lo,
                CI95_high=hi,

                fraction_positive=
                    np.mean(values>0)
            ))

boot=pd.DataFrame(boot_rows)

assert len(boot)==3*6*3

boot.to_csv(
    OUT/"spatial_bootstrap.tsv",
    sep="\t",index=False
)

print("\n===== PRIMARY 500KB BOOTSTRAP =====")

print(
    boot.loc[
        (boot.block_bp==500000)&
        (boot.target==TARGETS[0])
    ].round(6).to_string(index=False)
)

print("\n===== SPATIAL METHYLATION SENSITIVITY =====")

print(
    boot.loc[
        boot.comparison=="spatial_methylation"
    ].round(6).to_string(index=False)
)

# ---------------------------------------------
# 5. Reproducibility manifest
# ---------------------------------------------

manifest=dict(
    genes=15761,
    targets=TARGETS,
    comparisons=PAIRS,
    iterations=NBOOT,
    block_sizes=SIZES,
    primary_block_size=500000,
    seed=SEED,
    block_assignment="gene midpoint",
    bootstrap="paired within-chromosome blocks",
    models_refitted=False,
    genes_excluded=False,
    original_point_estimates_verified=True
)

(OUT/"manifest.json").write_text(
    json.dumps(manifest,indent=2)
)

(OUT/"COMPLETE").touch()

print("\n===== L11H4D COMPLETE =====")
