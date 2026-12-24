#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import pyBigWig

from scipy.stats import pearsonr,spearmanr

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

import sklearn

ROOT=Path.cwd()

ARCH=ROOT/"L11H/processed/L11H4A2_gene_architecture"

RNA=ROOT/(
    "L11H/processed/results/"
    "L11H3_gene_expression"
)

TRACKS=ROOT/"L11D/tracks"

TEFILE=ROOT/"L11D/L11D_TE_family_signals.tsv"

OUT=ROOT/"L11H/processed/L11H4C_prediction"

LENGTHS={
    1:30427671,
    2:19698289,
    3:23459830,
    4:18585056,
    5:26975502
}

ALPHA=100.
PC=.1
MIN_COVERAGE=.95

FILES={
    "H3K27me3_r1":
        "GSM5574952_ML_Col-0_H3K27me3_1.bw",
    "H3K27me3_r2":
        "GSM5574953_ML_Col-0_H3K27me3_2.bw",
    "H3K9me2_r1":
        "GSM5574960_ML_Col-0_H3K9me2_1.bw",
    "H3K9me2_r2":
        "GSM5574961_ML_Col-0_H3K9me2_2.bw",
    "INPUT_r1":
        "GSM5574964_ML_Col-0_INPUT_1.bw",
    "INPUT_r2":
        "GSM5574965_ML_Col-0_INPUT_2.bw"
}

def sha256(p):

    h=hashlib.sha256()

    with open(p,"rb") as f:

        for b in iter(
            lambda:f.read(2**20),b""
        ):
            h.update(b)

    return h.hexdigest()

assert (ARCH/"COMPLETE").is_file()

for f in FILES.values():

    assert (TRACKS/f).is_file(),f

assert not OUT.exists(),(
    "Existing output directory detected."
)

OUT.mkdir(parents=True)

print("===== SOFTWARE VERSIONS =====")

print("NumPy:",np.__version__)
print("Pandas:",pd.__version__)
print("scikit-learn:",sklearn.__version__)
print("pyBigWig:",pyBigWig.__version__)

# ----------------------------------------------
# 1. Load the frozen basal population.
# ----------------------------------------------

x=pd.read_csv(
    ARCH/"gene_architecture_wide.tsv.gz",
    sep="\t"
)

defs=json.loads(
    (ARCH/"feature_definitions.json").read_text()
)

assert len(x)==15761
assert x.gene.is_unique

x=x.sort_values(
    ["chrom","gene_start","gene_end","gene"]
).reset_index(drop=True)

assert set(x.chrom)==set(LENGTHS)

assert len(defs["T0_numeric"])==160
assert len(defs["T1_numeric"])==190

assert (
    x.gene_start<x.gene_end
).all()

print("\n===== FROZEN NUCLEAR POPULATION =====")

print(x.groupby("chrom").size())

# ----------------------------------------------
# 2. Extract exact basal histone signals.
# ----------------------------------------------

def chromosome_map(bw):

    chroms=bw.chroms()

    result={}

    for ch,L in LENGTHS.items():

        possible=[
            name for name,length in chroms.items()
            if name.lower().removeprefix("chr")==str(ch)
            and length==L
        ]

        assert len(possible)==1,(
            ch,L,possible,chroms
        )

        result[ch]=possible[0]

    return result

def extract(bw,cmap,df,start_col,end_col):

    means=np.full(len(df),np.nan)
    covers=np.zeros(len(df))

    for i,(ch,st,en) in enumerate(zip(
        df.chrom,
        df[start_col],
        df[end_col]
    )):

        ch=int(ch)
        st=int(st)
        en=int(en)

        assert 0<=st<en<=LENGTHS[ch]

        name=cmap[ch]

        m=bw.stats(
            name,st,en,
            type="mean",
            exact=True
        )[0]

        c=bw.stats(
            name,st,en,
            type="coverage",
            exact=True
        )[0]

        if m is not None:
            means[i]=m

        if c is not None:
            covers[i]=c

    assert (
        (covers>=0)&(covers<=1+1e-9)
    ).all()

    assert (
        means[np.isfinite(means)]>=0
    ).all()

    return means,covers

# Verify the aggregation against a deterministic
# sample from the original TE-body table.

original_cols=[
    "TE_ID","chrom","part","start","end"
]

for label in FILES:

    original_cols.extend([
        "ML_Col-0_"+label,
        "ML_Col-0_"+label+"_coverage"
    ])

te=pd.read_csv(
    TEFILE,
    sep="\t",
    usecols=original_cols
)

te=te.loc[te.part=="body"].copy()

assert len(te)==31189

te=te.sample(
    n=1000,
    random_state=20261220
).reset_index(drop=True)

hist=x[[
    "gene","chrom","gene_start","gene_end"
]].copy()

track_qc=[]
recovery_qc=[]

print("\n===== BASAL HISTONE EXTRACTION =====")

for label,filename in FILES.items():

    p=TRACKS/filename

    with pyBigWig.open(str(p)) as bw:

        cmap=chromosome_map(bw)

        tm,tc=extract(
            bw,cmap,te,"start","end"
        )

        gm,gc=extract(
            bw,cmap,x,
            "gene_start","gene_end"
        )

    original=te[
        "ML_Col-0_"+label
    ].to_numpy(dtype=float)

    original_cov=te[
        "ML_Col-0_"+label+"_coverage"
    ].to_numpy(dtype=float)

    good=(
        np.isfinite(tm)&
        np.isfinite(original)&
        (tc>=MIN_COVERAGE)&
        (original_cov>=MIN_COVERAGE)
    )

    assert good.sum()>=500,(
        label,int(good.sum())
    )

    corr=pearsonr(
        tm[good],
        original[good]
    ).statistic

    errors=np.abs(
        tm[good]-original[good]
    )

    # The high-coverage TE sample verifies that
    # the same tracks and signal scale are used.

    agreement=np.isclose(
        tm[good],
        original[good],
        rtol=.01,
        atol=1e-6
    ).mean()

    recovery_qc.append(dict(
        track=label,
        compared_TEs=int(good.sum()),
        pearson=corr,
        median_abs_error=float(
            np.median(errors)
        ),
        max_abs_error=float(errors.max()),
        fraction_matching_1percent=float(
            agreement
        )
    ))

    hist[label+"_raw"]=gm
    hist[label+"_coverage"]=gc

    hist[label]=np.where(
        gc>=MIN_COVERAGE,
        gm,
        np.nan
    )

    valid=np.isfinite(hist[label])

    track_qc.append(dict(
        track=label,
        file=filename,
        genes=len(hist),
        valid_genes=int(valid.sum()),
        valid_fraction=float(valid.mean()),
        median_coverage=float(np.median(gc)),
        median_signal=float(hist[label].median())
    ))

    print(
        label,
        "TE recovery Pearson:",
        round(corr,6),
        "matching fraction:",
        round(agreement,6),
        "valid genes:",
        int(valid.sum()),
        flush=True
    )

recovery=pd.DataFrame(recovery_qc)

recovery.to_csv(
    OUT/"histone_TE_recovery_QC.tsv",
    sep="\t",index=False
)

pd.DataFrame(track_qc).to_csv(
    OUT/"histone_track_QC.tsv",
    sep="\t",index=False
)

print("\n===== ORIGINAL SIGNAL RECOVERY QC =====")
print(recovery.to_string(index=False))

# Stop rather than silently accept a
# substantial change in the signal scale.

assert (
    recovery.pearson>=.99
).all(),(
    "Original TE signal recovery failed."
)

assert (
    recovery.fraction_matching_1percent>=.95
).all(),(
    "Original TE signal scale recovery failed."
)

# ----------------------------------------------
# 3. Replicate-specific input normalization.
# ----------------------------------------------

histone_cols=[]
histone_rep_qc=[]

for mark in ["H3K27me3","H3K9me2"]:

    rep_cols=[]

    for rep in [1,2]:

        c=f"{mark}_r{rep}"
        i=f"INPUT_r{rep}"

        e=f"WT_{mark}_enrichment_r{rep}"

        hist[e]=np.log2(
            (hist[c]+PC)/
            (hist[i]+PC)
        )

        rep_cols.append(e)

    q=hist[rep_cols].dropna()

    assert len(q)>0

    histone_rep_qc.append(dict(
        mark=mark,
        paired_genes=len(q),
        paired_fraction=len(q)/len(hist),
        pearson=pearsonr(
            q.iloc[:,0],q.iloc[:,1]
        ).statistic,
        spearman=spearmanr(
            q.iloc[:,0],q.iloc[:,1]
        ).statistic
    ))

    final=f"WT_{mark}_enrichment"

    # Require both biological replicates.
    # Missing enrichment is not treated as zero.

    hist[final]=hist[rep_cols].mean(
        axis=1,
        skipna=False
    )

    histone_cols.append(final)

hist.to_csv(
    OUT/"gene_basal_histone_signals.tsv.gz",
    sep="\t",index=False,
    compression="gzip"
)

hq=pd.DataFrame(histone_rep_qc)

hq.to_csv(
    OUT/"histone_replicate_QC.tsv",
    sep="\t",index=False
)

print("\n===== BASAL HISTONE REPLICATE QC =====")
print(hq.to_string(index=False))

x=x.merge(
    hist[["gene"]+histone_cols],
    on="gene",
    validate="one_to_one"
)

assert len(x)==15761

for col in histone_cols:

    print(
        col,
        "missing:",
        int(x[col].isna().sum())
    )

# ----------------------------------------------
# 4. Freeze model feature groups.
# ----------------------------------------------

CATS=defs["categorical"]

MODELS={
    "T0_noHist":
        defs["T0_numeric"],

    "T1_noHist":
        defs["T1_numeric"],

    "T0":
        defs["T0_numeric"]+histone_cols,

    "T1":
        defs["T1_numeric"]+histone_cols,

    "T1_noCG":
        defs["T1_noCG_numeric"]+histone_cols,

    "T1_noCHG":
        defs["T1_noCHG_numeric"]+histone_cols,

    "T1_noCHH":
        defs["T1_noCHH_numeric"]+histone_cols
}

assert len(MODELS["T0"])==162
assert len(MODELS["T1"])==192

for model,cols in MODELS.items():

    assert len(cols)==len(set(cols))

    assert set(cols+CATS).issubset(x.columns)

    forbidden=[
        c for c in cols
        if any(
            t in c.lower()
            for t in [
                "met1","ddcc","lfc",
                "pvalue","padj",
                "basemean","mutant"
            ]
        )
    ]

    assert not forbidden,forbidden

    assert not np.isinf(
        x[cols].to_numpy(dtype=float)
    ).any()

    print(
        model,
        "numeric features:",len(cols)
    )

(OUT/"frozen_feature_definitions.json").write_text(
    json.dumps(
        dict(
            models=MODELS,
            categorical=CATS,
            alpha=ALPHA
        ),
        indent=2
    )
)

x.to_csv(
    OUT/"frozen_basal_predictors.tsv.gz",
    sep="\t",index=False,
    compression="gzip"
)

# ----------------------------------------------
# 5. Attach response targets only after freezing.
# ----------------------------------------------

target_file=RNA/"gene_response_targets_QC.tsv"

YCOLS=[
    "met1_vs_ddcc_LFC",
    "met1_vs_WT_LFC",
    "ddcc_vs_WT_LFC"
]

r=pd.read_csv(
    target_file,
    sep="\t",
    usecols=[
        "gene",
        "eligible_basal_prediction"
    ]+YCOLS
)

assert r.gene.is_unique

assert set(x.gene).issubset(
    r.loc[
        r.eligible_basal_prediction,
        "gene"
    ]
)

x=x.merge(
    r[["gene"]+YCOLS],
    on="gene",
    validate="one_to_one"
)

assert len(x)==15761

assert np.isfinite(
    x[YCOLS].to_numpy()
).all()

# ----------------------------------------------
# 6. Leave-one-chromosome-out prediction.
# ----------------------------------------------

def encode_categories(train,test):

    enc=OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    a=enc.fit_transform(
        train[CATS].astype(str)
    )

    b=enc.transform(
        test[CATS].astype(str)
    )

    return a,b

def prepare(train,test,columns):

    imputer=SimpleImputer(
        strategy="median",
        add_indicator=True,
        keep_empty_features=True
    )

    a=imputer.fit_transform(
        train[columns].to_numpy(
            dtype=float
        )
    )

    b=imputer.transform(
        test[columns].to_numpy(
            dtype=float
        )
    )

    scaler=StandardScaler()

    a=scaler.fit_transform(a)
    b=scaler.transform(b)

    ca,cb=encode_categories(
        train,test
    )

    a=np.column_stack([a,ca])
    b=np.column_stack([b,cb])

    assert np.isfinite(a).all()
    assert np.isfinite(b).all()

    return a,b

def metrics(y,p):

    return dict(
        R2=r2_score(y,p),
        RMSE=np.sqrt(
            mean_squared_error(y,p)
        ),
        MAE=mean_absolute_error(y,p),
        Pearson=pearsonr(y,p).statistic,
        Spearman=spearmanr(y,p).statistic
    )

fold_rows=[]
pred_rows=[]

print("\n===== CHROMOSOME-HELD-OUT MODELING =====")

for ch in sorted(LENGTHS):

    train=x.loc[x.chrom!=ch].copy()
    test=x.loc[x.chrom==ch].copy()

    assert set(train.gene).isdisjoint(
        test.gene
    )

    Ytrain=train[YCOLS].to_numpy()

    Ytest=test[YCOLS].to_numpy()

    for model,cols in MODELS.items():

        A,B=prepare(
            train,test,cols
        )

        fit=Ridge(
            alpha=ALPHA,
            solver="cholesky",
            fit_intercept=True
        )

        # Multi-output Ridge is equivalent
        # to separate fits for these targets.

        fit.fit(A,Ytrain)

        pred=fit.predict(B)

        assert pred.shape==Ytest.shape

        for j,target in enumerate(YCOLS):

            y=Ytest[:,j]
            p=pred[:,j]

            q=metrics(y,p)

            fold_rows.append(dict(
                chromosome=ch,
                target=target,
                model=model,
                n_train=len(train),
                n_test=len(test),
                numeric_features=len(cols),
                encoded_features=A.shape[1],
                **q
            ))

            pred_rows.append(
                pd.DataFrame({
                    "gene":test.gene.to_numpy(),
                    "chrom":ch,
                    "start":
                        test.gene_start.to_numpy(),
                    "end":
                        test.gene_end.to_numpy(),
                    "target":target,
                    "model":model,
                    "observed":y,
                    "predicted":p
                })
            )

            print(
                f"chr{ch}",
                target,
                model,
                f"R2={q['R2']:.6f}",
                flush=True
            )

folds=pd.DataFrame(fold_rows)

oof=pd.concat(
    pred_rows,
    ignore_index=True
)

assert len(folds)==5*7*3

assert len(oof)==15761*7*3

assert not oof.duplicated(
    ["gene","target","model"]
).any()

folds.to_csv(
    OUT/"folds.tsv",
    sep="\t",index=False
)

oof.to_csv(
    OUT/"oof.tsv.gz",
    sep="\t",index=False,
    compression="gzip"
)

# ----------------------------------------------
# 7. Pooled held-out performance.
# ----------------------------------------------

rows=[]

for (target,model),q in oof.groupby(
    ["target","model"]
):

    assert len(q)==15761

    rows.append(dict(
        target=target,
        model=model,
        n=len(q),
        **metrics(
            q.observed.to_numpy(),
            q.predicted.to_numpy()
        )
    ))

summary=pd.DataFrame(rows)

summary.to_csv(
    OUT/"summary.tsv",
    sep="\t",index=False
)

print("\n===== POOLED OOF PERFORMANCE =====")

print(
    summary.round(6).to_string(index=False)
)

# ----------------------------------------------
# 8. Prespecified incremental comparisons.
# ----------------------------------------------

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

    "basal_histones_T0":
        ("T0","T0_noHist")
}

increment_rows=[]

for target in YCOLS:

    a=summary.loc[
        summary.target==target
    ].set_index("model")

    b=folds.loc[
        folds.target==target
    ].pivot(
        index="chromosome",
        columns="model",
        values="R2"
    )

    for name,(full,reduced) in PAIRS.items():

        delta=b[full]-b[reduced]

        increment_rows.append(dict(
            target=target,
            comparison=name,
            full_model=full,
            reduced_model=reduced,
            R2_full=a.loc[full,"R2"],
            R2_reduced=a.loc[reduced,"R2"],
            delta_R2=(
                a.loc[full,"R2"]-
                a.loc[reduced,"R2"]
            ),
            positive_chromosomes=int(
                (delta>0).sum()
            ),
            chr1=delta.loc[1],
            chr2=delta.loc[2],
            chr3=delta.loc[3],
            chr4=delta.loc[4],
            chr5=delta.loc[5]
        ))

increments=pd.DataFrame(
    increment_rows
)

increments.to_csv(
    OUT/"increments.tsv",
    sep="\t",index=False
)

print("\n===== INCREMENTAL PREDICTIVE VALUE =====")

print(
    increments.round(6).to_string(index=False)
)

print("\n===== PRIMARY TRANSCRIPTIONAL RESULT =====")

print(
    increments.loc[
        increments.target=="met1_vs_ddcc_LFC"
    ].round(6).to_string(index=False)
)

# ----------------------------------------------
# 9. Reproducibility manifest.
# ----------------------------------------------

manifest=dict(
    n_genes=len(x),
    chromosomes=sorted(LENGTHS),
    population="WT-expression-eligible nuclear genes",
    targets=YCOLS,
    primary_target=YCOLS[0],
    ridge_alpha=ALPHA,
    validation="leave-one-chromosome-out",
    preprocessing="training-fold only",
    histone_pseudocount=PC,
    histone_minimum_interval_coverage=MIN_COVERAGE,
    histone_aggregation="mean replicate log2 enrichment",
    histone_missingness="both replicates required",
    models={k:len(v) for k,v in MODELS.items()},
    heldout_model_target_evaluations=len(folds),
    mutant_predictors_used=False,
    versions=dict(
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        pyBigWig=pyBigWig.__version__
    ),
    inputs={
        str(p.relative_to(ROOT)):sha256(p)
        for p in [
            ARCH/"gene_architecture_wide.tsv.gz",
            ARCH/"feature_definitions.json",
            target_file,
            TEFILE
        ]+[
            TRACKS/f for f in FILES.values()
        ]
    }
)

(OUT/"manifest.json").write_text(
    json.dumps(manifest,indent=2)
)

(OUT/"COMPLETE").touch()

print("\n===== L11H4C PREDICTIVE MODELING COMPLETE =====")
