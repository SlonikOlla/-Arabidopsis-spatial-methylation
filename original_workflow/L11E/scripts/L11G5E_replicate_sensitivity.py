import sys
import json
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler, OneHotEncoder
)
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

OUT = Path("L11E/L11G5E_replicate_sensitivity")

PREVIOUS = Path("L11E/L11G5C_prospective")

SRC = Path("L11E/scripts/L11G5C_prospective.py")

assert (PREVIOUS/"COMPLETE").is_file()
assert not OUT.exists()

# Reuse the validated WT feature construction,
# without executing the previous modeling loop.

source = SRC.read_text()

marker = "\nfolds = []"

assert source.count(marker)==1

prefix = source.split(marker)[0]

old = 'OUT = ROOT/"L11E/L11G5C_prospective"'
new = 'OUT = ROOT/"L11E/L11G5E_replicate_sensitivity"'

assert prefix.count(old)==1

prefix = prefix.replace(old,new)

ns = {
    "__name__":"__main__",
    "__file__":str(SRC)
}

exec(compile(prefix,str(SRC),"exec"),ns)

x = ns["x"].copy().reset_index(drop=True)

models = {
    k:ns["models"][k]
    for k in ["P1","P2","P2_noCG"]
}

assert len(x)==31133
assert x.TE_ID.is_unique

# Load only the necessary replicate-level signals.

KEY = ["TE_ID","chrom","part","start","end"]

cols = KEY.copy()

for tissue in ["ML","YS"]:
    for g in ["Col-0","met1-3","ddcc"]:
        for r in [1,2]:
            for mark in ["H3K27me3","INPUT"]:
                cols.append(
                    f"{tissue}_{g}_{mark}_r{r}"
                )

raw = pd.read_csv(
    "L11D/L11D_TE_family_signals.tsv",
    sep="\t",usecols=cols
)

raw = raw.query('part=="body"')

assert raw.TE_ID.is_unique

raw = raw.set_index("TE_ID").reindex(x.TE_ID)

assert raw.chrom.notna().all()

for k in ["chrom","start","end"]:
    assert np.array_equal(
        raw[k].to_numpy(),
        x[k].to_numpy()
    )

def enrichment(t,g,r):

    chip = raw[
        f"{t}_{g}_H3K27me3_r{r}"
    ].to_numpy()

    inp = raw[
        f"{t}_{g}_INPUT_r{r}"
    ].to_numpy()

    return np.log2(
        (chip+0.1)/(inp+0.1)
    )

E = {
    (t,g,r):enrichment(t,g,r)
    for t in ["ML","YS"]
    for g in ["Col-0","met1-3","ddcc"]
    for r in [1,2]
}

assert all(
    np.isfinite(v).all()
    for v in E.values()
)

def mean_enrichment(t,g):
    return (
        E[t,g,1]+E[t,g,2]
    )/2

assert np.allclose(
    mean_enrichment("ML","Col-0"),
    x["ML_H3K27me3_WT"]
)

for t in ["ML","YS"]:
    for g in ["met1-3","ddcc"]:

        assert np.allclose(
            mean_enrichment(t,g)
            -mean_enrichment(t,"Col-0"),
            x[f"{t}_input_{g}"]
        )

configs = {
    "original":(None,None,False),
    "cross_A":(1,2,False),
    "cross_B":(2,1,False),
    "no_K27":(None,None,True)
}

folds = []
predictions = []

for config,(pr,rr,omit) in configs.items():

    print(
        "\n===== CONFIGURATION",
        config,"=====",flush=True
    )

    xx = x.copy()

    if pr is not None:

        xx["ML_H3K27me3_WT"] = (
            E["ML","Col-0",pr]
        )

    targets = {}

    for t in ["ML","YS"]:

        wt = (
            mean_enrichment(t,"Col-0")
            if rr is None
            else E[t,"Col-0",rr]
        )

        met = mean_enrichment(t,"met1-3")
        dd = mean_enrichment(t,"ddcc")

        targets[t,"met1"] = met-wt
        targets[t,"ddcc"] = dd-wt
        targets[t,"difference"] = met-dd

    for ch in range(1,6):

        train = xx.chrom.to_numpy()!=ch
        test = ~train

        enc = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

        C = enc.fit_transform(
            xx.loc[train,["family_label"]]
        )

        D = enc.transform(
            xx.loc[test,["family_label"]]
        )

        for model,cols0 in models.items():

            cols = [
                c for c in cols0
                if not (
                    omit and c=="ML_H3K27me3_WT"
                )
            ]

            imp = SimpleImputer(
                strategy="median",
                add_indicator=True
            )

            A = imp.fit_transform(
                xx.loc[train,cols]
            )

            B = imp.transform(
                xx.loc[test,cols]
            )

            sc = StandardScaler()

            A = sc.fit_transform(A)
            B = sc.transform(B)

            A = np.column_stack([A,C])
            B = np.column_stack([B,D])

            for (t,target),y in targets.items():

                fit = Ridge(
                    alpha=100,
                    fit_intercept=True,
                    solver="cholesky"
                )

                fit.fit(A,y[train])

                q = fit.predict(B)
                z = y[test]
                e = z-q

                folds.append(dict(
                    configuration=config,
                    tissue=t,
                    target=target,
                    model=model,
                    chrom=ch,
                    n=len(z),
                    R2=r2_score(z,q),
                    MSE=np.mean(e*e),
                    rho=spearmanr(z,q).statistic,
                    mean_observed=np.mean(z),
                    mean_predicted=np.mean(q),
                    mean_error=np.mean(e),
                    error_sd=np.std(e),
                    observed_sd=np.std(z)
                ))

                predictions.append(
                    pd.DataFrame(dict(
                        configuration=config,
                        tissue=t,
                        target=target,
                        model=model,
                        chrom=ch,
                        TE_ID=xx.loc[
                            test,"TE_ID"
                        ].to_numpy(),
                        start=xx.loc[
                            test,"start"
                        ].to_numpy(),
                        observed=z,
                        predicted=q
                    ))
                )

        print("CHROMOSOME",ch,"PASS",flush=True)

f = pd.DataFrame(folds)

assert len(f)==360

f.to_csv(
    OUT/"folds.tsv",
    sep="\t",index=False
)

summary = f.groupby(
    ["configuration","tissue","target","model"]
)[["R2","MSE","rho"]].mean().reset_index()

summary.to_csv(
    OUT/"summary.tsv",
    sep="\t",index=False
)

wide = summary.pivot(
    index=["configuration","tissue","target"],
    columns="model",values="R2"
)

wide["spatial_increment"] = wide.P2-wide.P1
wide["CG_increment"] = wide.P2-wide.P2_noCG

wide.to_csv(
    OUT/"increments.tsv",
    sep="\t"
)

# Exact reproduction of original model performance.

old = pd.read_csv(
    PREVIOUS/"folds.tsv",sep="\t"
)

old = old.loc[
    old.model.isin(models)
]

a = f.query(
    'configuration=="original"'
)

q = a.merge(
    old,
    on=["tissue","target","model","chrom"],
    suffixes=("_new","_old"),
    validate="one_to_one"
)

assert len(q)==90

error = np.abs(
    q.R2_new-q.R2_old
).max()

print(
    "Original fold reproduction max error",
    error
)

assert error<1e-8

oof = pd.concat(
    predictions,ignore_index=True
)

assert len(oof)==31133*4*2*3*3

assert not oof.duplicated([
    "configuration","tissue",
    "target","model","TE_ID"
]).any()

oof.to_csv(
    OUT/"oof.tsv.gz",sep="\t",index=False
)

print("\n===== REPLICATE SENSITIVITY RESULTS =====")

print(wide.to_string())

print("\n===== CHROMOSOME 3 CALIBRATION =====")

print(
    f.query(
        'chrom==3 and model=="P2"'
    )[[
        "configuration","tissue","target",
        "R2","mean_observed","mean_predicted",
        "mean_error","error_sd","observed_sd"
    ]].to_string(index=False)
)

(OUT/"manifest.json").write_text(
    json.dumps(dict(
        n_TE=len(x),
        ridge_alpha=100,
        pseudocount=0.1,
        configurations=configs,
        models=models,
        original_fold_max_error=float(error)
    ),indent=2)
)

(OUT/"COMPLETE").touch()

print("\nL11G5E REPLICATE SENSITIVITY PASS")
