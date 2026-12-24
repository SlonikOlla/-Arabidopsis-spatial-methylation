import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler, OneHotEncoder
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    r2_score, mean_squared_error
)
from scipy.stats import spearmanr

ROOT = Path(".")
OUT = ROOT/"L11E/L11G5G_full_population"
SRC = ROOT/"L11E/model_recovery/spatial/analyze_fast_full_population.py"

DISTANCE = (
    ROOT/"L11E/WGBS/processed/"
    "L11F_WT_distance_methylation.tsv.gz"
)

assert SRC.is_file()
assert DISTANCE.is_file()

SCREEN = Path(
    "L11E/model_recovery/"
    "L11D_TE_screen_all_population.tsv"
)

assert SCREEN.is_file()

print("SCREEN:",SCREEN,flush=True)

# Reuse the original WT feature construction.
# Stop before original model fitting.

source = SRC.read_text()
marker = "\nrows=[];pred=[]"

assert source.count(marker)==1

prefix = source.split(marker)[0]

assert not OUT.exists()

sys.argv = [
    str(SRC),
    "--screen",str(SCREEN),
    "--distance",str(DISTANCE),
    "--out",str(OUT)
]

namespace = {
    "__name__":"__main__",
    "__file__":str(SRC)
}

exec(compile(prefix,str(SRC),"exec"),namespace)

x = namespace["x"].copy()
bm = namespace["bm"]
old_models = namespace["models"]
fm = namespace["fm"]

assert len(x)==31189
assert x.TE_ID.is_unique

allm = sum(fm.values(),[])

# Controls held constant across all comparisons.

p1 = old_models["neighborhood_control"]
p0 = [c for c in p1 if c not in bm]
p2 = old_models["neighborhood_full"]

models = {
    "P0":p0,
    "P1":p1,
    "P2":p2,
    "P2_noCG":[
        c for c in p2
        if not (c in allm and "_CG_" in c)
    ],
    "P2_noCHG":[
        c for c in p2
        if not (c in allm and "_CHG_" in c)
    ],
    "P2_noCHH":[
        c for c in p2
        if not (c in allm and "_CHH_" in c)
    ]
}

for name,cols in models.items():
    assert len(cols)==len(set(cols))
    print(name,"numeric features",len(cols))

import json

(OUT/"feature_definitions.json").write_text(
    json.dumps(models,indent=2)
)

# Existing normalized responses are already
# mutant minus WT, verified against all
# 133 reference intervals.

targets = {}

for tissue in ["ML","YS"]:

    met = x[f"{tissue}_input_met1-3"].to_numpy()
    dd = x[f"{tissue}_input_ddcc"].to_numpy()

    assert np.isfinite(met).all()
    assert np.isfinite(dd).all()

    targets[(tissue,"met1")] = met
    targets[(tissue,"ddcc")] = dd
    targets[(tissue,"difference")] = met-dd

    print(
        tissue,
        "met1 response quantiles",
        np.quantile(met,[0,.01,.5,.99,1]),
        flush=True
    )

    print(
        tissue,
        "ddcc response quantiles",
        np.quantile(dd,[0,.01,.5,.99,1]),
        flush=True
    )

folds = []
predictions = []

for ch in range(1,6):

    train = x.chrom.to_numpy()!=ch
    test = ~train

    enc = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    C = enc.fit_transform(
        x.loc[train,["family_label"]]
    )
    D = enc.transform(
        x.loc[test,["family_label"]]
    )

    for name,cols in models.items():

        im = SimpleImputer(
            strategy="median",
            add_indicator=True
        )

        A = im.fit_transform(x.loc[train,cols])
        B = im.transform(x.loc[test,cols])

        sc = StandardScaler()

        A = sc.fit_transform(A)
        B = sc.transform(B)

        A = np.column_stack([A,C])
        B = np.column_stack([B,D])

        for (tissue,target),y in targets.items():

            model = Ridge(
                alpha=100,
                fit_intercept=True,
                solver="cholesky"
            )

            model.fit(A,y[train])
            q = model.predict(B)
            z = y[test]

            folds.append({
                "model":name,
                "chrom":ch,
                "tissue":tissue,
                "target":target,
                "n":len(z),
                "R2":r2_score(z,q),
                "RMSE":mean_squared_error(z,q)**.5,
                "rho":spearmanr(z,q).statistic
            })

            predictions.append(pd.DataFrame({
                "model":name,
                "chrom":ch,
                "tissue":tissue,
                "target":target,
                "TE_ID":x.loc[test,"TE_ID"].to_numpy(),
                "start":x.loc[test,"start"].to_numpy(),
                "observed":z,
                "predicted":q
            }))

    print("CHROMOSOME",ch,"PASS",flush=True)

f = pd.DataFrame(folds)

assert len(f)==180

f.to_csv(
    OUT/"folds.tsv",sep="\t",index=False
)

summary = f.groupby(
    ["tissue","target","model"]
)[["R2","RMSE","rho"]].mean().reset_index()

summary.to_csv(
    OUT/"summary.tsv",sep="\t",index=False
)

oof = pd.concat(predictions,ignore_index=True)

assert len(oof)==31189*6*6

assert not oof.duplicated([
    "tissue","target","model","TE_ID"
]).any()

oof.to_csv(
    OUT/"oof.tsv.gz",sep="\t",index=False
)

wide = summary.pivot(
    index=["tissue","target"],
    columns="model",values="R2"
)

delta = pd.DataFrame({
    "body_increment":wide.P1-wide.P0,
    "spatial_increment":wide.P2-wide.P1,
    "unique_spatial_CG":wide.P2-wide.P2_noCG,
    "unique_spatial_CHG":wide.P2-wide.P2_noCHG,
    "unique_spatial_CHH":wide.P2-wide.P2_noCHH
})

delta.to_csv(OUT/"increments.tsv",sep="\t")

print("\n===== MODEL PERFORMANCE =====")
print(wide.to_string())

print("\n===== FEATURE CONTRIBUTIONS =====")
print(delta.to_string())

# Save input and software provenance.

import hashlib
import sklearn
import scipy

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8388608),b""):
            h.update(b)
    return h.hexdigest()

manifest = {
    "screen":str(SCREEN),
    "distance":str(DISTANCE),
    "input_sha256":{
        str(p):sha(p)
        for p in [SCREEN,DISTANCE,SRC,Path(__file__)]
    },
    "ridge_alpha":100,
    "n_TE":len(x),
    "numpy":np.__version__,
    "pandas":pd.__version__,
    "sklearn":sklearn.__version__,
    "scipy":scipy.__version__
}

(OUT/"manifest.json").write_text(
    json.dumps(manifest,indent=2)
)

(OUT/"COMPLETE").touch()

print("\nL11G5C PROSPECTIVE MODEL PASS")
