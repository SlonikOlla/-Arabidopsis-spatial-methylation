import numpy as np
import pandas as pd

from pathlib import Path
from scipy.optimize import minimize_scalar

OUT = Path("L11E/model_recovery")

raw = pd.read_csv(
    "L11D/L11D_TE_family_signals.tsv",
    sep="\t",low_memory=False
)

ref = pd.read_csv(
    "L11E/L11D_TE_candidates.tsv",
    sep="\t",low_memory=False
)

KEY = ["TE_ID","chrom","part","start","end"]

assert len(raw)==93567
assert len(ref)==133
assert not raw.duplicated(KEY).any()
assert not ref.duplicated(KEY).any()

x = ref.merge(
    raw,on=KEY,
    suffixes=("","_raw"),
    validate="one_to_one"
)

print("Reference intervals:",len(ref))
print("Matched intervals:",len(x))

assert len(x)==len(ref)

def get(t,g,m):
    return x[
        [f"{t}_{g}_{m}_r1",
         f"{t}_{g}_{m}_r2"]
    ].to_numpy(dtype=float)

def calculate(A,AI,W,WI,pc,formula):

    with np.errstate(
        divide="ignore",invalid="ignore"
    ):

        am=A.mean(1)
        aim=AI.mean(1)
        wm=W.mean(1)
        wim=WI.mean(1)

        if formula=="absolute_log":
            return np.log2((am+pc)/(aim+pc))

        if formula=="delta_log":
            return np.log2(
                (am+pc)/(aim+pc)
            )-np.log2(
                (wm+pc)/(wim+pc)
            )

        if formula=="absolute_rep_log":
            return np.log2(
                (A+pc)/(AI+pc)
            ).mean(1)

        if formula=="delta_rep_log":
            return np.log2(
                (A+pc)/(AI+pc)
            ).mean(1)-np.log2(
                (W+pc)/(WI+pc)
            ).mean(1)

        if formula=="chip_logFC":
            return np.log2(
                (am+pc)/(wm+pc)
            )

        if formula=="absolute_log_chip":
            return np.log2(am+pc)

        if formula=="linear_chip":
            return am

        if formula=="linear_enrichment":
            return (am+pc)/(aim+pc)

        if formula=="linear_delta":
            return (
                (am+pc)/(aim+pc)
                -(wm+pc)/(wim+pc)
            )

        if formula=="log1p_enrichment_delta":
            return np.log2(
                1+am/(aim+pc)
            )-np.log2(
                1+wm/(wim+pc)
            )

        if formula=="chip_minus_input":
            return am-aim

        if formula=="delta_chip_minus_input":
            return (am-aim)-(wm-wim)

    raise ValueError(formula)

FORMULAS=[
    "absolute_log",
    "delta_log",
    "absolute_rep_log",
    "delta_rep_log",
    "chip_logFC",
    "absolute_log_chip",
    "linear_chip",
    "linear_enrichment",
    "linear_delta",
    "log1p_enrichment_delta",
    "chip_minus_input",
    "delta_chip_minus_input"
]

results=[]

for t in ["ML","YS"]:

    WI=get(t,"Col-0","INPUT")

    for target,g,mark in [
        (f"{t}_input_met1-3","met1-3","H3K27me3"),
        (f"{t}_input_ddcc","ddcc","H3K27me3"),
        (f"{t}_H3K27me3_WT","Col-0","H3K27me3"),
        (f"{t}_H3K9me2_WT","Col-0","H3K9me2")
    ]:

        if target not in x:
            continue

        W=get(t,"Col-0",mark)
        A=get(t,g,mark)
        AI=get(t,g,"INPUT")

        y=pd.to_numeric(
            x[target],errors="coerce"
        ).to_numpy()

        valid=np.isfinite(y)

        for formula in FORMULAS:

            def objective(logpc):

                pred=calculate(
                    A,AI,W,WI,
                    10**logpc,formula
                )

                if not np.isfinite(pred[valid]).all():
                    return 1e20

                return np.mean(
                    (pred[valid]-y[valid])**2
                )

            # Search a broad range before optimization.

            grid=np.linspace(-8,4,121)

            values=np.array([
                objective(v) for v in grid
            ])

            i=int(np.argmin(values))

            lo=grid[max(0,i-1)]
            hi=grid[min(len(grid)-1,i+1)]

            fit=minimize_scalar(
                objective,
                bounds=(lo,hi),
                method="bounded",
                options={"xatol":1e-13}
            )

            # Include conventional fixed pseudocounts.

            pcs=[
                10**fit.x,
                10**grid[i],
                0.001,0.01,0.1,
                0.5,1.,2.
            ]

            pc=min(
                pcs,
                key=lambda v:objective(np.log10(v))
            )

            pred=calculate(
                A,AI,W,WI,pc,formula
            )

            ok=valid&np.isfinite(pred)

            if ok.sum()!=valid.sum() or ok.sum()<2:
                continue

            err=pred[ok]-y[ok]

            correlation=(
                np.corrcoef(pred[ok],y[ok])[0,1]
                if np.std(pred[ok])>0
                and np.std(y[ok])>0
                else np.nan
            )

            results.append(dict(
                target=target,
                formula=formula,
                pseudocount=pc,
                n=int(ok.sum()),
                RMSE=np.sqrt(np.mean(err**2)),
                max_abs_error=np.max(np.abs(err)),
                correlation=correlation,
                exact_fraction=np.mean(
                    np.abs(err)<1e-8
                )
            ))

r=pd.DataFrame(results).sort_values(
    ["target","RMSE"]
)

r.to_csv(
    OUT/"normalization_recovery.tsv",
    sep="\t",index=False
)

best=r.groupby(
    "target",group_keys=False
).head(3)

print("\n===== BEST NORMALIZATION MATCHES =====")

print(best.to_string(index=False))

print("\n===== REFERENCE SIGNAL DISTRIBUTIONS =====")

for c in sorted(r.target.unique()):

    print(
        c,
        np.nanquantile(
            x[c],[0,.25,.5,.75,1]
        )
    )

print("\n===== NORMALIZATION RECOVERY COMPLETE =====")
