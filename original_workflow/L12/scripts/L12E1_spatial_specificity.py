#!/usr/bin/env python3

from pathlib import Path
import sys
import json
import hashlib

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

ROOT = Path.cwd()

FROZEN = ROOT / "L12/Arabidopsis_frozen_v1"

ORIGINAL = (
    FROZEN / "results/01_primary_chromatin"
)

SCREEN = (
    ROOT /
    "L11E/model_recovery/"
    "L11D_TE_screen_all_population.tsv"
)

DISTANCE = (
    ROOT /
    "L11E/WGBS/processed/"
    "L11F_WT_distance_methylation.tsv.gz"
)

SOURCE = (
    ROOT /
    "L11E/model_recovery/spatial/"
    "analyze_fast_full_population.py"
)

OUT = ROOT / "L12/results/L12E1_spatial_specificity"

ALPHA = 100
NBOOT = 5000
SEED = 20261222

CONTEXTS = ["CG", "CHG", "CHH"]

BANDS = [
    "0_250",
    "250_500",
    "500_1000",
    "1000_2000",
    "2000_5000"
]

for p in [
    SCREEN,
    DISTANCE,
    SOURCE,
    ORIGINAL / "feature_definitions.json",
    ORIGINAL / "folds.tsv",
    ORIGINAL / "oof.tsv.gz",
    ORIGINAL / "manifest.json"
]:
    assert p.is_file(), p

assert not OUT.exists(), (
    "Output directory already exists."
)

OUT.mkdir(parents=True)

def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(
            lambda: f.read(2**20), b""
        ):
            h.update(b)
    return h.hexdigest()

# -----------------------------------------------
# 1. Verify original input provenance.
# -----------------------------------------------

manifest_original = json.loads(
    (ORIGINAL / "manifest.json").read_text()
)

checks = []

for path, expected in (
    manifest_original["input_sha256"].items()
):
    p = Path(path)

    if not p.is_absolute():
        p = ROOT / p

    assert p.is_file(), p

    observed = sha256(p)

    assert observed == expected, (
        "Original input checksum mismatch", p
    )

    checks.append({
        "file": str(p),
        "sha256": observed,
        "status": "PASS"
    })

pd.DataFrame(checks).to_csv(
    OUT / "input_QC.tsv",
    sep="\t",
    index=False
)

print("===== ORIGINAL INPUT CHECKSUMS PASS =====")

# -----------------------------------------------
# 2. Reconstruct the original predictor matrix.
# -----------------------------------------------
#
# Execute feature construction only.
# Do not execute the original modeling loop.
#

source_text = SOURCE.read_text()

marker = "\nrows=[];pred=[]"

assert marker in source_text, (
    "Original feature construction boundary "
    "was not found."
)

prefix = source_text.split(marker, 1)[0]

namespace = {
    "__name__": "__main__"
}

old_argv = sys.argv.copy()

sys.argv = [
    str(SOURCE),
    "--screen", str(SCREEN),
    "--distance", str(DISTANCE),
    "--out", str(OUT)
]

try:
    exec(
        compile(prefix, str(SOURCE), "exec"),
        namespace
    )
finally:
    sys.argv = old_argv

x = namespace["x"].copy()

assert len(x) == 31189
assert x.TE_ID.is_unique

x = x.sort_values(
    ["chrom", "start", "TE_ID"]
).reset_index(drop=True)

defs = json.loads(
    (ORIGINAL /
     "feature_definitions.json").read_text()
)

P1 = defs["P1"]
P2 = defs["P2"]

assert len(P1) == 149
assert len(P2) == 179

assert set(P1).issubset(P2)
assert set(P2).issubset(x.columns)

print("===== ORIGINAL FEATURE MATRIX PASS =====")
print("TEs:", len(x))
print("P1 features:", len(P1))
print("P2 features:", len(P2))

# -----------------------------------------------
# 3. Construct read-weighted flank averages.
# -----------------------------------------------

parts = [
    f"{side}_{band}"
    for side in ["left", "right"]
    for band in BANDS
]

cols = ["TE_ID", "part"]

for c in CONTEXTS:
    cols.extend([
        f"{c}_d5_methylated_reads",
        f"{c}_d5_total_reads"
    ])

w = pd.read_csv(
    DISTANCE,
    sep="\t",
    usecols=cols
)

w = w.loc[w.part.isin(parts)].copy()

assert not w.duplicated(
    ["TE_ID", "part"]
).any()

assert set(w.TE_ID) == set(x.TE_ID)

average_cols = []
side_cols = []
aggregation_QC = []

def add_average(context, label, regions):

    mcol = f"{context}_d5_methylated_reads"
    tcol = f"{context}_d5_total_reads"

    q = w.loc[
        w.part.isin(regions)
    ]

    assert (q[mcol].dropna() >= 0).all()
    assert (q[tcol].dropna() >= 0).all()

    good = q[[mcol, tcol]].dropna()

    assert (
        good[mcol] <= good[tcol]
    ).all()

    a = q.groupby("TE_ID")[
        [mcol, tcol]
    ].sum(min_count=1)

    v = a[mcol] / a[tcol].where(
        a[tcol] > 0
    )

    name = f"{label}_{context}_weighted"

    x[name] = x.TE_ID.map(v)

    z = x[name].dropna()

    assert z.between(0, 1).all()

    aggregation_QC.append({
        "feature": name,
        "callable_TEs": len(z),
        "missing_TEs": int(
            x[name].isna().sum()
        ),
        "mean": z.mean(),
        "median": z.median()
    })

    return name

for c in CONTEXTS:

    average_cols.append(
        add_average(c, "flank_all", parts)
    )

    for side in ["left", "right"]:

        side_cols.append(
            add_average(
                c,
                f"flank_{side}",
                [
                    f"{side}_{b}"
                    for b in BANDS
                ]
            )
        )

qc = pd.DataFrame(aggregation_QC)

qc.to_csv(
    OUT / "flank_aggregation_QC.tsv",
    sep="\t",
    index=False
)

print("\n===== FLANK AGGREGATION QC =====")
print(qc.round(6).to_string(index=False))

MODELS = {
    "P1": P1,
    "Pavg": P1 + average_cols,
    "Pside": P1 + side_cols,
    "P2": P2
}

assert [
    len(v) for v in MODELS.values()
] == [149, 152, 155, 179]

(OUT / "feature_definitions.json").write_text(
    json.dumps(MODELS, indent=2)
)

# Preserve biological features for later
# interpretation without fitting new models.

bio_cols = [
    "TE_ID",
    "chrom",
    "start",
    "end",
    "family_label",
    "loglen",
    "position",
    "ML_H3K27me3_WT",
    "ML_H3K9me2_WT",
    "CG_d5_weighted",
    "CHG_d5_weighted",
    "CHH_d5_weighted"
] + average_cols + side_cols

x[bio_cols].to_csv(
    OUT / "TE_biological_features.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

# -----------------------------------------------
# 4. Define the two differential outcomes.
# -----------------------------------------------

for tissue in ["ML", "YS"]:

    x[f"{tissue}_response"] = (
        x[f"{tissue}_input_met1-3"]
        -
        x[f"{tissue}_input_ddcc"]
    )

    assert np.isfinite(
        x[f"{tissue}_response"]
    ).all()

# -----------------------------------------------
# 5. Chromosome-held-out prediction.
# -----------------------------------------------

fold_rows = []
pred_rows = []

for ch in range(1, 6):

    train = x.loc[x.chrom != ch]
    test = x.loc[x.chrom == ch]

    enc = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    C = enc.fit_transform(
        train[["family_label"]]
    )

    D = enc.transform(
        test[["family_label"]]
    )

    Y = train[
        ["ML_response", "YS_response"]
    ].to_numpy()

    for model, cols in MODELS.items():

        im = SimpleImputer(
            strategy="median",
            add_indicator=True
        )

        A = im.fit_transform(train[cols])
        B = im.transform(test[cols])

        scaler = StandardScaler()

        A = scaler.fit_transform(A)
        B = scaler.transform(B)

        A = np.column_stack([A, C])
        B = np.column_stack([B, D])

        assert np.isfinite(A).all()
        assert np.isfinite(B).all()

        fit = Ridge(
            alpha=ALPHA,
            fit_intercept=True,
            solver="cholesky"
        )

        fit.fit(A, Y)

        pred = fit.predict(B)

        for j, tissue in enumerate(
            ["ML", "YS"]
        ):

            y = test[
                f"{tissue}_response"
            ].to_numpy()

            p = pred[:, j]

            r2 = r2_score(y, p)

            fold_rows.append({
                "model": model,
                "chrom": ch,
                "tissue": tissue,
                "target": "difference",
                "n": len(y),
                "R2": r2,
                "RMSE": np.sqrt(
                    np.mean((y-p)**2)
                )
            })

            pred_rows.append(
                pd.DataFrame({
                    "model": model,
                    "chrom": ch,
                    "tissue": tissue,
                    "target": "difference",
                    "TE_ID": test.TE_ID.to_numpy(),
                    "start": test.start.to_numpy(),
                    "observed": y,
                    "predicted": p
                })
            )

            print(
                f"chr{ch}",
                tissue,
                model,
                f"R2={r2:.8f}",
                flush=True
            )

folds = pd.DataFrame(fold_rows)

oof = pd.concat(
    pred_rows,
    ignore_index=True
)

assert len(folds) == 40

assert len(oof) == 31189 * 4 * 2

assert not oof.duplicated(
    ["TE_ID", "model", "tissue"]
).any()

# -----------------------------------------------
# 6. Mandatory reproduction of P1 and P2.
# -----------------------------------------------

old = pd.read_csv(
    ORIGINAL / "oof.tsv.gz",
    sep="\t"
)

old = old.loc[
    (old.target == "difference")
    &
    old.model.isin(["P1", "P2"])
].copy()

new = oof.loc[
    oof.model.isin(["P1", "P2"])
].copy()

keys = [
    "TE_ID",
    "model",
    "chrom",
    "tissue",
    "target"
]

q = new.merge(
    old,
    on=keys,
    suffixes=("_new", "_old"),
    validate="one_to_one"
)

assert len(q) == 31189 * 2 * 2

observed_error = np.max(
    np.abs(
        q.observed_new-q.observed_old
    )
)

prediction_error = np.max(
    np.abs(
        q.predicted_new-q.predicted_old
    )
)

assert observed_error < 1e-10

assert prediction_error < 1e-7, (
    "Original model predictions were not reproduced.",
    prediction_error
)

reference_folds = pd.read_csv(
    ORIGINAL / "folds.tsv",
    sep="\t"
)

reference_folds = reference_folds.loc[
    (reference_folds.target == "difference")
    &
    reference_folds.model.isin(["P1", "P2"])
]

qf = folds.merge(
    reference_folds,
    on=[
        "model", "chrom",
        "tissue", "target"
    ],
    suffixes=("_new", "_old"),
    validate="one_to_one"
)

assert len(qf) == 20

fold_error = np.max(
    np.abs(qf.R2_new-qf.R2_old)
)

assert fold_error < 1e-9

print("\n===== ORIGINAL MODEL REPRODUCTION =====")

print("Observed maximum error:", observed_error)
print("Prediction maximum error:", prediction_error)
print("Fold R2 maximum error:", fold_error)
print("REPRODUCTION PASS")

pd.DataFrame([{
    "observed_max_abs_error": observed_error,
    "prediction_max_abs_error": prediction_error,
    "fold_R2_max_abs_error": fold_error,
    "status": "PASS"
}]).to_csv(
    OUT / "reproduction_QC.tsv",
    sep="\t",
    index=False
)

folds.to_csv(
    OUT / "folds.tsv",
    sep="\t",
    index=False
)

oof.to_csv(
    OUT / "oof.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

# -----------------------------------------------
# 7. Performance and incremental comparisons.
# -----------------------------------------------

summary = folds.groupby(
    ["tissue", "model"],
    as_index=False
).agg(
    mean_chromosome_R2=("R2", "mean"),
    mean_chromosome_RMSE=("RMSE", "mean")
)

pooled = []

for (tissue, model), a in oof.groupby(
    ["tissue", "model"]
):

    pooled.append({
        "tissue": tissue,
        "model": model,
        "pooled_R2": r2_score(
            a.observed, a.predicted
        )
    })

summary = summary.merge(
    pd.DataFrame(pooled),
    on=["tissue", "model"],
    validate="one_to_one"
)

summary.to_csv(
    OUT / "summary.tsv",
    sep="\t",
    index=False
)

print("\n===== MODEL PERFORMANCE =====")
print(summary.round(8).to_string(index=False))

PAIRS = {
    "average_vs_baseline": ("Pavg", "P1"),
    "side_vs_average": ("Pside", "Pavg"),
    "distance_vs_side": ("P2", "Pside"),
    "distance_vs_average": ("P2", "Pavg"),
    "total_spatial": ("P2", "P1")
}

rows = []

for tissue in ["ML", "YS"]:

    a = folds.loc[
        folds.tissue == tissue
    ].pivot(
        index="chrom",
        columns="model",
        values="R2"
    )

    for name, (full, reduced) in PAIRS.items():

        delta = a[full]-a[reduced]

        rows.append({
            "tissue": tissue,
            "comparison": name,
            "full_model": full,
            "reduced_model": reduced,
            "delta_R2": delta.mean(),
            "positive_chromosomes": int(
                (delta > 0).sum()
            ),
            **{
                f"chr{ch}": delta.loc[ch]
                for ch in range(1, 6)
            }
        })

inc = pd.DataFrame(rows)

inc.to_csv(
    OUT / "increments.tsv",
    sep="\t",
    index=False
)

print("\n===== INCREMENTAL PREDICTIVE VALUE =====")

print(inc.round(8).to_string(index=False))

# -----------------------------------------------
# 8. Paired spatial bootstrap.
#
# Primary estimand:
# arithmetic mean of chromosome-specific delta R2.
# -----------------------------------------------

rng = np.random.default_rng(SEED)

boot_rows = []

for block_bp in [
    100000,
    500000,
    1000000
]:

    print(
        "Bootstrap block size:",
        block_bp,
        flush=True
    )

    for tissue in ["ML", "YS"]:

        chrom_boot = {
            name: []
            for name in PAIRS
        }

        for ch in range(1, 6):

            a = oof.loc[
                (oof.chrom == ch)
                &
                (oof.tissue == tissue)
            ]

            meta = a[[
                "TE_ID", "start", "observed"
            ]].drop_duplicates()

            pred = a.pivot(
                index="TE_ID",
                columns="model",
                values="predicted"
            ).reset_index()

            z = meta.merge(
                pred,
                on="TE_ID",
                validate="one_to_one"
            )

            z = z.sort_values(
                ["start", "TE_ID"]
            ).reset_index(drop=True)

            _, ix = np.unique(
                z.start.to_numpy() // block_bp,
                return_inverse=True
            )

            nb = ix.max()+1

            def aggregate(v):

                return np.bincount(
                    ix,
                    weights=np.asarray(
                        v, dtype=float
                    ),
                    minlength=nb
                )

            weights = rng.multinomial(
                nb,
                np.full(nb, 1/nb),
                size=NBOOT
            )

            y = z.observed.to_numpy()

            n = weights @ aggregate(
                np.ones(len(y))
            )

            sy = weights @ aggregate(y)

            sst = (
                weights @ aggregate(y*y)
                - sy*sy/n
            )

            assert (sst > 0).all()

            for name, (full, reduced) in (
                PAIRS.items()
            ):

                gain = (
                    (y-z[reduced].to_numpy())**2
                    -
                    (y-z[full].to_numpy())**2
                )

                values = (
                    weights @ aggregate(gain)
                ) / sst

                point = gain.sum() / np.sum(
                    (y-y.mean())**2
                )

                expected = inc.loc[
                    (inc.tissue == tissue)
                    &
                    (inc.comparison == name),
                    f"chr{ch}"
                ].iloc[0]

                assert abs(
                    point-expected
                ) < 1e-9

                chrom_boot[name].append(values)

        for name in PAIRS:

            values = np.mean(
                chrom_boot[name],
                axis=0
            )

            point = inc.loc[
                (inc.tissue == tissue)
                &
                (inc.comparison == name),
                "delta_R2"
            ].iloc[0]

            lo, hi = np.quantile(
                values,
                [.025, .975]
            )

            boot_rows.append({
                "tissue": tissue,
                "comparison": name,
                "block_bp": block_bp,
                "iterations": NBOOT,
                "delta_R2": point,
                "CI95_low": lo,
                "CI95_high": hi,
                "fraction_positive": (
                    values > 0
                ).mean()
            })

boot = pd.DataFrame(boot_rows)

assert len(boot) == 30

boot.to_csv(
    OUT / "bootstrap.tsv",
    sep="\t",
    index=False
)

print("\n===== PRIMARY 500KB RESULTS =====")

print(
    boot.loc[
        boot.block_bp == 500000
    ].round(8).to_string(index=False)
)

print("\n===== DISTANCE-SPECIFIC CONTRIBUTION =====")

print(
    boot.loc[
        boot.comparison.isin([
            "distance_vs_average",
            "distance_vs_side"
        ])
    ].round(8).to_string(index=False)
)

# -----------------------------------------------
# 9. Record provenance.
# -----------------------------------------------

manifest = {
    "population": 31189,
    "ridge_alpha": ALPHA,
    "tissues": ["ML", "YS"],
    "target": "met1 minus ddcc H3K27me3",
    "primary_tissue": "ML",
    "primary_comparison": "P2 minus Pavg",
    "validation": "leave-one-chromosome-out",
    "estimand": "mean chromosome-level R2",
    "primary_block_bp": 500000,
    "bootstrap_iterations": NBOOT,
    "seed": SEED,
    "flank_averaging":
        "sum methylated reads / sum total reads",
    "minimum_cytosine_depth": 5,
    "original_models_reproduced": True,
    "original_snapshot_modified": False,
    "feature_counts": {
        k: len(v)
        for k, v in MODELS.items()
    },
    "inputs": {
        str(p.relative_to(ROOT)): sha256(p)
        for p in [SCREEN, DISTANCE, SOURCE]
    }
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

(OUT / "COMPLETE").touch()

print("\n===== L12E1 COMPLETE =====")
