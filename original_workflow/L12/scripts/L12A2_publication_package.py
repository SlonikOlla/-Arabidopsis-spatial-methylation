#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import shutil
import tarfile
import zipfile

import numpy as np
import pandas as pd

ROOT = Path.cwd()

FROZEN = ROOT / "L12/Arabidopsis_frozen_v1"

PUB = ROOT / "L12/Arabidopsis_publication_v1"

DATA = PUB / "source_data"

assert (FROZEN / "COMPLETE").is_file()
assert not PUB.exists(), "Publication directory already exists."

for d in [
    DATA,
    PUB / "figures/main",
    PUB / "figures/supplementary",
    PUB / "tables/main",
    PUB / "tables/supplementary",
    PUB / "manuscript",
    PUB / "references",
    PUB / "scripts"
]:
    d.mkdir(parents=True, exist_ok=True)

registry = []

def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()

def copy_file(src, dest):
    src = Path(src)
    dest = Path(dest)

    assert src.is_file(), src

    dest.parent.mkdir(
        parents=True, exist_ok=True
    )

    shutil.copy2(src, dest)

    assert sha256(src) == sha256(dest)

    registry.append({
        "source": str(src.relative_to(ROOT)),
        "destination": str(dest.relative_to(PUB)),
        "bytes": dest.stat().st_size,
        "sha256": sha256(dest)
    })

# -----------------------------------------------
# 1. Recover compact statistical result tables.
# -----------------------------------------------

print("===== PUBLICATION SOURCE TABLES =====")

for directory in sorted(
    (FROZEN / "results").iterdir()
):

    if not directory.is_dir():
        continue

    n = 0

    for p in sorted(directory.glob("*")):

        if not p.is_file():
            continue

        # Keep compact tables and metadata.
        # Large prediction matrices stay frozen.

        if p.suffix not in {
            ".tsv", ".csv", ".json", ".txt"
        }:
            continue

        if p.stat().st_size > 2 * 1024**2:
            continue

        copy_file(
            p,
            DATA / directory.name / p.name
        )

        n += 1

    print(directory.name, "files:", n)

# -----------------------------------------------
# 2. Recover methylome reconstruction summaries.
# -----------------------------------------------

print("\n===== METHYLOME SUMMARY RECOVERY =====")

WGBS = ROOT / "L11E/WGBS/processed"

methylome_dirs = [
    "L11G5A_three_way_callable",
    "L11G5B_regional_loss",
    "L11G3A_common_callable",
    "L11G3BE_regional_loss"
]

for name in methylome_dirs:

    p = WGBS / name

    if not p.is_dir():
        print("MISSING:", p)
        continue

    n = 0

    for f in sorted(p.glob("*")):

        if not f.is_file():
            continue

        if f.suffix not in {
            ".tsv", ".csv", ".json", ".txt"
        }:
            continue

        if f.stat().st_size > 5 * 1024**2:
            continue

        copy_file(
            f,
            DATA / "14_methylome_QC" /
            name / f.name
        )

        n += 1

    print(name, "files:", n)

# -----------------------------------------------
# 3. Recover external reconstruction QC.
# -----------------------------------------------

print("\n===== EXTERNAL VALIDATION RECOVERY =====")

external_candidates = [
    p for p in (ROOT / "L11I").rglob(
        "*L11I5*handoff*.tar.gz"
    )
    if p.is_file()
]

external_recovered = False

for archive in external_candidates:

    print("ARCHIVE:", archive)

    with tarfile.open(archive, "r:gz") as tf:

        for member in tf.getmembers():

            if not member.isfile():
                continue

            name = Path(member.name).name

            if name not in {
                "replicate_QC.tsv",
                "contrast_QC.tsv",
                "library_QC.tsv",
                "manifest.json"
            }:
                continue

            dest = (
                DATA /
                "15_external_reconstructed_QC" /
                name
            )

            dest.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with tf.extractfile(member) as src:
                dest.write_bytes(src.read())

            external_recovered = True

            registry.append({
                "source": (
                    str(archive.relative_to(ROOT))
                    + "::" + member.name
                ),
                "destination": str(
                    dest.relative_to(PUB)
                ),
                "bytes": dest.stat().st_size,
                "sha256": sha256(dest)
            })

            print("RECOVERED:", name)

if not external_recovered:

    print(
        "External reconstructed QC archive "
        "not found locally."
    )

    print(
        "This is a supplementary provenance gap, "
        "not a primary analysis failure."
    )

# -----------------------------------------------
# 4. Validate and summarize held-out predictions.
# -----------------------------------------------

print("\n===== CHROMATIN PREDICTION AUDIT =====")

c = pd.read_csv(
    FROZEN /
    "results/01_primary_chromatin/oof.tsv.gz",
    sep="\t"
)

assert len(c) == 1122804
assert c.TE_ID.nunique() == 31189

assert not c.duplicated([
    "TE_ID", "model", "tissue", "target"
]).any()

assert np.isfinite(
    c[["observed", "predicted"]]
).all().all()

print("Models:", c.model.unique())
print("Tissues:", c.tissue.unique())
print("Targets:", c.target.unique())

r = pd.read_csv(
    FROZEN /
    "results/11_transcription_prediction/oof.tsv.gz",
    sep="\t"
)

assert len(r) == 330981
assert r.gene.nunique() == 15761

def summarize(df, keys, filename):

    rows = []

    for labels, q in df.groupby(keys):

        y = q.observed.to_numpy()
        p = q.predicted.to_numpy()

        e = y - p

        sse = np.sum(e**2)
        sst = np.sum((y-y.mean())**2)

        rows.append({
            **dict(zip(keys, labels)),
            "n": len(q),
            "R2": 1-sse/sst,
            "RMSE": np.sqrt(np.mean(e**2)),
            "MAE": np.mean(np.abs(e)),
            "Pearson": np.corrcoef(y,p)[0,1],
            "observed_mean": y.mean(),
            "predicted_mean": p.mean(),
            "SSE": sse,
            "SST": sst
        })

    out = pd.DataFrame(rows)

    out.to_csv(
        DATA / filename,
        sep="\t",
        index=False
    )

    return out

cs = summarize(
    c,
    ["tissue", "target", "model"],
    "chromatin_recomputed_performance.tsv"
)

cf = summarize(
    c,
    ["tissue", "target", "model", "chrom"],
    "chromatin_recomputed_chromosome_performance.tsv"
)

rs = summarize(
    r,
    ["target", "model"],
    "transcription_recomputed_performance.tsv"
)

rf = summarize(
    r,
    ["target", "model", "chrom"],
    "transcription_recomputed_chromosome_performance.tsv"
)

assert len(cs) == 36
assert len(cf) == 180
assert len(rs) == 21
assert len(rf) == 105

assert (cs.n == 31189).all()
assert (rs.n == 15761).all()

print(cs.round(6).to_string(index=False))

# -----------------------------------------------
# 5. Create prediction density matrices.
# -----------------------------------------------
#
# Preserve every observation in a two-dimensional
# histogram for publication-quality density plots.
# No random subsampling or outlier exclusion.
#
# Common observed/predicted axes within each target.

print("\n===== PREDICTION DENSITY MATRICES =====")

def density_matrices(df, keys, name):

    rows = []
    edge_rows = []

    for labels, q in df.groupby(keys):

        if not isinstance(labels, tuple):
            labels = (labels,)

        vals = dict(zip(keys, labels))

        lo = min(
            q.observed.min(),
            q.predicted.min()
        )

        hi = max(
            q.observed.max(),
            q.predicted.max()
        )

        edges = np.linspace(lo, hi, 81)

        for model, a in q.groupby("model"):

            h, xe, ye = np.histogram2d(
                a.observed,
                a.predicted,
                bins=[edges, edges]
            )

            assert int(h.sum()) == len(a)

            ii, jj = np.where(h > 0)

            for i,j in zip(ii,jj):

                rows.append({
                    **vals,
                    "model": model,
                    "observed_bin": int(i),
                    "predicted_bin": int(j),
                    "count": int(h[i,j])
                })

        for i in range(len(edges)-1):

            edge_rows.append({
                **vals,
                "bin": i,
                "lower": edges[i],
                "upper": edges[i+1]
            })

    pd.DataFrame(rows).to_csv(
        DATA / f"{name}_density.tsv.gz",
        sep="\t",
        index=False
    )

    pd.DataFrame(edge_rows).to_csv(
        DATA / f"{name}_density_edges.tsv",
        sep="\t",
        index=False
    )

density_matrices(
    c, ["tissue", "target"], "chromatin"
)

density_matrices(
    r, ["target"], "transcription"
)

# -----------------------------------------------
# 6. Preserve RNA-seq PCA and replicate summaries.
# -----------------------------------------------

RNA = (
    FROZEN /
    "results/08_RNAseq_differential_expression"
)

for name in [
    "PCA_coordinates.tsv",
    "PCA_variance.tsv",
    "DE_summary.tsv",
    "replicate_QC.tsv",
    "sample_Pearson.tsv",
    "sample_Spearman.tsv",
    "response_integrity_QC.tsv"
]:

    assert (RNA/name).is_file(), name

# -----------------------------------------------
# 7. Recover basal spatial methylation summaries.
# -----------------------------------------------

print("\n===== BASAL SPATIAL ARCHITECTURE =====")

p = WGBS / "L11F_WT_distance_methylation.tsv.gz"

assert p.is_file()

cols = pd.read_csv(
    p, sep="\t", nrows=0
).columns.tolist()

wanted = [
    "TE_ID", "chrom", "part", "start", "end"
]

wanted += [
    f"{context}_d5_weighted"
    for context in ["CG", "CHG", "CHH"]
]

assert set(wanted).issubset(cols)

a = pd.read_csv(
    p, sep="\t", usecols=wanted
)

rows = []

for part, q in a.groupby("part"):

    for context in ["CG", "CHG", "CHH"]:

        v = q[f"{context}_d5_weighted"].dropna()

        rows.append({
            "region": part,
            "context": context,
            "intervals": len(q),
            "callable_intervals": len(v),
            "mean": v.mean(),
            "median": v.median(),
            "q25": v.quantile(.25),
            "q75": v.quantile(.75),
            "q10": v.quantile(.10),
            "q90": v.quantile(.90)
        })

pd.DataFrame(rows).to_csv(
    DATA / "TE_basal_spatial_profiles.tsv",
    sep="\t",
    index=False
)

print(
    pd.DataFrame(rows).round(6)
    .to_string(index=False)
)

# -----------------------------------------------
# 8. Preserve scientific decisions and provenance.
# -----------------------------------------------

for name in [
    "scientific_decisions.tsv",
    "release_manifest.json",
    "source_input_registry.tsv"
]:

    copy_file(
        FROZEN / "metadata" / name,
        DATA / "provenance" / name
    )

pd.DataFrame(registry).to_csv(
    DATA / "publication_source_registry.tsv",
    sep="\t",
    index=False
)

manifest = {
    "source_snapshot": "Arabidopsis_frozen_v1",
    "TE_population": 31189,
    "gene_population": 15761,
    "chromatin_predictions": len(c),
    "transcription_predictions": len(r),
    "external_reconstructed_QC_recovered":
        external_recovered,
    "models_refitted": False,
    "genes_or_TEs_excluded": False,
    "source_snapshot_modified": False
}

(DATA / "publication_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

# -----------------------------------------------
# 9. Table schemas for downstream figure creation.
# -----------------------------------------------

print("\n===== SOURCE TABLE SCHEMAS =====")

schemas = []

for p in sorted(DATA.rglob("*.tsv")):

    q = pd.read_csv(p, sep="\t")

    schemas.append({
        "file": str(p.relative_to(DATA)),
        "rows": len(q),
        "columns": len(q.columns),
        "column_names": ";".join(q.columns)
    })

pd.DataFrame(schemas).to_csv(
    DATA / "table_schemas.tsv",
    sep="\t",
    index=False
)

# -----------------------------------------------
# 10. Create uploadable compact publication package.
# -----------------------------------------------

archive = (
    ROOT /
    "L12/Arabidopsis_publication_source_data_v1.zip"
)

assert not archive.exists()

with zipfile.ZipFile(
    archive,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6
) as z:

    for p in sorted(DATA.rglob("*")):

        if p.is_file():

            z.write(
                p,
                arcname=str(p.relative_to(PUB))
            )

    z.write(
        ROOT / "L12/scripts/L12A2_publication_package.py",
        arcname="scripts/L12A2_publication_package.py"
    )

with zipfile.ZipFile(archive) as z:

    assert z.testzip() is None

print("\n===== PUBLICATION MANIFEST =====")
print(json.dumps(manifest, indent=2))

print("\n===== PUBLICATION PACKAGE =====")
print(archive)
print(
    "Archive size MB:",
    round(archive.stat().st_size/2**20, 3)
)
print("SHA256:", sha256(archive))

(PUB / "SOURCE_DATA_COMPLETE").touch()

print("\n===== L12A2 COMPLETE =====")
