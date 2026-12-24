#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import shutil
import csv
import datetime
import platform

import pandas as pd
import numpy as np

ROOT=Path.cwd()

OUT=ROOT/"L12/Arabidopsis_frozen_v1"

assert not OUT.exists(),(
    "Frozen directory already exists. "
    "Do not overwrite an existing release."
)

# -------------------------------------------------
# 1. Register final and historical analysis sources.
# -------------------------------------------------

SOURCES=[
    (
        "01_primary_chromatin",
        "L11E/L11G5G_full_population",
        "PRIMARY",
        True
    ),
    (
        "02_primary_chromatin_statistics",
        "L11E/L11G5G_statistical",
        "PRIMARY",
        True
    ),
    (
        "03_shared_WT_reference_sensitivity",
        "L11E/L11G5E_replicate_sensitivity",
        "SENSITIVITY",
        True
    ),
    (
        "04_chromatin_robustness_bootstrap",
        "L11E/L11G5F_final_bootstrap",
        "SENSITIVITY",
        True
    ),
    (
        "05_original_population_predictions",
        "L11E/L11G5C_prospective",
        "HISTORICAL",
        True
    ),
    (
        "06_original_population_statistics",
        "L11E/L11G5D_statistical",
        "HISTORICAL",
        True
    ),
    (
        "07_mechanistic_methylation_loss",
        "L11E/L11G3F_results",
        "SECONDARY",
        False
    ),
    (
        "08_RNAseq_differential_expression",
        "L11H/processed/results/L11H3_gene_expression",
        "SECONDARY",
        True
    ),
    (
        "09_RNAseq_response_reproducibility",
        "L11H/processed/L11H4B_response_reproducibility",
        "QC",
        True
    ),
    (
        "10_gene_methylation_architecture",
        "L11H/processed/L11H4A2_gene_architecture",
        "FEATURES",
        True
    ),
    (
        "11_transcription_prediction",
        "L11H/processed/L11H4C_prediction",
        "SECONDARY",
        True
    ),
    (
        "12_transcription_statistics",
        "L11H/processed/L11H4D_final_assessment",
        "SECONDARY",
        True
    ),
    (
        "13_external_chromatin_published_tracks",
        "L11I/processed/L11I3_signal_QC",
        "EXTERNAL_QC",
        False
    )
]

required_files={
    "L11E/L11G5G_full_population":[
        "folds.tsv",
        "summary.tsv",
        "increments.tsv",
        "oof.tsv.gz",
        "manifest.json"
    ],
    "L11E/L11G5G_statistical":[
        "bootstrap.tsv",
        "population_sensitivity.tsv"
    ],
    "L11H/processed/L11H4C_prediction":[
        "folds.tsv",
        "summary.tsv",
        "increments.tsv",
        "oof.tsv.gz",
        "frozen_feature_definitions.json"
    ],
    "L11H/processed/L11H4D_final_assessment":[
        "spatial_bootstrap.tsv",
        "error_decomposition.tsv",
        "training_mean_baseline.tsv"
    ]
}

print("===== SOURCE PREFLIGHT =====")

for name,source,role,required in SOURCES:

    p=ROOT/source

    print(
        role,
        name,
        "FOUND" if p.is_dir() else "MISSING"
    )

    if required:

        assert p.is_dir(),p
        assert (p/"COMPLETE").is_file(),p

    if p.is_dir():

        for f in required_files.get(source,[]):

            assert (p/f).is_file(),p/f

# -------------------------------------------------
# 2. Establish the frozen directory structure.
# -------------------------------------------------

for sub in [
    "results",
    "scripts",
    "metadata",
    "QC",
    "references",
    "figures/main",
    "figures/supplementary",
    "tables/main",
    "tables/supplementary",
    "manuscript"
]:

    (OUT/sub).mkdir(
        parents=True,
        exist_ok=False
    )

def checksum(p):

    h=hashlib.sha256()

    with p.open("rb") as f:

        for block in iter(
            lambda:f.read(2**20),b""
        ):

            h.update(block)

    return h.hexdigest()

registry=[]
missing=[]

def preserve(source,dest,role):

    source=Path(source)
    dest=Path(dest)

    assert source.is_file(),source

    dest.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(source,dest)

    a=checksum(source)
    b=checksum(dest)

    assert a==b

    registry.append(dict(
        role=role,
        original_path=str(
            source.relative_to(ROOT)
        ),
        frozen_path=str(
            dest.relative_to(OUT)
        ),
        bytes=dest.stat().st_size,
        sha256=b
    ))

# -------------------------------------------------
# 3. Preserve complete final result directories.
# -------------------------------------------------

print("\n===== FREEZE RESULT DIRECTORIES =====")

for name,source,role,required in SOURCES:

    p=ROOT/source

    if not p.is_dir():

        missing.append(dict(
            source=source,
            category=name,
            required=required
        ))

        continue

    before=len(registry)

    for f in sorted(p.rglob("*")):

        if not f.is_file():
            continue

        if f.name.endswith((".pyc",".tmp")):
            continue

        dest=(
            OUT/"results"/name/
            f.relative_to(p)
        )

        preserve(f,dest,role)

    print(
        name,
        "files preserved:",
        len(registry)-before,
        flush=True
    )

# -------------------------------------------------
# 4. Preserve the analysis code.
# -------------------------------------------------

print("\n===== FREEZE ANALYSIS SCRIPTS =====")

for directory in [
    "L11D/scripts",
    "L11E/scripts",
    "L11E/model_recovery",
    "L11H/scripts",
    "L11H/processed/scripts",
    "L11I/scripts",
    "L12/scripts"
]:

    p=ROOT/directory

    if not p.is_dir():
        continue

    for f in sorted(p.rglob("*")):

        if not f.is_file():
            continue

        if f.suffix.lower() not in {
            ".py",".r",".sh",".ipynb"
        }:
            continue

        preserve(
            f,
            OUT/"scripts"/f.relative_to(ROOT),
            "CODE"
        )

# -------------------------------------------------
# 5. Preserve metadata and compact QC handoffs.
# -------------------------------------------------

print("\n===== FREEZE METADATA AND HANDOFFS =====")

for directory in [
    "L11D",
    "L11E",
    "L11H",
    "L11I"
]:

    p=ROOT/directory

    if not p.is_dir():
        continue

    for f in sorted(p.glob("*")):

        if not f.is_file():
            continue

        name=f.name.lower()

        if (
            "handoff" in name
            and name.endswith(
                (".tar.gz",".sha256",".zip")
            )
        ):

            preserve(
                f,
                OUT/"QC"/f.relative_to(ROOT),
                "HANDOFF"
            )

        elif (
            "manifest" in name
            and f.suffix in {".json",".tsv"}
        ):

            preserve(
                f,
                OUT/"metadata"/f.relative_to(ROOT),
                "METADATA"
            )

for directory in [
    "L11H/metadata",
    "L11H/processed/metadata",
    "L11H/processed/results/L11H3A_QC",
    "L11I/metadata",
    "L11I/handoffs",
    "L11H/logs"
]:

    p=ROOT/directory

    if not p.is_dir():
        continue

    for f in sorted(p.rglob("*")):

        if f.is_file():

            preserve(
                f,
                OUT/"QC"/f.relative_to(ROOT),
                "QC"
            )

# -------------------------------------------------
# 6. Register large source files without duplicating.
# -------------------------------------------------

print("\n===== REGISTER SOURCE INPUTS =====")

input_paths=[
    "L11D/reference/Araport11.20241001.gff.gz",
    "L11D/reference/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz",
    "L11D/L11D_TE_family_signals.tsv",
    "L11E/model_recovery/L11D_TE_screen_all_population.tsv",
    "L11E/model_recovery/L11D_TE_screen_reconstructed.tsv",
    "L11E/WGBS/processed/L11F_WT_distance_methylation.tsv.gz",
    "L11E/WGBS/processed/L11F11_gene_partition.tsv.gz",
    "L11E/WGBS/processed/L11F7_TE_partition.tsv.gz",
    "L11E/WGBS/processed/SRR15859981_Q30.deduplicated.CX_report.txt.gz",
    "L11E/WGBS/processed/SRR15859982_Q30.deduplicated.CX_report.txt.gz",
    "L11E/WGBS/processed/SRR15859983_Q30.deduplicated.CX_report.txt.gz"
]

tracks=ROOT/"L11D/tracks"

if tracks.is_dir():

    input_paths.extend([
        str(p.relative_to(ROOT))
        for p in sorted(tracks.glob("*.bw"))
    ])

input_registry=[]

for name in input_paths:

    p=ROOT/name

    row=dict(
        path=name,
        available=p.is_file(),
        bytes=0,
        sha256=""
    )

    if p.is_file():

        row["bytes"]=p.stat().st_size
        row["sha256"]=checksum(p)

    input_registry.append(row)

    print(
        "AVAILABLE" if p.is_file() else "MISSING",
        name,
        flush=True
    )

pd.DataFrame(input_registry).to_csv(
    OUT/"metadata/source_input_registry.tsv",
    sep="\t",
    index=False
)

# -------------------------------------------------
# 7. Validate final prediction populations.
# -------------------------------------------------

print("\n===== FINAL POPULATION VALIDATION =====")

chrom=pd.read_csv(
    OUT/"results/01_primary_chromatin/oof.tsv.gz",
    sep="\t"
)

rna=pd.read_csv(
    OUT/"results/11_transcription_prediction/oof.tsv.gz",
    sep="\t"
)

print("Chromatin OOF shape:",chrom.shape)
print("Chromatin OOF columns:",list(chrom.columns))

print("Transcription OOF shape:",rna.shape)

assert rna.gene.nunique()==15761
assert len(rna)==15761*7*3

assert not rna.duplicated(
    ["gene","target","model"]
).any()

assert np.isfinite(
    rna[["observed","predicted"]]
).all().all()

tecol=next(
    (
        c for c in chrom.columns
        if c.lower() in {
            "te_id","teid","te","element_id"
        }
    ),
    None
)

if tecol is not None:

    n=chrom[tecol].nunique()

    print("Unique TEs:",n)

    assert n==31189

else:

    print(
        "WARNING: TE identifier column requires "
        "manual verification."
    )

# -------------------------------------------------
# 8. Preserve authoritative manuscript tables.
# -------------------------------------------------

print("\n===== AUTHORITATIVE MANUSCRIPT TABLES =====")

TABLES={
    "chromatin_performance.tsv":
        "01_primary_chromatin/summary.tsv",

    "chromatin_incremental_value.tsv":
        "01_primary_chromatin/increments.tsv",

    "chromatin_spatial_bootstrap.tsv":
        "02_primary_chromatin_statistics/bootstrap.tsv",

    "chromatin_population_sensitivity.tsv":
        "02_primary_chromatin_statistics/population_sensitivity.tsv",

    "transcription_performance.tsv":
        "11_transcription_prediction/summary.tsv",

    "transcription_incremental_value.tsv":
        "11_transcription_prediction/increments.tsv",

    "transcription_spatial_bootstrap.tsv":
        "12_transcription_statistics/spatial_bootstrap.tsv",

    "RNAseq_DE_summary.tsv":
        "08_RNAseq_differential_expression/DE_summary.tsv"
}

for name,source in TABLES.items():

    p=OUT/"results"/source

    assert p.is_file(),p

    shutil.copy2(
        p,
        OUT/"tables/main"/name
    )

    q=pd.read_csv(p,sep="\t")

    print(
        name,
        "rows:",len(q),
        "columns:",len(q.columns)
    )

# -------------------------------------------------
# 9. Record scientific decisions.
# -------------------------------------------------

decisions=[
    (
        "PRIMARY_POPULATION",
        "31189 TEs",
        "Full population replaces historical 31133 TEs."
    ),
    (
        "PRIMARY_CHROMATIN_TARGET",
        "ML H3K27me3 met1 minus ddcc",
        "Differential perturbation response."
    ),
    (
        "MODEL",
        "Ridge alpha=100",
        "No retrospective hyperparameter optimization."
    ),
    (
        "VALIDATION",
        "Leave-one-chromosome-out",
        "All five nuclear chromosomes retained."
    ),
    (
        "STATISTICS",
        "5000 paired spatial bootstrap iterations",
        "500 kb primary; 100 kb and 1 Mb sensitivity."
    ),
    (
        "BASAL_ARCHITECTURE",
        "Supported in mature leaves",
        "Primary spatial methylation increment."
    ),
    (
        "SPATIAL_CG",
        "Supported in mature leaves",
        "Unique contribution conditional on other contexts."
    ),
    (
        "YOUNG_SHOOTS",
        "Inconclusive",
        "Positive point estimate; interval includes zero."
    ),
    (
        "METHYLATION_LOSS",
        "No material incremental improvement",
        "Observed loss conditional on basal architecture."
    ),
    (
        "EXTERNAL_HURE",
        "NO-GO",
        "Insufficient differential contrast reproducibility."
    ),
    (
        "TRANSCRIPTION_POPULATION",
        "15761 nuclear genes",
        "Selected using WT expression and annotation."
    ),
    (
        "TRANSCRIPTION_PREDICTION",
        "Not supported",
        "No useful spatial contribution under tested framework."
    ),
    (
        "CROSS_LAYER_INTEGRATION",
        "Not tested",
        "Discontinued after negative transcriptional result."
    ),
    (
        "CHROMOSOME_3",
        "Retained",
        "No post hoc chromosome or outlier exclusions."
    ),
    (
        "DISCOVERY_PHASE",
        "CLOSED",
        "Proceed to publication preparation."
    )
]

pd.DataFrame(
    decisions,
    columns=["component","decision","rationale"]
).to_csv(
    OUT/"metadata/scientific_decisions.tsv",
    sep="\t",
    index=False
)

# -------------------------------------------------
# 10. Create provenance registry and release manifest.
# -------------------------------------------------

pd.DataFrame(registry).to_csv(
    OUT/"metadata/frozen_file_registry.tsv",
    sep="\t",
    index=False
)

pd.DataFrame(
    missing,
    columns=["source","category","required"]
).to_csv(
    OUT/"metadata/missing_optional_sources.tsv",
    sep="\t",
    index=False
)

manifest=dict(
    release="Arabidopsis_frozen_v1",
    created=datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat(),
    primary_TE_population=31189,
    transcription_population=15761,
    model="Ridge",
    alpha=100,
    validation="leave-one-chromosome-out",
    primary_bootstrap_block_bp=500000,
    sensitivity_block_bp=[100000,1000000],
    bootstrap_iterations=5000,
    copied_source_files=len(registry),
    copied_source_bytes=sum(
        r["bytes"] for r in registry
    ),
    missing_optional_sources=missing,
    missing_registered_inputs=[
        r["path"] for r in input_registry
        if not r["available"]
    ],
    software=dict(
        python=platform.python_version(),
        pandas=pd.__version__,
        numpy=np.__version__
    )
)

(OUT/"metadata/release_manifest.json").write_text(
    json.dumps(manifest,indent=2)
)

readme="""# Arabidopsis spatial methylation study

Frozen analysis snapshot v1.

Primary result:
Spatial WT DNA methylation architecture predicts
differential H3K27me3 redistribution in mature leaves.

Primary chromatin population:
31,189 annotated TEs.

Transcriptional population:
15,761 basal-expression-eligible nuclear genes.

The transcriptional prediction extension was negative.

Directory guide:
- results: preserved analysis outputs and predictions
- scripts: analysis and consolidation code
- QC: quality-control reports and handoff archives
- metadata: provenance, checksums and scientific decisions
- tables: authoritative manuscript table sources
- figures: reserved for publication-quality figures
- manuscript: reserved for manuscript preparation

Original analysis directories remain unchanged.

Large registered source inputs are not duplicated.
This is an internal publication snapshot, not yet
the final public reproducibility release.
"""

(OUT/"README.md").write_text(readme)

with (OUT/"SHA256SUMS.txt").open("w") as h:

    for p in sorted(OUT.rglob("*")):

        if not p.is_file():
            continue

        if p.name=="SHA256SUMS.txt":
            continue

        h.write(
            checksum(p)+"  "+
            str(p.relative_to(OUT))+"\n"
        )

(OUT/"COMPLETE").touch()

print("\n===== FINAL RELEASE MANIFEST =====")

print(json.dumps(manifest,indent=2))

print("\n===== OPTIONAL SOURCES NOT RECOVERED =====")

print(
    pd.DataFrame(
        missing,
        columns=["source","category","required"]
    ).to_string(index=False)
)

print("\n===== L12A1 CONSOLIDATION COMPLETE =====")
