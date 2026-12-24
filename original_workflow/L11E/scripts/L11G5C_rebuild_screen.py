import hashlib
import json
import numpy as np
import pandas as pd

from pathlib import Path

RAW = Path("L11D/L11D_TE_family_signals.tsv")
REF = Path("L11E/L11D_TE_candidates.tsv")
OUT = Path("L11E/model_recovery")

DEST = OUT/"L11D_TE_screen_reconstructed.tsv"

KEY = ["TE_ID","chrom","part","start","end"]

raw = pd.read_csv(
    RAW,sep="\t",low_memory=False
)

ref = pd.read_csv(
    REF,sep="\t",low_memory=False
)

assert len(raw)==93567
assert len(ref)==133
assert not raw.duplicated(KEY).any()
assert not ref.duplicated(KEY).any()

print("RAW INTERVALS",len(raw))

def enrichment(tissue,genotype,mark):

    chip = raw[
        [f"{tissue}_{genotype}_{mark}_r1",
         f"{tissue}_{genotype}_{mark}_r2"]
    ].to_numpy(dtype=float)

    control = raw[
        [f"{tissue}_{genotype}_INPUT_r1",
         f"{tissue}_{genotype}_INPUT_r2"]
    ].to_numpy(dtype=float)

    with np.errstate(
        divide="ignore",invalid="ignore"
    ):
        result = np.log2(
            (chip+0.1)/(control+0.1)
        ).mean(axis=1)

    return result

generated=[]

for tissue in ["ML","YS"]:

    wt27 = enrichment(
        tissue,"Col-0","H3K27me3"
    )

    wt9 = enrichment(
        tissue,"Col-0","H3K9me2"
    )

    c27 = f"{tissue}_H3K27me3_WT"
    c9 = f"{tissue}_H3K9me2_WT"

    raw[c27]=wt27
    raw[c9]=wt9

    generated.extend([c27,c9])

    for g in ["met1-3","ddcc"]:

        name=f"{tissue}_input_{g}"

        raw[name] = (
            enrichment(tissue,g,"H3K27me3")
            -wt27
        )

        generated.append(name)

# Exact reference verification.

check = ref[KEY+generated].merge(
    raw[KEY+generated],
    on=KEY,
    suffixes=("_original","_reconstructed"),
    validate="one_to_one"
)

assert len(check)==133

qc=[]

for c in generated:

    a=check[c+"_original"].to_numpy()
    b=check[c+"_reconstructed"].to_numpy()

    assert np.isfinite(a).all()
    assert np.isfinite(b).all()

    err=b-a

    rec=dict(
        variable=c,
        n=len(a),
        RMSE=float(np.sqrt(np.mean(err**2))),
        max_abs_error=float(np.max(np.abs(err))),
        exact_fraction=float(
            np.mean(np.abs(err)<1e-8)
        )
    )

    qc.append(rec)

    assert rec["max_abs_error"]<1e-8,c

    print(
        c,"max error",
        rec["max_abs_error"],
        "PASS",flush=True
    )

# Verify original population and annotations.

raw["discovery_near"] = pd.to_numeric(
    raw["discovery_near"],errors="raise"
)

raw["chrom"] = pd.to_numeric(
    raw["chrom"],errors="raise"
).astype(int)

required = {
    "TE_ID","chrom","part","start","end",
    "TE_start","TE_end",
    "family_label","discovery_near",
    *generated
}

assert required<=set(raw.columns),(
    required-set(raw.columns)
)

eligible=raw.query(
    'part=="body" and discovery_near==0'
)

assert len(eligible)==31133
assert eligible.TE_ID.is_unique

response_cols=[
    f"{t}_input_{g}"
    for t in ["ML","YS"]
    for g in ["met1-3","ddcc"]
]

assert np.isfinite(
    eligible[response_cols].to_numpy()
).all()

print("\n===== RECONSTRUCTED POPULATION =====")
print(raw.part.value_counts().to_string())
print("ELIGIBLE TE BODIES",len(eligible))

print("\n===== RESPONSE DISTRIBUTIONS =====")

print(
    eligible[generated].describe().to_string()
)

raw.to_csv(
    DEST,sep="\t",index=False
)

pd.DataFrame(qc).to_csv(
    OUT/"reconstruction_QC.tsv",
    sep="\t",index=False
)

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(
            lambda:f.read(8388608),b""
        ):
            h.update(b)
    return h.hexdigest()

manifest={
    "reference_intervals":133,
    "reconstructed_intervals":len(raw),
    "eligible_TE_bodies":len(eligible),
    "pseudocount":0.1,
    "normalization":
        "Mean of replicate-specific log2 ChIP/input",
    "response":
        "Mutant enrichment minus WT enrichment",
    "sha256":{
        str(p):sha(p)
        for p in [RAW,REF,DEST,Path(__file__)]
    }
}

(OUT/"reconstruction_manifest.json").write_text(
    json.dumps(manifest,indent=2)
)

print("\nOUTPUT",DEST)
print("GENOME-WIDE RECONSTRUCTION PASS")
