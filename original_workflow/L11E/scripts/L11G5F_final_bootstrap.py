import json
import hashlib
import numpy as np
import pandas as pd

from pathlib import Path

P = Path("L11E/L11G5E_replicate_sensitivity")
OUT = Path("L11E/L11G5F_final_bootstrap")

assert (P/"COMPLETE").is_file()
assert not OUT.exists()

OUT.mkdir()

CONFIGS = [
    "original",
    "cross_A",
    "cross_B",
    "no_K27"
]

MODELS = ["P1","P2","P2_noCG"]

COMPARISONS = {
    "spatial_methylation":("P1","P2"),
    "unique_spatial_CG":("P2_noCG","P2")
}

BLOCKS = [100000,500000,1000000]
NBOOT = 5000
SEED = 20261219

KEY = ["chrom","TE_ID","start"]

rng = np.random.default_rng(SEED)

# Read differential-response predictions only.

chunks = []

for q in pd.read_csv(
    P/"oof.tsv.gz",
    sep="\t",
    chunksize=200000
):

    chunks.append(
        q.loc[q.target=="difference"].copy()
    )

o = pd.concat(chunks,ignore_index=True)

del chunks

assert len(o)==31133*4*2*3

assert not o.duplicated([
    "configuration","tissue","model","TE_ID"
]).any()

results = []
contrasts = []
fold_results = []

for tissue in ["ML","YS"]:

    print(
        "\n===== TISSUE",tissue,"=====",
        flush=True
    )

    z = o.loc[o.tissue==tissue]

    obs = z.pivot(
        index=KEY,
        columns=["configuration","model"],
        values="observed"
    ).sort_index()

    pred = z.pivot(
        index=KEY,
        columns=["configuration","model"],
        values="predicted"
    ).reindex(obs.index)

    assert len(obs)==31133
    assert np.isfinite(obs.to_numpy()).all()
    assert np.isfinite(pred.to_numpy()).all()

    y = obs[("original","P1")].to_numpy()

    for config in CONFIGS:
        for model in MODELS:

            assert np.allclose(
                obs[(config,model)],
                y,
                atol=1e-9,
                rtol=0
            )

    print("IDENTICAL DIFFERENTIAL TARGETS PASS")

    # Sufficient statistics for R2 and MSE.

    data = obs.index.to_frame(index=False)

    data["n"] = 1
    data["y"] = y
    data["y2"] = y*y

    for config in CONFIGS:
        for model in MODELS:

            e = y-pred[
                (config,model)
            ].to_numpy()

            data[f"{config}_{model}"] = e*e

    for size in BLOCKS:

        print(
            "BOOTSTRAP BLOCK",size,
            flush=True
        )

        data["block"] = data.start//size

        cols = [
            c for c in data.columns
            if c not in KEY+["block"]
        ]

        b = data.groupby(
            ["chrom","block"]
        )[cols].sum()

        ix = {
            c:i for i,c in enumerate(cols)
        }

        point = {
            (c,k):[]
            for c in CONFIGS
            for k in COMPARISONS
        }

        boot = {
            k:[] for k in point
        }

        for ch in range(1,6):

            a = b.loc[ch].to_numpy(dtype=float)

            p = a.sum(axis=0)

            # Same block draws across all
            # models and configurations.

            samples = rng.integers(
                0,len(a),
                size=(NBOOT,len(a))
            )

            v = np.empty(
                (NBOOT,len(cols)),
                dtype=float
            )

            for j in range(0,NBOOT,100):

                end = min(j+100,NBOOT)

                v[j:end] = a[
                    samples[j:end]
                ].sum(axis=1)

            del samples

            sst = (
                p[ix["y2"]]
                -p[ix["y"]]**2/p[ix["n"]]
            )

            bs = (
                v[:,ix["y2"]]
                -v[:,ix["y"]]**2/v[:,ix["n"]]
            )

            assert sst>0
            assert np.all(bs>0)

            for config in CONFIGS:

                for comp,(m0,m1) in \
                    COMPARISONS.items():

                    k = (config,comp)

                    i0 = ix[f"{config}_{m0}"]
                    i1 = ix[f"{config}_{m1}"]

                    d = (p[i0]-p[i1])/sst

                    bd = (
                        v[:,i0]-v[:,i1]
                    )/bs

                    point[k].append(d)
                    boot[k].append(bd)

                    if size==500000:

                        fold_results.append(dict(
                            tissue=tissue,
                            configuration=config,
                            comparison=comp,
                            chrom=ch,
                            delta_R2=d,
                            delta_MSE=(
                                p[i0]-p[i1]
                            )/p[ix["n"]]
                        ))

        pm = {
            k:np.mean(v)
            for k,v in point.items()
        }

        bm = {
            k:np.mean(v,axis=0)
            for k,v in boot.items()
        }

        for k,v in bm.items():

            config,comp = k

            lo,hi = np.quantile(
                v,[.025,.975]
            )

            results.append(dict(
                tissue=tissue,
                configuration=config,
                comparison=comp,
                block_bp=size,
                delta_R2=pm[k],
                lo=lo,
                hi=hi,
                positive_chromosomes=int(
                    np.sum(np.array(point[k])>0)
                ),
                positive_CI=bool(lo>0)
            ))

        # Paired changes relative to the
        # original configuration.

        for config in CONFIGS[1:]:

            for comp in COMPARISONS:

                k = (config,comp)
                ref = ("original",comp)

                d = bm[k]-bm[ref]

                lo,hi = np.quantile(
                    d,[.025,.975]
                )

                contrasts.append(dict(
                    tissue=tissue,
                    configuration=config,
                    comparison=comp,
                    block_bp=size,
                    difference_in_increment=(
                        pm[k]-pm[ref]
                    ),
                    lo=lo,
                    hi=hi
                ))

r = pd.DataFrame(results)
c = pd.DataFrame(contrasts)
f = pd.DataFrame(fold_results)

assert len(r)==48
assert len(c)==36
assert len(f)==80

# Reproduce original point estimates.

old = pd.read_csv(
    "L11E/L11G5D_statistical/bootstrap.tsv",
    sep="\t"
)

old = old.loc[
    (old.target=="difference") &
    old.comparison.isin(COMPARISONS)
]

q = r.query(
    'configuration=="original"'
).merge(
    old,
    on=["tissue","comparison","block_bp"],
    suffixes=("_new","_old"),
    validate="one_to_one"
)

assert len(q)==12

error = np.abs(
    q.delta_R2_new-q.delta_R2_old
).max()

assert error<1e-9

print(
    "ORIGINAL POINT ESTIMATES PASS",
    error
)

r.to_csv(
    OUT/"bootstrap.tsv",
    sep="\t",index=False
)

c.to_csv(
    OUT/"configuration_contrasts.tsv",
    sep="\t",index=False
)

f.to_csv(
    OUT/"chromosome_contributions.tsv",
    sep="\t",index=False
)

robust = r.groupby([
    "tissue","configuration","comparison"
]).agg(
    delta_R2=("delta_R2","mean"),
    positive_block_sizes=("positive_CI","sum"),
    lowest_CI_limit=("lo","min"),
    positive_chromosomes=(
        "positive_chromosomes","min"
    )
).reset_index()

robust.to_csv(
    OUT/"robustness_summary.tsv",
    sep="\t",index=False
)

print("\n===== PRIMARY 500 KB RESULTS =====")

print(
    r.query("block_bp==500000").to_string(
        index=False
    )
)

print("\n===== ALL BLOCK SIZE ROBUSTNESS =====")

print(robust.to_string(index=False))

print("\n===== PAIRED CONFIGURATION CONTRASTS =====")

print(
    c.query("block_bp==500000").to_string(
        index=False
    )
)

def sha(p):
    h=hashlib.sha256()

    with open(p,"rb") as f:
        for b in iter(
            lambda:f.read(8388608),b""
        ):
            h.update(b)

    return h.hexdigest()

manifest = {
    "target":"met1 minus ddcc",
    "n_TE":31133,
    "configurations":CONFIGS,
    "models":MODELS,
    "bootstrap_iterations":NBOOT,
    "seed":SEED,
    "block_sizes":BLOCKS,
    "primary_block":500000,
    "paired_resampling":True,
    "models_refitted":False,
    "original_point_max_error":float(error),
    "input_sha256":sha(P/"oof.tsv.gz"),
    "script_sha256":sha(Path(__file__))
}

(OUT/"manifest.json").write_text(
    json.dumps(manifest,indent=2)
)

(OUT/"COMPLETE").touch()

print("\nL11G5F FINAL BOOTSTRAP PASS")
