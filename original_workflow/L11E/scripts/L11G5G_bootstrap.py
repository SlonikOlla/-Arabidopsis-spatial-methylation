import json
import numpy as np
import pandas as pd

from pathlib import Path

P = Path("L11E/L11G5G_full_population")
OUT = Path("L11E/L11G5G_statistical")

assert (P/"COMPLETE").is_file()

OUT.mkdir(exist_ok=False)

o = pd.read_csv(
    P/"oof.tsv.gz",sep="\t"
)

KEY = ["chrom","TE_ID","start"]

MODELS = [
    "P0","P1","P2",
    "P2_noCG","P2_noCHG","P2_noCHH"
]

TARGETS = ["met1","ddcc","difference"]

COMPARISONS = {
    "body_methylation":("P0","P1"),
    "spatial_methylation":("P1","P2"),
    "unique_spatial_CG":("P2_noCG","P2"),
    "unique_spatial_CHG":("P2_noCHG","P2"),
    "unique_spatial_CHH":("P2_noCHH","P2")
}

BLOCKS = [100000,500000,1000000]

NBOOT = 5000

rng = np.random.default_rng(20261219)

assert len(o)==31189*6*6

assert not o.duplicated(
    ["tissue","target","model","TE_ID"]
).any()

results = []
contrasts = []
decomposition = []
identity = []

for tissue in ["ML","YS"]:

    print(
        "\n===== TISSUE",tissue,"=====",
        flush=True
    )

    z = o.loc[o.tissue==tissue].copy()

    obs = z.pivot(
        index=KEY,
        columns=["target","model"],
        values="observed"
    ).sort_index()

    pred = z.pivot(
        index=KEY,
        columns=["target","model"],
        values="predicted"
    ).reindex(obs.index)

    assert len(obs)==31189
    assert np.isfinite(obs.to_numpy()).all()
    assert np.isfinite(pred.to_numpy()).all()

    y = {}

    for target in TARGETS:

        y[target] = obs[(target,"P0")]

        for model in MODELS:

            assert np.allclose(
                y[target],
                obs[(target,model)],
                atol=1e-10,
                rtol=0
            )

    assert np.allclose(
        y["met1"]-y["ddcc"],
        y["difference"],
        atol=1e-9,
        rtol=0
    )

    # Verify linear prediction identity.

    for model in MODELS:

        q = (
            pred[("met1",model)]
            -pred[("ddcc",model)]
        )

        err = q-pred[("difference",model)]

        identity.append(dict(
            tissue=tissue,
            model=model,
            max_abs_error=float(
                np.abs(err).max()
            ),
            RMSE=float(
                np.sqrt(np.mean(err**2))
            )
        ))

        assert np.abs(err).max()<1e-8

    print("LINEAR PREDICTION IDENTITY PASS")

    # Error covariance decomposition:
    # MSE(met1-ddcc) =
    # MSE(met1)+MSE(ddcc)-2*mean(e1*e2)

    for model in MODELS:

        e1 = (
            y["met1"]
            -pred[("met1",model)]
        )

        e2 = (
            y["ddcc"]
            -pred[("ddcc",model)]
        )

        ed = (
            y["difference"]
            -pred[("difference",model)]
        )

        for ch in range(1,6):

            mask = (
                obs.index.get_level_values(
                    "chrom"
                )==ch
            )

            a = e1.to_numpy()[mask]
            b = e2.to_numpy()[mask]
            d = ed.to_numpy()[mask]

            m1 = np.mean(a*a)
            m2 = np.mean(b*b)
            cross = np.mean(a*b)
            md = np.mean(d*d)

            assert np.isclose(
                md,m1+m2-2*cross,
                atol=1e-9
            )

            decomposition.append(dict(
                tissue=tissue,
                chrom=ch,
                model=model,
                n=len(a),
                met1_MSE=m1,
                ddcc_MSE=m2,
                difference_MSE=md,
                error_cross_moment=cross,
                error_covariance=np.mean(
                    (a-a.mean())*(b-b.mean())
                ),
                error_correlation=np.corrcoef(
                    a,b
                )[0,1]
            ))

    # Build sufficient statistics for paired
    # spatial bootstrap. All targets and models
    # receive identical resampled genomic blocks.

    data = obs.index.to_frame(index=False)

    data["n"] = 1

    for target in TARGETS:

        v = y[target].to_numpy()

        data[target+"_y"] = v
        data[target+"_y2"] = v*v

        for model in MODELS:

            e = v-pred[
                (target,model)
            ].to_numpy()

            data[f"{target}_{model}_SSE"] = e*e

    for size in BLOCKS:

        print("BOOTSTRAP BLOCK",size,flush=True)

        data["block"] = data.start//size

        cols = [
            c for c in data.columns
            if c not in KEY+["block"]
        ]

        b = data.groupby(
            ["chrom","block"]
        )[cols].sum()

        ix = {
            name:i
            for i,name in enumerate(cols)
        }

        observed_delta = {
            (target,comparison):[]
            for target in TARGETS
            for comparison in COMPARISONS
        }

        boot_delta = {
            k:[] for k in observed_delta
        }

        for ch in range(1,6):

            a = b.loc[ch].to_numpy(
                dtype=float
            )

            point = a.sum(axis=0)

            samples = rng.integers(
                0,len(a),
                size=(NBOOT,len(a))
            )

            # Batch resampling to limit RAM.

            boot = np.empty(
                (NBOOT,len(cols)),
                dtype=float
            )

            for k in range(0,NBOOT,100):

                end = min(k+100,NBOOT)

                boot[k:end] = a[
                    samples[k:end]
                ].sum(axis=1)

            del samples

            for target in TARGETS:

                iy = ix[target+"_y"]
                iy2 = ix[target+"_y2"]
                n = ix["n"]

                sst = (
                    point[iy2]
                    -point[iy]**2/point[n]
                )

                bs = (
                    boot[:,iy2]
                    -boot[:,iy]**2/boot[:,n]
                )

                assert sst>0
                assert np.all(bs>0)

                for comparison,(m0,m1) in \
                    COMPARISONS.items():

                    i0 = ix[
                        f"{target}_{m0}_SSE"
                    ]

                    i1 = ix[
                        f"{target}_{m1}_SSE"
                    ]

                    k = (target,comparison)

                    observed_delta[k].append(
                        (point[i0]-point[i1])/sst
                    )

                    boot_delta[k].append(
                        (
                            boot[:,i0]-boot[:,i1]
                        )/bs
                    )

        # Equal weighting of the five
        # chromosome-held-out folds.

        boot_mean = {
            k:np.mean(v,axis=0)
            for k,v in boot_delta.items()
        }

        point_mean = {
            k:np.mean(v)
            for k,v in observed_delta.items()
        }

        for k,v in boot_mean.items():

            target,comparison = k

            lo,hi = np.quantile(
                v,[.025,.975]
            )

            results.append(dict(
                tissue=tissue,
                target=target,
                comparison=comparison,
                block_bp=size,
                delta_R2=point_mean[k],
                lo=lo,
                hi=hi,
                positive_chromosomes=int(
                    np.sum(
                        np.array(
                            observed_delta[k]
                        )>0
                    )
                ),
                positive_CI=bool(lo>0)
            ))

        # Paired differences in incremental R2.

        for comparison in COMPARISONS:

            for first,second in [
                ("difference","met1"),
                ("difference","ddcc"),
                ("met1","ddcc")
            ]:

                k1 = (first,comparison)
                k2 = (second,comparison)

                v = boot_mean[k1]-boot_mean[k2]

                lo,hi = np.quantile(
                    v,[.025,.975]
                )

                contrasts.append(dict(
                    tissue=tissue,
                    comparison=comparison,
                    first=first,
                    second=second,
                    block_bp=size,
                    delta_increment=(
                        point_mean[k1]
                        -point_mean[k2]
                    ),
                    lo=lo,
                    hi=hi
                ))

r = pd.DataFrame(results)
c = pd.DataFrame(contrasts)
d = pd.DataFrame(decomposition)
i = pd.DataFrame(identity)

r.to_csv(
    OUT/"bootstrap.tsv",
    sep="\t",index=False
)

c.to_csv(
    OUT/"paired_target_contrasts.tsv",
    sep="\t",index=False
)

d.to_csv(
    OUT/"error_decomposition.tsv",
    sep="\t",index=False
)

i.to_csv(
    OUT/"linear_identity_QC.tsv",
    sep="\t",index=False
)

print("\n===== PRIMARY 500 KB BOOTSTRAP =====")

print(
    r.query(
        'block_bp==500000 and '
        'comparison in '
        '["spatial_methylation",'
        '"unique_spatial_CG"]'
    ).to_string(index=False)
)

print("\n===== PAIRED TARGET CONTRASTS =====")

print(
    c.query(
        'block_bp==500000 and '
        'comparison in '
        '["spatial_methylation",'
        '"unique_spatial_CG"]'
    ).to_string(index=False)
)

print("\n===== ERROR DECOMPOSITION =====")

print(
    d.groupby(
        ["tissue","model"]
    )[
        [
            "met1_MSE",
            "ddcc_MSE",
            "difference_MSE",
            "error_cross_moment",
            "error_correlation"
        ]
    ].mean().to_string()
)

print("\n===== LINEAR IDENTITY QC =====")

print(i.to_string(index=False))

(OUT/"manifest.json").write_text(
    json.dumps(dict(
        bootstrap_iterations=NBOOT,
        seed=20261219,
        block_sizes=BLOCKS,
        primary_block=500000,
        statistic="Mean chromosome-level delta R2",
        bootstrap="Paired within chromosome",
        models_refitted=False
    ),indent=2)
)

(OUT/"COMPLETE").touch()

print("\nL11G5D STATISTICAL PASS")
