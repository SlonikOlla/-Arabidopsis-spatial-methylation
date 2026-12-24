#!/usr/bin/env python3

import gzip
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "L11E/WGBS/processed"

REPORT = OUT / (
    "SRR15859981_Q30.deduplicated.CX_report.txt.gz"
)

REGIONS = ROOT / "L11D/L11D_TE_family_signals.tsv"

CHROMS = {
    1: 30427671,
    2: 19698289,
    3: 23459830,
    4: 18585056,
    5: 26975502
}

CONTEXTS = ["CG", "CHG", "CHH"]
DEPTHS = [3, 5, 10]

KEYS = ["TE_ID", "chrom", "part", "start", "end"]

regions = pd.read_csv(
    REGIONS,
    sep="\t",
    usecols=KEYS
)

assert len(regions) == 93567
assert not regions.duplicated(KEYS).any()
regions["chrom"] = regions["chrom"].astype(int)
body = regions.loc[regions.part == "body"].copy()
assert len(body) == 31189 and body.TE_ID.is_unique
frames = [body]
for lo, hi in [(0,250),(250,500),(500,1000),(1000,2000),(2000,5000)]:
    for side in ["left", "right"]:
        r = body.copy()
        r["part"] = f"{side}_{lo}_{hi}"
        if side == "left":
            r["start"] = (body.start-hi).clip(lower=0)
            r["end"] = (body.start-lo).clip(lower=0)
        else:
            limit = body.chrom.map(CHROMS)
            r["start"] = np.minimum(body.end+lo, limit)
            r["end"] = np.minimum(body.end+hi, limit)
        frames.append(r.loc[r.start < r.end])
regions = pd.concat(frames, ignore_index=True)
assert not regions.duplicated(KEYS).any()
print("Excluded empty chromosome-edge windows:", 31189*11-len(regions), flush=True)

print("===== L11F DISTANCE AGGREGATION =====", flush=True)
print("Intervals:", len(regions), flush=True)
print("TE IDs:", regions.TE_ID.nunique(), flush=True)

assert set(regions.chrom) == set(CHROMS)

for chrom, length in CHROMS.items():
    r = regions[regions.chrom == chrom]
    assert (r.start >= 0).all()
    assert (r.end <= length).all()
    assert (r.start < r.end).all()

columns = [
    "chrom", "position", "strand",
    "methylated", "unmethylated",
    "context", "trinucleotide"
]

def aggregate(chrom, df):

    r = regions[regions.chrom == chrom].copy()

    starts = r.start.to_numpy()
    ends = r.end.to_numpy()

    print(
        f"Chromosome {chrom}: "
        f"{len(df):,} cytosines, "
        f"{len(r):,} intervals",
        flush=True
    )

    assert df.position.between(
        1, CHROMS[chrom]
    ).all()

    assert (df.methylated >= 0).all()
    assert (df.unmethylated >= 0).all()

    assert not df.duplicated(
        ["position", "strand"]
    ).any()

    features = {}

    for context in CONTEXTS:

        d = df[df.context == context].sort_values(
            "position"
        )

        # Convert Bismark 1-based positions
        # into 0-based genomic coordinates.
        pos = d.position.to_numpy(dtype=np.int64) - 1

        m = d.methylated.to_numpy(dtype=np.int64)
        u = d.unmethylated.to_numpy(dtype=np.int64)
        depth = m + u

        left = np.searchsorted(
            pos, starts, side="left"
        )

        right = np.searchsorted(
            pos, ends, side="left"
        )

        ref = right - left

        def interval_sum(values):

            prefix = np.empty(
                len(values) + 1,
                dtype=np.float64
            )

            prefix[0] = 0

            np.cumsum(
                values,
                dtype=np.float64,
                out=prefix[1:]
            )

            return prefix[right] - prefix[left]

        def divide(a, b):

            return np.divide(
                a, b,
                out=np.full(
                    len(a), np.nan,
                    dtype=float
                ),
                where=b > 0
            )

        features[f"{context}_reference_sites"] = ref

        site_fraction = np.divide(
            m, depth,
            out=np.zeros(len(m), dtype=float),
            where=depth > 0
        )

        for threshold in DEPTHS:

            ok = depth >= threshold

            n = interval_sum(ok)
            nm = interval_sum(np.where(ok, m, 0))
            nd = interval_sum(np.where(ok, depth, 0))

            unweighted = interval_sum(
                np.where(ok, site_fraction, 0)
            )

            zeros = interval_sum(ok & (m == 0))

            key = f"{context}_d{threshold}"

            features[f"{key}_callable_sites"] = n.astype(int)
            features[f"{key}_callable_fraction"] = divide(n, ref)
            features[f"{key}_methylated_reads"] = nm.astype(int)
            features[f"{key}_total_reads"] = nd.astype(int)
            features[f"{key}_weighted"] = divide(nm, nd)
            features[f"{key}_site_mean"] = divide(unweighted, n)
            features[f"{key}_mean_depth"] = divide(nd, n)
            features[f"{key}_zero_fraction"] = divide(zeros, n)

        print(
            context,
            "reference sites:", len(d),
            "callable d5:", int((depth >= 5).sum()),
            flush=True
        )

    return pd.concat(
        [
            r.reset_index(drop=True),
            pd.DataFrame(features)
        ],
        axis=1
    )


results = []
parts = []
current = None
seen = set()

with gzip.open(REPORT, "rt") as f:

    reader = pd.read_csv(
        f,
        sep="\t",
        header=None,
        names=columns,
        dtype={
            "chrom": str,
            "position": np.int32,
            "strand": str,
            "methylated": np.int32,
            "unmethylated": np.int32,
            "context": str,
            "trinucleotide": str
        },
        chunksize=500000
    )

    for chunk in reader:

        for chrom, block in chunk.groupby(
            "chrom", sort=False
        ):

            if chrom not in {"1", "2", "3", "4", "5"}:
                continue

            chrom = int(chrom)

            if current is None:
                current = chrom

            if chrom != current:

                assert current not in seen

                results.append(
                    aggregate(
                        current,
                        pd.concat(parts, ignore_index=True)
                    )
                )

                seen.add(current)
                parts = []
                current = chrom

            parts.append(block.copy())

if parts:

    assert current not in seen

    results.append(
        aggregate(
            current,
            pd.concat(parts, ignore_index=True)
        )
    )

    seen.add(current)

assert seen == set(CHROMS)

result = pd.concat(results, ignore_index=True)

assert len(result) == len(regions)
assert not result.duplicated(KEYS).any()

for context in CONTEXTS:

    for depth in DEPTHS:

        key = f"{context}_d{depth}"

        assert (
            result[f"{key}_callable_sites"]
            <= result[f"{context}_reference_sites"]
        ).all()

        for field in [
            "weighted",
            "site_mean",
            "callable_fraction",
            "zero_fraction"
        ]:

            v = result[f"{key}_{field}"].dropna()
            assert v.between(0, 1).all()

        assert (
            result[f"{key}_methylated_reads"]
            <= result[f"{key}_total_reads"]
        ).all()

outfile = OUT / "L11F_WT_distance_methylation.tsv.gz"

result.to_csv(
    outfile,
    sep="\t",
    index=False,
    compression="gzip"
)

summary = []

for part, d in result.groupby("part"):

    for context in CONTEXTS:

        for depth in DEPTHS:

            key = f"{context}_d{depth}"

            summary.append({
                "part": part,
                "context": context,
                "depth": depth,
                "intervals": len(d),
                "intervals_with_data":
                    d[f"{key}_weighted"].notna().sum(),
                "median_callable_fraction":
                    d[f"{key}_callable_fraction"].median(),
                "median_callable_sites":
                    d[f"{key}_callable_sites"].median(),
                "median_weighted_methylation":
                    d[f"{key}_weighted"].median(),
                "median_mean_depth":
                    d[f"{key}_mean_depth"].median()
            })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "L11F_WT_distance_methylation_summary.tsv",
    sep="\t",
    index=False
)

print(summary.to_string(index=False))
print("Output:", outfile, flush=True)
print("Rows:", len(result), flush=True)
print("Columns:", len(result.columns), flush=True)
print("===== AGGREGATION PASS =====", flush=True)

