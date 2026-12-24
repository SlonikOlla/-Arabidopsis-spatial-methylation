import gzip
import csv
import numpy as np
import pyBigWig

from pathlib import Path
from collections import Counter
from contextlib import ExitStack

root = Path("L11D")

# Load TAIR10 reference.
ref = {}

with gzip.open(
    root / "reference/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz",
    "rt"
) as f:

    for line in f:
        if line.startswith(">"):
            chrom = line[1:].split()[0]
            ref[chrom] = []
        else:
            ref[chrom].append(line.strip().upper())

ref = {k: "".join(v) for k, v in ref.items()}

complement = str.maketrans("ACGT", "TGCA")

def get_context(seq, p):

    if seq[p] == "C" and p + 2 < len(seq):
        triplet = seq[p:p+3]

    elif seq[p] == "G" and p >= 2:
        triplet = seq[p-2:p+1].translate(complement)[::-1]

    else:
        return None

    if any(x not in "ACGT" for x in triplet):
        return None

    if triplet[1] == "G":
        return "CG"

    if triplet[2] == "G":
        return "CHG"

    return "CHH"


samples = {
    "WT": "GSM5575461",
    "ddcc": "GSM5575462",
    "met1": "GSM5575463"
}

paths = {
    k: next((root / "methylation").glob(gsm + "*.bw"))
    for k, gsm in samples.items()
}

with open(root / "L11D_regions.tsv") as f:

    reader = csv.DictReader(f, delimiter="\t")
    regions = list(reader)

print("Region columns:", list(regions[0]))
print("Total intervals:", len(regions))

# Accept common chromosome/start/end column names.
columns = {x.lower(): x for x in regions[0]}

def find_col(options):
    for x in options:
        if x in columns:
            return columns[x]
    raise ValueError(f"Cannot find column: {options}")

chrom_col = find_col(["chrom", "chr", "chromosome"])
start_col = find_col(["start", "chromstart"])
end_col = find_col(["end", "stop", "chromend"])

out = root / "L11D_context_methylation.tsv"

summary = Counter()

with ExitStack() as stack:

    tracks = {}

    for k, path in paths.items():

        bw = pyBigWig.open(str(path))
        stack.callback(bw.close)
        tracks[k] = bw

    with open(out, "w", newline="") as f:

        fields = list(regions[0]) + [
            "context",
            "reference_sites",
            "common_sites"
        ]

        for k in samples:

            fields += [
                k + "_observed_sites",
                k + "_observed_fraction",
                k + "_observed_mean",
                k + "_common_mean",
                k + "_reference_signal",
                k + "_explicit_zeros"
            ]

        writer = csv.DictWriter(
            f, delimiter="\t", fieldnames=fields
        )

        writer.writeheader()

        for i, region in enumerate(regions):

            chrom = region[chrom_col]
            key = chrom.lower().removeprefix("chr")

            start = int(region[start_col])
            end = int(region[end_col])

            seq = ref[key]

            if not 0 <= start < end <= len(seq):
                raise ValueError(f"Invalid region: {region}")

            values = {}

            for k, bw in tracks.items():

                values[k] = np.asarray(
                    bw.values(
                        "Chr" + key,
                        start,
                        end
                    ),
                    dtype=float
                )

            contexts = [
                get_context(seq, p)
                for p in range(start, end)
            ]

            for context in ("CG", "CHG", "CHH"):

                idx = np.array([
                    j for j, c in enumerate(contexts)
                    if c == context
                ], dtype=int)

                n = len(idx)

                row = dict(region)

                row["context"] = context
                row["reference_sites"] = n

                v = {
                    k: values[k][idx]
                    for k in samples
                }

                observed = {
                    k: np.isfinite(v[k])
                    for k in samples
                }

                common = np.logical_and.reduce(
                    list(observed.values())
                )

                nc = int(common.sum())

                row["common_sites"] = nc

                summary[context + "_reference"] += n
                summary[context + "_common"] += nc

                for k in samples:

                    mask = observed[k]
                    no = int(mask.sum())

                    row[k+"_observed_sites"] = no

                    row[k+"_observed_fraction"] = (
                        no/n if n else np.nan
                    )

                    row[k+"_observed_mean"] = (
                        np.mean(v[k][mask])
                        if no else np.nan
                    )

                    row[k+"_common_mean"] = (
                        np.mean(v[k][common])
                        if nc else np.nan
                    )

                    # Signal density, NOT absolute methylation.
                    row[k+"_reference_signal"] = (
                        np.nansum(v[k])/n
                        if n else np.nan
                    )

                    row[k+"_explicit_zeros"] = int(
                        np.sum(v[k][mask] == 0)
                    )

                    summary[
                        context + "_" + k + "_observed"
                    ] += no

                writer.writerow(row)

            if (i+1) % 500 == 0:
                print("Processed:", i+1, flush=True)

print("\n===== CONTEXT SUMMARY =====")

for context in ("CG", "CHG", "CHH"):

    print("\n", context)

    n = summary[context+"_reference"]

    print("Reference cytosines:", n)
    print("Common observed:", summary[context+"_common"])

    for k in samples:

        no = summary[context+"_"+k+"_observed"]

        print(
            k,
            "observed:", no,
            "fraction:", round(no/n, 4) if n else "NA"
        )

print("\n===== OUTPUT =====")
print(out)
print("Size MiB:", round(out.stat().st_size/1024**2, 3))

