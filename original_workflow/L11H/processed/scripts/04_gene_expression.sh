#!/bin/bash
#SBATCH --job-name=BP_RNA_DE
#SBATCH --account=def-vasilisa
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/gene_expression_%j.out
#SBATCH --error=logs/gene_expression_%j.err

set -euo pipefail

cd /scratch/vasilisa/bioperturb/L11H_RNAseq

module load StdEnv/2023
module load gcc/12.3
module load r/4.5.0

export R_LIBS_USER="$HOME/R/bioperturb_4.5"
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

test -f metadata/L11H3_R_packages.PASS

Rscript scripts/L11H3_gene_expression.R

OUT=results/L11H3_gene_expression

test -f "$OUT/COMPLETE"

tar -czf L11H3_gene_expression_handoff.tar.gz \
    "$OUT"/*.tsv \
    "$OUT"/*.pdf \
    "$OUT"/*.txt \
    "$OUT/COMPLETE" \
    scripts/L11H3_gene_expression.R \
    scripts/04_gene_expression.sh \
    scripts/validate_R_environment.R \
    metadata/L11H3_R_version.txt \
    metadata/L11H3_R_sessionInfo.txt \
    metadata/L11H3_R_package_versions.tsv \
    metadata/L11H3_R_sources_SHA256SUMS.txt \
    results/L11H3A_QC/sample_QC.tsv

sha256sum L11H3_gene_expression_handoff.tar.gz \
    > L11H3_gene_expression_handoff.sha256

ls -lh L11H3_gene_expression_handoff.tar.gz

echo "===== L11H3 COMPLETE ====="
