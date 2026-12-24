# Arabidopsis spatial DNA methylation

Reproducibility materials for **DNA methylation surrounding transposable elements predicts differential H3K27me3 responses in Arabidopsis** (Igor Kovalchuk, University of Lethbridge), manuscript Draft 4. Reproducibility package v1.0.0.

## Scientific scope

We reanalyze the experimental data of Zhao et al. (2022), GEO GSE183987, including mature-leaf RNA-seq GSE183985. The primary response is the difference in H3K27me3 enrichment between met1-3 and ddcc. WT mature-leaf measurements are predictors; training uses observed mutant responses on other chromosomes. This is genomic holdout prediction, not prediction of entirely unseen mutations. Candidate external data from Hure et al. (2026), GSE331299, did not meet response reproducibility criteria.

| Result | Incremental mean chromosome R² | 95% spatial bootstrap interval (500 kb) |
|---|---:|---:|
| Mature leaves: distance-resolved vs baseline | 0.066744 | 0.036744–0.111637 |
| Mature leaves: unique spatial CG | 0.035586 | 0.027286–0.045753 |
| Mature leaves: distance-resolved vs average | 0.010159 | 0.004144–0.017905 |
| Young shoots: distance-resolved vs average | 0.014495 | 0.007603–0.024761 |

The gene-expression extension did not improve pooled held-out performance. Original and later bootstrap runs use different random seeds; their intervals are labeled by analysis. Biological subgroup comparisons are exploratory, not causal tests.

## Contents

- `source_data/`: original publication summary tables, QC, source accession and checksum registries, density matrices and feature definitions. Historical analyses retained with explicit names.
- `results/L12E1_spatial_specificity/`: full TE feature subset, 249,512 held-out predictions, summary, increment and bootstrap tables for the new comparison.
- `results/L12E_biology/`: biological subgroup summaries and stratified CG comparisons.
- `results/L11I5_coverage_QC/`: reconstructed external dataset QC.
- `figures/`: exact embedded figures and legends from Draft 4. `manuscript_tables/`: tables extracted in manuscript order; see captions. `historical_tables/`: original publication tables (earlier figure/table numbering).
- `make_figures.py`: original publication plotting workflow (earlier numbering and figure layouts; outputs to ignored `publication/`).
- `scripts/analyze_biology.py`: full L12E biological subgroup calculations and figure generation.
- `scripts/verify_results.py`: independently recomputes L12E held-out performance, checks against the frozen original folds and validates bootstrap point estimates.
- `scripts/assemble_local.py`: adds original frozen workflow scripts and primary prediction matrices from the original local project. Used to assemble the versioned repository from the frozen analysis workspace.

## Quick verification

From repository root, in a Python environment with the packages in requirements.txt:

```bash
python scripts/verify_results.py
MPLBACKEND=Agg python scripts/analyze_biology.py results/L12E1_spatial_specificity reproduced/biology
```

To regenerate the original publication plots (not the exact Draft 4 numbering/layout), run `MPLBACKEND=Agg python make_figures.py`. The exact Draft 4 figures are preserved separately. The new spatial-specificity plot is available via `python scripts/plot_spatial_specificity.py`.

## Full analysis and archival data

This repository contains the original analysis workflow scripts, full original held-out prediction matrices and the additional spatial-specificity analysis. It contains sufficient data to audit the principal predictive results and reproduce the biological subgroup analysis. Large original methylome, BigWig, reference, model-input and intermediate files are not appropriate for normal GitHub Git storage; their exact provenance is recorded in `source_data/provenance/source_input_registry.tsv`. Full archival data and final repository DOI will be released separately. Original workflow paths and software environments (including HPC modules) may require adaptation for other machines. This is not a turnkey raw-read reconstruction package.

## Original data citation

Zhao et al. (2022), *DNA methylation underpins the epigenomic landscape regulating genome transcription in Arabidopsis*, Genome Biology, https://doi.org/10.1186/s13059-022-02768-x. Candidate external data: Hure et al. (2026), https://doi.org/10.1038/s41467-026-77108-9. Data are sourced from the original public repositories; their original terms apply.

## License and citation

Original analysis code is licensed under the MIT License. See LICENSE and DATA_LICENSE.md for licensing scope and third-party data conditions. Cite the manuscript and versioned repository/archival DOI when available; see CITATION.cff.


## Original computational environment

The `original_workflow/` directory preserves analysis
scripts from the original computational environment.
Some scripts require adjustment of project paths,
HPC modules and software environments before reuse.

The archived raw-read reconstruction workflow has
not been execution-tested as a standalone portable
pipeline.

The numerical results and held-out prediction
summaries were independently checked against the
frozen analysis snapshot.
