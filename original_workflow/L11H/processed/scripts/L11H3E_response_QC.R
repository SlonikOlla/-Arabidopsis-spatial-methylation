
suppressPackageStartupMessages(
    library(DESeq2)
)

OUT <- "results/L11H3_gene_expression"

dds <- readRDS(
    file.path(OUT,"DESeq2_fitted.rds")
)

x <- read.delim(
    file.path(OUT,"gene_response_targets.tsv")
)

stopifnot(
    identical(x$gene,rownames(dds))
)

cat("===== FITTED COEFFICIENTS =====\n")

print(resultsNames(dds))

b <- coef(dds)

stopifnot(
    all(
        c(
            "genotype_met1_vs_WT",
            "genotype_ddcc_vs_WT"
        ) %in% colnames(b)
    )
)

x$coefficient_met1 <-
    b[,"genotype_met1_vs_WT"]

x$coefficient_ddcc <-
    b[,"genotype_ddcc_vs_WT"]

x$coefficient_difference <-
    x$coefficient_met1 -
    x$coefficient_ddcc

x$identity_discrepancy <-
    x$met1_vs_WT_LFC -
    x$ddcc_vs_WT_LFC -
    x$met1_vs_ddcc_LFC

x$contrast_coefficient_discrepancy <-
    x$met1_vs_ddcc_LFC -
    x$coefficient_difference

cts <- counts(dds)

for (g in c("WT","ddcc","met1")) {

    ids <- colData(dds)$genotype==g

    x[[paste0(g,"_total_counts")]] <-
        rowSums(cts[,ids,drop=FALSE])

}

x$both_mutants_zero <-
    x$met1_total_counts==0 &
    x$ddcc_total_counts==0

x$WT_met1_zero <-
    x$WT_total_counts==0 &
    x$met1_total_counts==0

x$WT_ddcc_zero <-
    x$WT_total_counts==0 &
    x$ddcc_total_counts==0

x$any_contrast_both_zero <-
    x$both_mutants_zero |
    x$WT_met1_zero |
    x$WT_ddcc_zero

bad <- abs(x$identity_discrepancy)>.01

bad_coef <-
    abs(x$contrast_coefficient_discrepancy)>.01

summarize_population <- function(q,label) {

    data.frame(
        population=label,
        genes=sum(q),

        identity_discrepancies=
            sum(q & bad),

        coefficient_discrepancies=
            sum(q & bad_coef),

        both_mutants_zero=
            sum(q & x$both_mutants_zero),

        identity_discrepancies_zero_explained=
            sum(
                q & bad &
                x$any_contrast_both_zero
            ),

        maximum_coefficient_discrepancy=
            max(
                abs(
                    x$contrast_coefficient_discrepancy[q]
                ),
                na.rm=TRUE
            )
    )

}

summary <- rbind(
    summarize_population(
        rep(TRUE,nrow(x)),
        "all_DE_genes"
    ),

    summarize_population(
        x$eligible_basal_prediction,
        "basal_predictive_genes"
    )
)

cat("\n===== RESPONSE INTEGRITY SUMMARY =====\n")

print(summary)

write.table(
    summary,
    file.path(OUT,"response_integrity_QC.tsv"),
    sep="\t",
    row.names=FALSE,
    quote=FALSE
)

write.table(
    x,
    file.path(OUT,"gene_response_targets_QC.tsv"),
    sep="\t",
    row.names=FALSE,
    quote=FALSE
)

write.table(
    x[bad | bad_coef,],
    file.path(OUT,"LFC_discrepant_genes.tsv"),
    sep="\t",
    row.names=FALSE,
    quote=FALSE
)

cat("\n===== EXAMPLES OF DISCREPANCIES =====\n")

print(
    head(
        x[bad | bad_coef,c(
            "gene",
            "eligible_basal_prediction",
            "identity_discrepancy",
            "contrast_coefficient_discrepancy",
            "WT_total_counts",
            "met1_total_counts",
            "ddcc_total_counts"
        )],
        15
    )
)

cat("\n===== RESPONSE INTEGRITY AUDIT COMPLETE =====\n")
