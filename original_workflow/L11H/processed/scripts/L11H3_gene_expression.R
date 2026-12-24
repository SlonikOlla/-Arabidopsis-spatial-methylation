
suppressPackageStartupMessages({
    library(tximport)
    library(DESeq2)
})

options(stringsAsFactors=FALSE)

OUT <- "results/L11H3_gene_expression"

stopifnot(!dir.exists(OUT))

dir.create(OUT,recursive=TRUE)

write_tsv <- function(x,name) {

    write.table(
        x,
        file.path(OUT,name),
        sep="\t",
        quote=FALSE,
        row.names=FALSE
    )

}

write_matrix <- function(x,name,id="gene") {

    z <- data.frame(
        ID=rownames(x),
        x,
        check.names=FALSE
    )

    names(z)[1] <- id

    write_tsv(z,name)

}

writeLines(
    capture.output(sessionInfo()),
    file.path(OUT,"sessionInfo.txt")
)

samples <- read.delim(
    "results/L11H3A_QC/sample_QC.tsv",
    check.names=FALSE
)

stopifnot(
    nrow(samples)==9,
    !anyDuplicated(samples$run)
)

samples$genotype <- factor(
    samples$genotype,
    levels=c("WT","ddcc","met1")
)

stopifnot(
    all(table(samples$genotype)==3)
)

rownames(samples) <- samples$run

files <- setNames(
    samples$quant_file,
    samples$run
)

stopifnot(all(file.exists(files)))

tx2gene <- read.delim(
    "reference/tx2gene.tsv"
)

stopifnot(
    nrow(tx2gene)==58205,
    !anyDuplicated(tx2gene$transcript)
)

cat("\n===== L11H3B: TXIMPORT =====\n")

txi <- tximport(
    files,
    type="salmon",
    tx2gene=tx2gene,
    countsFromAbundance="no",
    dropInfReps=TRUE
)

stopifnot(
    nrow(txi$counts)==36797,
    ncol(txi$counts)==9,
    identical(
        colnames(txi$counts),
        rownames(samples)
    ),
    all(is.finite(txi$counts)),
    all(txi$counts>=0)
)

saveRDS(
    txi,
    file.path(OUT,"tximport.rds")
)

write_matrix(
    txi$counts,
    "gene_estimated_counts.tsv"
)

write_matrix(
    txi$abundance,
    "gene_TPM.tsv"
)

write_matrix(
    txi$length,
    "gene_effective_lengths.tsv"
)

cat("Aggregated genes:",nrow(txi$counts),"\n")

cat("\n===== COUNT CONSERVATION QC =====\n")

count_qc <- data.frame(
    run=samples$run,
    transcript_counts=vapply(
        files,
        function(f) {
            sum(read.delim(f)$NumReads)
        },
        numeric(1)
    ),
    gene_counts=colSums(txi$counts)
)

count_qc$difference <-
    count_qc$gene_counts -
    count_qc$transcript_counts

stopifnot(
    all(abs(count_qc$difference)<0.1)
)

print(count_qc)

write_tsv(
    count_qc,
    "count_conservation_QC.tsv"
)

cat("COUNT CONSERVATION PASS\n")

cat("\n===== CREATE DESEQ2 DATASET =====\n")

dds_all <- DESeqDataSetFromTximport(
    txi,
    colData=samples,
    design=~genotype
)

wt <- samples$run[
    samples$genotype=="WT"
]

mut_met1 <- samples$run[
    samples$genotype=="met1"
]

mut_ddcc <- samples$run[
    samples$genotype=="ddcc"
]

# Conventional DE eligibility.
keep <- rowSums(counts(dds_all)>=10)>=3

# Separate basal-only predictive eligibility.
# At least 10 counts in all three WT libraries.
basal_keep <- rowSums(
    counts(dds_all)[,wt,drop=FALSE]>=10
)==3

stopifnot(all(!basal_keep | keep))

filter_table <- data.frame(
    gene=rownames(dds_all),
    retained_DE=keep,
    eligible_basal_prediction=basal_keep,
    total_counts=rowSums(counts(dds_all)),
    WT_mean_TPM=rowMeans(
        txi$abundance[,wt,drop=FALSE]
    )
)

write_tsv(
    filter_table,
    "gene_filter.tsv"
)

cat("Annotated genes:",nrow(dds_all),"\n")
cat("DE eligible genes:",sum(keep),"\n")
cat("Basal eligible genes:",sum(basal_keep),"\n")

dds <- dds_all[keep,]

cat("\n===== DESEQ2 MODEL FIT =====\n")

dds <- DESeq(
    dds,
    parallel=FALSE
)

saveRDS(
    dds,
    file.path(OUT,"DESeq2_fitted.rds")
)

write_matrix(
    counts(dds,normalized=TRUE),
    "normalized_gene_counts.tsv"
)

nf <- normalizationFactors(dds)

if (!is.null(nf)) {

    factors <- data.frame(
        run=colnames(dds),
        median_normalization_factor=
            apply(nf,2,median),
        normalized_library_sum=
            colSums(counts(dds,normalized=TRUE))
    )

    print(factors)

    write_tsv(
        factors,
        "normalization_QC.tsv"
    )

}

cat("\n===== L11H3C: BIOLOGICAL REPLICATE QC =====\n")

vsd <- varianceStabilizingTransformation(
    dds,
    blind=TRUE
)

v <- assay(vsd)

write_matrix(
    v,
    "VST_expression.tsv"
)

cor_pearson <- cor(
    v,
    method="pearson"
)

cor_spearman <- cor(
    v,
    method="spearman"
)

write_matrix(
    cor_pearson,
    "sample_Pearson.tsv",
    id="sample"
)

write_matrix(
    cor_spearman,
    "sample_Spearman.tsv",
    id="sample"
)

cat("\n===== SAMPLE CORRELATIONS =====\n")

print(round(cor_pearson,4))

variances <- apply(v,1,var)

top <- order(
    variances,
    decreasing=TRUE
)[seq_len(min(500,nrow(v)))]

pc <- prcomp(
    t(v[top,,drop=FALSE]),
    center=TRUE,
    scale.=FALSE
)

pv <- 100*pc$sdev^2/sum(pc$sdev^2)

pca <- data.frame(
    run=rownames(pc$x),
    genotype=samples[
        rownames(pc$x),"genotype"
    ],
    PC1=pc$x[,1],
    PC2=pc$x[,2],
    PC3=pc$x[,3]
)

write_tsv(
    pca,
    "PCA_coordinates.tsv"
)

write_tsv(
    data.frame(
        PC=seq_along(pv),
        variance_percent=pv
    ),
    "PCA_variance.tsv"
)

cat("\n===== PCA =====\n")

print(pca)

cat("PC1 variance:",pv[1],"%\n")
cat("PC2 variance:",pv[2],"%\n")

cols <- c(
    WT="#397BB5",
    ddcc="#29947C",
    met1="#C78C3D"
)

pdf(
    file.path(OUT,"RNAseq_PCA.pdf"),
    width=8,
    height=6.5
)

plot(
    pca$PC1,
    pca$PC2,
    col=cols[as.character(pca$genotype)],
    pch=19,
    cex=1.7,
    xlab=sprintf("PC1 (%.1f%%)",pv[1]),
    ylab=sprintf("PC2 (%.1f%%)",pv[2]),
    main="Mature-leaf RNA-seq"
)

text(
    pca$PC1,
    pca$PC2,
    labels=paste0(
        pca$genotype,
        "_R",
        samples[pca$run,"replicate"]
    ),
    pos=3,
    cex=.85
)

legend(
    "topright",
    legend=names(cols),
    col=cols,
    pch=19,
    bty="n"
)

dev.off()

pdf(
    file.path(OUT,"sample_distance.pdf"),
    width=9,
    height=8
)

heatmap(
    as.matrix(dist(t(v))),
    symm=TRUE,
    margins=c(10,10),
    main="Sample distances (VST)"
)

dev.off()

rep_rows <- list()
k <- 0

for (g in levels(samples$genotype)) {

    ids <- samples$run[
        samples$genotype==g
    ]

    pairs <- combn(ids,2)

    for (j in seq_len(ncol(pairs))) {

        a <- pairs[1,j]
        b <- pairs[2,j]

        k <- k+1

        rep_rows[[k]] <- data.frame(
            genotype=g,
            sample1=a,
            sample2=b,
            pearson=cor_pearson[a,b],
            spearman=cor_spearman[a,b]
        )

    }

}

rep_qc <- do.call(rbind,rep_rows)

cat("\n===== BIOLOGICAL REPLICATE QC =====\n")

print(rep_qc)

write_tsv(
    rep_qc,
    "replicate_QC.tsv"
)

cat("\n===== L11H3D: DIFFERENTIAL EXPRESSION =====\n")

contrasts <- list(
    met1_vs_WT=c("genotype","met1","WT"),
    ddcc_vs_WT=c("genotype","ddcc","WT"),
    met1_vs_ddcc=c("genotype","met1","ddcc")
)

summary_rows <- list()
result_tables <- list()

for (nm in names(contrasts)) {

    res <- results(
        dds,
        contrast=contrasts[[nm]],
        alpha=.05
    )

    q <- data.frame(
        gene=rownames(res),
        as.data.frame(res),
        check.names=FALSE
    )

    result_tables[[nm]] <- q

    write_tsv(
        q,
        paste0(nm,".tsv")
    )

    valid <- !is.na(q$padj)
    sig <- valid & q$padj<.05

    summary_rows[[nm]] <- data.frame(
        contrast=nm,
        retained_genes=nrow(q),
        valid_pvalue=sum(!is.na(q$pvalue)),
        valid_padj=sum(valid),
        FDR_005=sum(sig),
        up=sum(sig & q$log2FoldChange>0),
        down=sum(sig & q$log2FoldChange<0),
        up_LFC1=sum(
            sig & q$log2FoldChange>=1
        ),
        down_LFC1=sum(
            sig & q$log2FoldChange<= -1
        )
    )

    pdf(
        file.path(
            OUT,
            paste0(nm,"_MA.pdf")
        ),
        width=7,
        height=5.5
    )

    plotMA(
        res,
        ylim=c(-6,6),
        alpha=.05,
        main=nm
    )

    dev.off()

}

de_summary <- do.call(
    rbind,
    summary_rows
)

rownames(de_summary) <- NULL

write_tsv(
    de_summary,
    "DE_summary.tsv"
)

cat("\n===== DIFFERENTIAL EXPRESSION SUMMARY =====\n")

print(de_summary)

a <- result_tables$met1_vs_WT
b <- result_tables$ddcc_vs_WT
c <- result_tables$met1_vs_ddcc

stopifnot(
    identical(a$gene,b$gene),
    identical(a$gene,c$gene)
)

response <- data.frame(
    gene=c$gene,

    eligible_basal_prediction=
        filter_table$eligible_basal_prediction[
            match(c$gene,filter_table$gene)
        ],

    baseMean=c$baseMean,

    WT_mean_TPM=rowMeans(
        txi$abundance[c$gene,wt,drop=FALSE]
    ),

    met1_mean_TPM=rowMeans(
        txi$abundance[c$gene,mut_met1,drop=FALSE]
    ),

    ddcc_mean_TPM=rowMeans(
        txi$abundance[c$gene,mut_ddcc,drop=FALSE]
    ),

    met1_vs_WT_LFC=a$log2FoldChange,
    ddcc_vs_WT_LFC=b$log2FoldChange,
    met1_vs_ddcc_LFC=c$log2FoldChange,

    met1_vs_ddcc_SE=c$lfcSE,
    met1_vs_ddcc_pvalue=c$pvalue,
    met1_vs_ddcc_padj=c$padj
)

write_tsv(
    response,
    "gene_response_targets.tsv"
)

delta <- with(
    response,
    met1_vs_WT_LFC -
    ddcc_vs_WT_LFC -
    met1_vs_ddcc_LFC
)

identity_qc <- data.frame(
    n_finite=sum(is.finite(delta)),
    median_absolute_discrepancy=
        median(abs(delta),na.rm=TRUE),
    maximum_absolute_discrepancy=
        max(abs(delta),na.rm=TRUE),
    n_discrepancy_above_001=
        sum(abs(delta)>.01,na.rm=TRUE)
)

cat("\n===== LFC IDENTITY QC =====\n")

print(identity_qc)

write_tsv(
    identity_qc,
    "LFC_identity_QC.tsv"
)

cat("\n===== BASAL PREDICTIVE POPULATION =====\n")

predict_qc <- data.frame(
    basal_eligible=sum(
        response$eligible_basal_prediction
    ),
    basal_eligible_finite_LFC=sum(
        response$eligible_basal_prediction &
        is.finite(response$met1_vs_ddcc_LFC)
    ),
    basal_eligible_finite_SE=sum(
        response$eligible_basal_prediction &
        is.finite(response$met1_vs_ddcc_SE)
    )
)

print(predict_qc)

write_tsv(
    predict_qc,
    "predictive_population_QC.tsv"
)

writeLines(
    capture.output(sessionInfo()),
    file.path(OUT,"sessionInfo_final.txt")
)

file.create(
    file.path(OUT,"COMPLETE")
)

cat("\n===== L11H3 GENE EXPRESSION COMPLETE =====\n")

