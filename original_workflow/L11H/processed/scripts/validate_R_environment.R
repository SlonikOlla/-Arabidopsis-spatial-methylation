
suppressPackageStartupMessages({
    library(tximport)
    library(DESeq2)
    library(BiocParallel)
})

cat("===== PACKAGE VERSION VALIDATION =====\n")

required <- c(
    "BH",
    "tximport",
    "BiocParallel",
    "SummarizedExperiment",
    "DESeq2"
)

for (p in required) {

    stopifnot(
        requireNamespace(p,quietly=TRUE)
    )

    cat(
        p,
        as.character(packageVersion(p)),
        "PASS\n"
    )

}

stopifnot(
    packageVersion("BH")==
        package_version("1.87.0-1")
)

cat("\n===== BIOCPARALLEL FUNCTIONAL TEST =====\n")

z <- bplapply(
    1:5,
    function(x) x*x,
    BPPARAM=SerialParam()
)

observed <- as.numeric(unlist(z))
expected <- as.numeric((1:5)^2)

cat("Observed:",observed,"\n")
cat("Expected:",expected,"\n")

stopifnot(
    length(observed)==length(expected),
    all(is.finite(observed)),
    isTRUE(all.equal(observed,expected))
)

cat("BIOCPARALLEL FUNCTIONAL TEST PASS\n")

cat("\n===== DESEQ2 FUNCTIONAL TEST =====\n")

set.seed(20261220)

dds <- makeExampleDESeqDataSet(
    n=1000,
    m=6
)

dds <- DESeq(
    dds,
    fitType="mean",
    quiet=TRUE,
    parallel=FALSE
)

res <- results(dds)

stopifnot(
    nrow(res)==1000,
    any(is.finite(res$log2FoldChange))
)

cat(
    "Genes tested:",nrow(res),"\n"
)

cat(
    "Finite LFC estimates:",
    sum(is.finite(res$log2FoldChange)),
    "\n"
)

cat("DESEQ2 FUNCTIONAL TEST PASS\n")

cat("\n===== TXIMPORT FUNCTIONAL TEST =====\n")

samples <- read.delim(
    "results/L11H3A_QC/sample_QC.tsv"
)

tx2gene <- read.delim(
    "reference/tx2gene.tsv"
)

files <- setNames(
    samples$quant_file[1:2],
    samples$run[1:2]
)

stopifnot(all(file.exists(files)))

txi <- tximport(
    files,
    type="salmon",
    tx2gene=tx2gene,
    countsFromAbundance="no",
    dropInfReps=TRUE
)

stopifnot(
    nrow(txi$counts)==36797,
    ncol(txi$counts)==2,
    all(is.finite(txi$counts)),
    all(txi$counts>=0)
)

cat(
    "Aggregated genes:",
    nrow(txi$counts),"\n"
)

cat("TXIMPORT FUNCTIONAL TEST PASS\n")

cat("\n===== SESSION INFORMATION =====\n")

print(sessionInfo())

writeLines(
    capture.output(sessionInfo()),
    "metadata/L11H3_R_sessionInfo.txt"
)

packages <- as.data.frame(
    installed.packages(
        lib.loc=Sys.getenv("R_LIBS_USER")
    )
)

write.table(
    packages[,c("Package","Version","Built")],
    "metadata/L11H3_R_package_versions.tsv",
    sep="\t",
    quote=FALSE,
    row.names=FALSE
)

file.create(
    "metadata/L11H3_R_packages.PASS"
)

cat("\n===== ALL R FUNCTIONAL TESTS PASS =====\n")
