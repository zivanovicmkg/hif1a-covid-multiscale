suppressPackageStartupMessages(library(edgeR))
cat("edgeR", as.character(packageVersion("edgeR")), "|", R.version.string, "\n\n")
GENES <- c("HIF1A","VEGFA","SLC2A1","LDHA","PDK1","IL6","TNF","CXCL8","STAT3","MMP9")
sets <- c("C1_GSE157103_ICU","C2_GSE212861_SDRA","C3_GSE300696_severity",
          "N3_GSE300696_hosp_conv","N1_GSE152075_infection","N2_GSE171110_severe")

run <- function(cnt, grp, tag, s) {
  y <- DGEList(counts = round(as.matrix(cnt)), group = grp)
  keep <- filterByExpr(y, group = grp, min.count = 10, min.total.count = 15)
  lost <- setdiff(GENES, rownames(y)[keep])
  lost <- intersect(lost, rownames(y))
  y <- y[keep, , keep.lib.sizes = FALSE]
  y <- calcNormFactors(y, method = "TMM")
  lcpm <- cpm(y, log = TRUE, prior.count = 2)
  av <- intersect(GENES, rownames(lcpm))
  out <- data.frame(GSM = colnames(lcpm), group = as.character(grp),
                    t(lcpm[av, , drop = FALSE]), check.names = FALSE)
  write.table(out, file.path("revision/scale_b/norm", paste0("lcpm_", s, "_", tag, ".tsv")),
              sep = "\t", quote = FALSE, row.names = FALSE)
  cat(sprintf("   %-9s n=%3d  kept %5d genes  panel kept %2d  removed: %s\n",
              tag, ncol(cnt), sum(keep), length(av),
              if (length(lost)) paste(lost, collapse = ",") else "none"))
}

for (s in sets) {
  cnt <- read.delim(file.path("revision/scale_b/counts", paste0("counts_", s, ".tsv")),
                    row.names = 1, check.names = FALSE)
  qc <- read.delim(file.path("revision/scale_b/norm", paste0("qc_", s, ".tsv")), check.names = FALSE)
  stopifnot(identical(colnames(cnt), qc$GSM))
  cat("===", s, "\n")
  run(cnt, factor(qc$group), "primary", s)
  keepS <- !as.logical(qc$qc_flag)
  if (sum(!keepS) == 0) {
    cat("   sensitivity: no flagged samples, identical to primary\n")
    file.copy(file.path("revision/scale_b/norm", paste0("lcpm_", s, "_primary.tsv")),
              file.path("revision/scale_b/norm", paste0("lcpm_", s, "_sens.tsv")), overwrite = TRUE)
  } else {
    cat(sprintf("   dropping %d flagged: %s\n", sum(!keepS),
                paste(table(qc$group[!keepS]), names(table(qc$group[!keepS])), collapse = ", ")))
    run(cnt[, keepS, drop = FALSE], factor(qc$group[keepS]), "sens", s)
  }
  cat("\n")
}
