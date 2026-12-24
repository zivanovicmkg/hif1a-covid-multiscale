suppressPackageStartupMessages(library(edgeR))
cat("edgeR", as.character(packageVersion("edgeR")),
    "| limma", as.character(packageVersion("limma")), "|", R.version.string, "\n\n")
GENES <- c("HIF1A","VEGFA","SLC2A1","LDHA","PDK1","IL6","TNF","CXCL8","STAT3","MMP9")
sets <- c("C1_GSE157103_ICU","C2_GSE212861_SDRA","C3_GSE300696_severity",
          "N3_GSE300696_hosp_conv","N1_GSE152075_infection","N2_GSE171110_severe")
dir.create("revision/scale_b/norm", showWarnings = FALSE)

for (s in sets) {
  cnt <- read.delim(file.path("revision/scale_b/counts", paste0("counts_", s, ".tsv")),
                    row.names = 1, check.names = FALSE)
  ph  <- read.delim(file.path("revision/scale_b/counts", paste0("pheno_", s, ".tsv")),
                    check.names = FALSE)
  stopifnot(identical(colnames(cnt), ph$GSM))
  grp <- factor(ph$group)
  cat("===", s, "| samples", ncol(cnt), "| genes", nrow(cnt), "|",
      paste(levels(grp), table(grp), collapse = "  "), "\n")
  cat("   rowname examples:", paste(head(rownames(cnt), 3), collapse = ", "), "\n")
  hit <- GENES %in% rownames(cnt)
  if (!all(hit)) cat("   panel genes NOT in matrix:", paste(GENES[!hit], collapse = ", "), "\n")
  y <- DGEList(counts = round(as.matrix(cnt)), group = grp)
  keep <- filterByExpr(y, group = grp, min.count = 10, min.total.count = 15)
  cat("   genes kept by filterByExpr:", sum(keep), "of", length(keep), "\n")
  lost <- GENES[GENES %in% rownames(cnt) & !keep[match(GENES, rownames(cnt))] %in% TRUE]
  if (length(lost)) cat("   PANEL GENES REMOVED BY FILTER:", paste(lost, collapse = ", "), "\n")
  y <- y[keep, , keep.lib.sizes = FALSE]
  y <- calcNormFactors(y, method = "TMM")
  cat(sprintf("   TMM factors: min %.4f  median %.4f  max %.4f\n",
              min(y$samples$norm.factors), median(y$samples$norm.factors),
              max(y$samples$norm.factors)))
  lcpm <- cpm(y, log = TRUE, prior.count = 2)
  av <- intersect(GENES, rownames(lcpm))
  out <- data.frame(GSM = colnames(lcpm), group = as.character(grp),
                    t(lcpm[av, , drop = FALSE]), check.names = FALSE)
  write.table(out, file.path("revision/scale_b/norm", paste0("log2cpm_", s, ".tsv")),
              sep = "\t", quote = FALSE, row.names = FALSE)
  write.table(y$samples, file.path("revision/scale_b/norm", paste0("samples_", s, ".tsv")),
              sep = "\t", quote = FALSE)
  cat("   written log2CPM for", length(av), "panel genes\n\n")
}
