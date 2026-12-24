suppressPackageStartupMessages(library(edgeR))
cat("edgeR", as.character(packageVersion("edgeR")),
    "| limma", as.character(packageVersion("limma")), "\n")
GMT <- "/home/marko-b2/.cache/gseapy/Enrichr.MSigDB_Hallmark_2020.gmt"
PANEL <- c("HIF1A","VEGFA","SLC2A1","LDHA","PDK1","IL6","TNF","CXCL8","STAT3","MMP9")
KEY <- c("Hypoxia","Glycolysis","TNF-alpha Signaling via NF-kB","Inflammatory Response",
         "Interferon Alpha Response","Interferon Gamma Response","IL-6/JAK/STAT3 Signaling")
sets <- strsplit(readLines(GMT), "\t")
names(sets) <- sapply(sets, `[`, 1)
sets <- lapply(sets, function(x) unique(x[-c(1, 2)][nzchar(x[-c(1, 2)])]))
cat("gene sets:", length(sets), "\n\n")

POS <- c(C1_GSE157103_ICU = "yes", C2_GSE212861_SDRA = "Covid19_SDRA",
         C3_GSE300696_severity = "Severe-Critical", N3_GSE300696_hosp_conv = "Hospitalized",
         N1_GSE152075_infection = "pos", N2_GSE171110_severe = "Severe Covid-19")

for (s in names(POS)) {
  cnt <- read.delim(file.path("revision/scale_b/counts", paste0("counts_", s, ".tsv")),
                    row.names = 1, check.names = FALSE)
  qc <- read.delim(file.path("revision/scale_b/norm", paste0("qc_", s, ".tsv")), check.names = FALSE)
  grp <- factor(ifelse(qc$group == POS[[s]], "pos", "neg"), levels = c("neg", "pos"))
  y <- DGEList(counts = round(as.matrix(cnt)), group = grp)
  keep <- filterByExpr(y, group = grp, min.count = 10, min.total.count = 15)
  y <- calcNormFactors(y[keep, , keep.lib.sizes = FALSE], method = "TMM")
  lcpm <- cpm(y, log = TRUE, prior.count = 2)
  design <- model.matrix(~grp)
  for (mode in c("full", "panel_removed")) {
    S <- if (mode == "full") sets else lapply(sets, function(g) setdiff(g, PANEL))
    idx <- ids2indices(S, rownames(lcpm), remove.empty = TRUE)
    res <- camera(lcpm, idx, design, contrast = 2)
    res$set <- rownames(res)
    k <- res[res$set %in% KEY, c("set", "NGenes", "Direction", "PValue", "FDR")]
    cat(sprintf("=== %s [%s]  pos=%d neg=%d\n", s, mode, sum(grp == "pos"), sum(grp == "neg")))
    for (i in seq_len(nrow(k)))
      cat(sprintf("   %-32s n=%3d  %-4s  p=%.3g  FDR=%.3g\n",
                  k$set[i], k$NGenes[i], k$Direction[i], k$PValue[i], k$FDR[i]))
    if (mode == "full") {
      top <- head(res[order(res$PValue), c("set", "NGenes", "Direction", "FDR")], 3)
      cat("   top 3 overall:", paste(sprintf("%s (%s, FDR %.2g)", top$set, top$Direction, top$FDR),
                                     collapse = "; "), "\n")
      write.csv(res[order(res$PValue), ],
                file.path("revision/scale_b/results", paste0("camera_", s, ".csv")), row.names = FALSE)
    }
  }
  cat("\n")
}
