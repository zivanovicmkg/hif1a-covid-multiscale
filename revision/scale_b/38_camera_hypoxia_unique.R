# 1) Is the qc table in the same sample order as the count matrix (script 37 assumed it)?
# 2) Does Hallmark Hypoxia stay enriched without the genes it shares with inflammatory sets?
suppressPackageStartupMessages({library(edgeR); library(parallel)}); options(width = 200)
RNGkind("L'Ecuyer-CMRG"); set.seed(1); CORES <- detectCores()
sets <- strsplit(readLines("/home/marko-b2/.cache/gseapy/Enrichr.MSigDB_Hallmark_2020.gmt"), "\t")
names(sets) <- sapply(sets, `[`, 1); sets <- lapply(sets, function(x) unique(x[-c(1, 2)][nzchar(x[-c(1, 2)])]))
PANEL <- c("HIF1A","VEGFA","SLC2A1","LDHA","PDK1","IL6","TNF","CXCL8","STAT3","MMP9")
H <- "Hypoxia"; TN <- "TNF-alpha Signaling via NF-kB"; I6 <- "IL-6/JAK/STAT3 Signaling"; IR <- "Inflammatory Response"
stopifnot(all(c(H, TN, I6, IR) %in% names(sets)))
infl <- unique(unlist(sets[c(TN, I6, IR)]))
cat("Hypoxia genes:", length(sets[[H]]), "| shared with TNF:", length(intersect(sets[[H]], sets[[TN]])), "| IL-6:", length(intersect(sets[[H]], sets[[I6]])),
    "| Inflammatory:", length(intersect(sets[[H]], sets[[IR]])), "| any of the three:", length(intersect(sets[[H]], infl)), "\n")
VAR <- list("Hypoxia, full" = sets[[H]], "minus TNF set" = setdiff(sets[[H]], sets[[TN]]), "minus IL-6 set" = setdiff(sets[[H]], sets[[I6]]),
  "minus Inflammatory set" = setdiff(sets[[H]], sets[[IR]]), "minus all three" = setdiff(sets[[H]], infl), "minus all three and panel" = setdiff(sets[[H]], c(infl, PANEL)))
POS <- c(C1_GSE157103_ICU = "yes", C2_GSE212861_SDRA = "Covid19_SDRA", C3_GSE300696_severity = "Severe-Critical",
  N3_GSE300696_hosp_conv = "Hospitalized", N1_GSE152075_infection = "pos", N2_GSE171110_severe = "Severe Covid-19")
out <- list()
for (s in names(POS)) {
  cnt <- as.matrix(read.delim(file.path("revision/scale_b/counts", paste0("counts_", s, ".tsv")), row.names = 1, check.names = FALSE))
  qc <- read.delim(file.path("revision/scale_b/norm", paste0("qc_", s, ".tsv")), check.names = FALSE, colClasses = "character")
  key <- names(qc)[sapply(qc, function(v) !anyDuplicated(v) && setequal(v, colnames(cnt)))]
  if (!length(key)) { cat("\n===", s, ": NO KEY COLUMN | qc columns:", paste(names(qc), collapse = ", "), "| count columns:", paste(head(colnames(cnt), 3), collapse = ", "), "\n"); next }
  same <- identical(qc[[key[1]]], colnames(cnt)); qc <- qc[match(colnames(cnt), qc[[key[1]]]), ]; stopifnot(identical(qc[[key[1]]], colnames(cnt)))
  grp <- factor(ifelse(qc$group == POS[[s]], "pos", "neg"), levels = c("neg", "pos"))
  cat(sprintf("\n=== %s  pos=%d neg=%d | key '%s' | original order identical: %s\n", s, sum(grp == "pos"), sum(grp == "neg"), key[1], same))
  if (!startsWith(s, "C")) next
  y <- DGEList(counts = round(cnt), group = grp); y <- y[filterByExpr(y, group = grp, min.count = 10, min.total.count = 15), , keep.lib.sizes = FALSE]
  lcpm <- cpm(calcNormFactors(y, method = "TMM"), log = TRUE, prior.count = 2); design <- model.matrix(~grp)
  for (v in names(VAR)) { S <- sets; S[[H]] <- VAR[[v]]; idx <- ids2indices(S, rownames(lcpm), remove.empty = TRUE)
    r <- camera(lcpm, idx, design, contrast = 2)[H, ]; e <- camera(lcpm, idx, design, contrast = 2, inter.gene.cor = NA)[H, ]
    out[[length(out) + 1]] <- data.frame(contrast = substr(s, 1, 2), set = v, NGenes = r$NGenes, Direction = r$Direction, PValue = signif(r$PValue, 3), FDR = signif(r$FDR, 3),
      FDR_est_cor = signif(e$FDR, 3)) }
  full <- intersect(VAR[[1]], rownames(lcpm)); n <- length(intersect(VAR[["minus all three"]], rownames(lcpm)))
  p <- unlist(mclapply(1:1000, function(i) camera(lcpm, list(x = match(sample(full, n), rownames(lcpm))), design, contrast = 2)$PValue, mc.cores = CORES))
  obs <- camera(lcpm, list(x = match(intersect(VAR[["minus all three"]], rownames(lcpm)), rownames(lcpm))), design, contrast = 2)$PValue
  cat(sprintf("   random removal of %d Hypoxia genes, 1000 draws: median p %.3g | p without the shared genes %.3g | draws at least as weak: %.1f%%\n", length(full) - n, median(p), obs, 100 * mean(p >= obs)))
}
R <- do.call(rbind, out); cat("\n"); print(R, row.names = FALSE); write.csv(R, "revision/scale_b/results/camera_hypoxia_unique.csv", row.names = FALSE)
