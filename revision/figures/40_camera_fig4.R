# CAMERA with fixed (0.01) and estimated inter-gene correlation; variants of Hypoxia replace the Hypoxia set among the 50
suppressPackageStartupMessages(library(edgeR))
s <- strsplit(readLines("/home/marko-b2/.cache/gseapy/Enrichr.MSigDB_Hallmark_2020.gmt"), "\t"); names(s) <- sapply(s, `[`, 1); s <- lapply(s, function(x) unique(x[-(1:2)][nzchar(x[-(1:2)])]))
I <- c("TNF-alpha Signaling via NF-kB", "IL-6/JAK/STAT3 Signaling", "Inflammatory Response"); infl <- unique(unlist(s[I]))
K <- c(I, "Glycolysis", "Interferon Alpha Response", "Interferon Gamma Response"); V <- list("Hypoxia" = s$Hypoxia, "Hypoxia without shared" = setdiff(s$Hypoxia, infl), "Shared genes only" = intersect(s$Hypoxia, infl))
out <- list()
for (n in c("C1_GSE157103_ICU", "C2_GSE212861_SDRA", "C3_GSE300696_severity")) {
  ref <- read.delim(sprintf("revision/scale_b/norm/lcpm_%s_primary.tsv", n), check.names = FALSE); cnt <- as.matrix(read.delim(sprintf("revision/scale_b/counts/counts_%s.tsv", n), row.names = 1, check.names = FALSE))[, ref$GSM]
  pos <- c(C1 = "yes", C2 = "Covid19_SDRA", C3 = "Severe-Critical")[[substr(n, 1, 2)]]; g <- factor(ifelse(ref$group == pos, "pos", "neg"), levels = c("neg", "pos")); stopifnot(all(table(g) > 0))
  y <- DGEList(round(cnt), group = g); y <- y[filterByExpr(y, group = g, min.count = 10, min.total.count = 15), , keep.lib.sizes = FALSE]; X <- cpm(calcNormFactors(y, method = "TMM"), log = TRUE, prior.count = 2); D <- model.matrix(~g)
  for (v in names(V)) for (m in c("fixed", "estimated")) { S <- s; S$Hypoxia <- V[[v]]; r <- camera(X, ids2indices(S, rownames(X)), D, contrast = 2, inter.gene.cor = if (m == "fixed") 0.01 else NA)
    r <- r[if (v == "Hypoxia") c("Hypoxia", K) else "Hypoxia", ]; out[[length(out) + 1]] <- data.frame(contrast = substr(n, 1, 2), correlation = m, set = if (v == "Hypoxia") rownames(r) else v, direction = r$Direction, FDR = r$FDR) } }
R <- do.call(rbind, out); write.csv(R, "revision/figures/camera_fig4.csv", row.names = FALSE)
print(reshape(transform(R, k = paste(contrast, correlation, sep = "_"), FDR = paste(R$direction, signif(R$FDR, 2)))[, c("set", "k", "FDR")], idvar = "set", timevar = "k", direction = "wide"), row.names = FALSE)
