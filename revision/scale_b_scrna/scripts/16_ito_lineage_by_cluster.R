# Lineage of the authors' clusters, measured on the authors' own raw UMI counts (35,759 cells).
suppressMessages({library(Matrix); library(SeuratObject)}); options(width = 250)
D <- "/home/marko-b2/COVID_AI_Project/revision_mbr/ito_seurat"; OUT <- "revision/scale_b_scrna/results"
o <- readRDS(file.path(D, "240117_jamb_sctransform.rds"))
md <- attr(o, "meta.data"); cnt <- attr(attr(o, "assays")$RNA, "counts")
stopifnot(identical(colnames(cnt), rownames(md)))
keep <- !is.na(md$sample); cnt <- cnt[, keep]; md <- md[keep, ]; stopifnot(ncol(cnt) == 35759)
cat("cells:", ncol(cnt), "| genes:", nrow(cnt), "| gene name examples:", paste(head(rownames(cnt), 5), collapse = ", "), "\n")
LIN <- list(neutrophil = c("FCGR3B","CSF3R","CXCR2","FPR1","MNDA","CXCR1","MME","SELL"),
  T = c("CD3E","CD3D","CD3G","CD2","IL7R","TRAC","CD5","LCK"), NK = c("NKG7","GNLY","KLRD1","KLRF1","PRF1","GZMB","GZMA"),
  B = c("CD79A","CD79B","MS4A1","CD19","BANK1","IGHM"), monocyte = c("CD14","LYZ","FCN1","VCAN","CSF1R","CD68","MS4A7"),
  MHCII = c("HLA-DRA","HLA-DRB1","HLA-DPA1","HLA-DPB1","CD74"), platelet = c("PPBP","PF4","GP9","ITGA2B","TUBB1"),
  erythroid = c("HBB","HBA1","HBA2","ALAS2","SLC4A1"),
  granule1 = c("ELANE","MPO","AZU1","PRTN3","CTSG"), granule2 = c("LTF","LCN2","CAMP","MMP8","CEACAM8","OLFM4"))
tot <- Matrix::colSums(cnt); calls <- list(); any1 <- list()
for (k in names(LIN)) { have <- intersect(LIN[[k]], rownames(cnt)); cat(sprintf("  %-10s %d/%d genes present\n", k, length(have), length(LIN[[k]])))
  n <- Matrix::colSums(cnt[have, , drop = FALSE] > 0); calls[[k]] <- n >= 2; any1[[k]] <- n >= 1 }
C <- as.data.frame(calls); cl <- as.character(md$seurat_clusters); ord <- as.character(sort(as.integer(unique(cl))))
pct <- function(df, g) round(100 * as.matrix(aggregate(df, list(g), mean)[, -1]), 1)
P <- pct(C, factor(cl, ord)); rownames(P) <- ord
info <- data.frame(cells = as.integer(table(factor(cl, ord))), median_umi = as.numeric(tapply(tot, factor(cl, ord), median)),
  authors_label = as.character(tapply(as.character(md$condition4), factor(cl, ord), function(x) names(sort(table(x), decreasing = TRUE))[1])), row.names = ord)
cat("\nper authors' cluster: percent of cells with >= 2 distinct markers of the lineage\n"); print(cbind(info, P))
G <- pct(as.data.frame(any1)[, c("granule1", "granule2")], factor(cl, ord)); rownames(G) <- ord
cat("\npercent of cells with >= 1 granule gene (granule1 = primary, granule2 = secondary)\n"); print(cbind(info["authors_label"], G))
lin8 <- c("T", "NK", "B", "monocyte", "MHCII", "platelet", "erythroid")
verdict <- data.frame(neutrophil_pct = P[, "neutrophil"], top_other = lin8[apply(P[, lin8, drop = FALSE], 1, which.max)], top_other_pct = apply(P[, lin8, drop = FALSE], 1, max), row.names = ord)
verdict$neutrophil_cluster <- verdict$neutrophil_pct > verdict$top_other_pct
cat("\nverdict per cluster:\n"); print(cbind(info, verdict))
isn <- verdict[cl, "neutrophil_cluster"]
cat("\ncells per patient and authors' cluster:\n"); print(table(md$sample_named, factor(cl, ord)))
res <- data.frame(authors_cells = as.integer(table(md$sample_named)), in_neutrophil_clusters = as.integer(tapply(isn, md$sample_named, sum)))
rownames(res) <- names(table(md$sample_named)); res$pct <- round(100 * res$in_neutrophil_clusters / res$authors_cells, 1)
res$neut_ge350umi <- as.integer(tapply(isn & tot >= 350, md$sample_named, sum)); res$median_umi_neut <- as.numeric(tapply(ifelse(isn, tot, NA), md$sample_named, median, na.rm = TRUE))
cat("\nper patient: cells inside clusters judged neutrophil\n"); print(res)
cat("\nauthors' maturity label vs cluster verdict:\n"); print(table(as.character(md$condition4), ifelse(isn, "neutrophil_cluster", "other_lineage_cluster")))
write.csv(cbind(info, P, G, verdict), file.path(OUT, "ito_cluster_lineage.csv")); write.csv(res, file.path(OUT, "ito_patient_neutrophils.csv"))
writeMM(cnt, file.path(D, "ito_counts.mtx")); writeLines(rownames(cnt), file.path(D, "ito_genes.txt")); write.csv(cbind(md, total_umi = tot), file.path(D, "ito_meta_35759.csv"))
cat("\nexported counts, genes and metadata for the 35,759 cells to", D, "\n")
