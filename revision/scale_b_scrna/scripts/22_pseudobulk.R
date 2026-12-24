# Neutrophil pseudobulk per patient under the rules locked in plan section 10.1
suppressPackageStartupMessages({library(DropletUtils); library(scDblFinder); library(SingleCellExperiment); library(edgeR); library(Matrix); library(rhdf5); library(parallel)})
options(width = 200); RNGkind("L'Ecuyer-CMRG"); set.seed(1); CORES <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "8")); dir.create("out_pb", showWarnings = FALSE)
GRP <- c(S2706 = "Weaned", S2708 = "Weaned", S2753 = "NonWeaned", S2765 = "NonWeaned", S3116 = "NonWeaned"); W <- GRP == "Weaned"
P5 <- c("HIF1A","LDHA","STAT3","MMP9","PDK1"); P10 <- c(P5, "VEGFA","SLC2A1","IL6","TNF","CXCL8")
L <- list(neut = c("FCGR3B","CSF3R","CXCR2","FPR1","MNDA","CXCR1","MME","SELL"), T = c("CD3E","CD3D","CD3G","CD2","IL7R","TRAC","CD5","LCK"),
  NK = c("NKG7","GNLY","KLRD1","KLRF1","PRF1","GZMB","GZMA"), B = c("CD79A","CD79B","MS4A1","CD19","BANK1","IGHM"),
  mono = c("CD14","LYZ","FCN1","VCAN","CSF1R","CD68","MS4A7"), plt = c("PPBP","PF4","GP9","ITGA2B","TUBB1"), ery = c("HBB","HBA1","HBA2","ALAS2","SLC4A1"))
stopifnot(!length(intersect(P10, unlist(L))))
SET <- data.frame(name = c("10000/200","10000/150","5000/200","15000/200"), N = c(10000,10000,5000,15000), floor = c(200,150,200,200))
load1 <- function(s) {
  fp <- list.files("raw", pattern = paste0("_", sub("S", "", s), "-.*h5$"), full.names = TRUE); stopifnot(length(fp) == 1); rd <- function(k) as.vector(h5read(fp, paste0("matrix/", k)))
  m <- sparseMatrix(i = as.integer(rd("indices")), p = as.integer(rd("indptr")), x = as.numeric(rd("data")), dims = as.integer(rd("shape")), index1 = FALSE)
  dimnames(m) <- list(make.unique(rd("features/name")), rd("barcodes")); stopifnot(all(c(P10, unlist(L)) %in% rownames(m)))
  tot <- Matrix::colSums(m); a <- Matrix::rowSums(m[, tot > 0 & tot <= 20]); ord <- order(-tot)
  r <- lapply(seq_len(nrow(SET)), function(i) { sel <- head(ord, SET$N[i]); x <- m[, sel[tot[sel] >= SET$floor[i]]]
    n <- sapply(L, function(g) Matrix::colSums(x[g, ] > 0)); neut <- n[, "neut"] >= 2 & apply(n[, -1], 1, max) < 2
    set.seed(1); d <- tryCatch(suppressWarnings(as.character(scDblFinder(SingleCellExperiment(list(counts = x)), verbose = FALSE)$scDblFinder.class) == "doublet"), error = function(e) { message(s, " scDblFinder: ", conditionMessage(e)); rep(NA, ncol(x)) })
    list(x = x[, neut & !(d %in% TRUE)], info = data.frame(setting = SET$name[i], patient = s, group = GRP[[s]], selected = ncol(x), neutrophil = sum(neut), doublets_removed = sum(neut & d), used = sum(neut & !(d %in% TRUE)))) })
  list(amb = a / sum(a), r = r)
}
D <- mclapply(names(GRP), load1, mc.cores = 5); names(D) <- names(GRP); bad <- sapply(D, inherits, "try-error"); if (any(bad)) stop(paste(unlist(D[bad]), collapse = "\n"))
info <- do.call(rbind, lapply(seq_len(nrow(SET)), function(i) do.call(rbind, lapply(D, function(d) d$r[[i]]$info)))); cat("cells per patient:\n"); print(info, row.names = FALSE)
lc <- function(P) { y <- DGEList(P); k <- suppressMessages(suppressWarnings(filterByExpr(y, min.count = 10, min.total.count = 15))); y$samples$norm.factors <- calcNormFactors(y[k, , keep.lib.sizes = TRUE], method = "TMM")$samples$norm.factors
  cpm(y, log = TRUE, prior.count = 2)[P10, ] }
met <- function(P) { v <- colMeans(lc(P)[P5, ]); c(v, gap = mean(v[!W]) - mean(v[W]), separated = as.numeric(min(v[!W]) > max(v[W]))) }
PB <- lapply(seq_len(nrow(SET)), function(i) sapply(D, function(d) Matrix::rowSums(d$r[[i]]$x))); A <- sapply(D, `[[`, "amb")
cat("\nprimary, raw UMI of panel genes:\n"); print(PB[[1]][P10, ]); cat("total UMI:", colSums(PB[[1]]), "\n"); cat("\nprimary, log2-CPM:\n"); print(round(lc(PB[[1]]), 2))
S <- t(sapply(PB, met)); rownames(S) <- SET$name; cat("\nfive-gene score per patient, by selection:\n"); print(round(S, 3))
am <- met(A * 1e6); cat("\nsame score computed on the ambient profile alone:\n"); print(round(am, 3))
R <- as.matrix(expand.grid(rep(list(c(0, .05, .1, .2, .3)), 5))); colnames(R) <- names(GRP)
cor1 <- function(P, rho) pmax(P - sweep(A, 2, rho * colSums(P), "*"), 0)
CT <- do.call(rbind, lapply(seq_len(nrow(SET)), function(i) { z <- do.call(rbind, mclapply(seq_len(nrow(R)), function(j) met(cor1(PB[[i]], R[j, ])), mc.cores = CORES)); colnames(R) <- paste0("rho_", names(GRP)); data.frame(setting = SET$name[i], R, z, check.names = FALSE) }))
u <- apply(CT[, 2:6], 1, function(v) length(unique(v)) == 1); cat("\nassumed contamination, equal in all patients:\n"); print(cbind(CT[u, 1:2], round(CT[u, -(1:6)], 3)), row.names = FALSE)
cat("\nassumed contamination, all 3,125 combinations:\n"); print(do.call(rbind, lapply(split(CT, CT$setting), function(z) data.frame(setting = z$setting[1], n = nrow(z), gap_min = round(min(z$gap), 3), gap_median = round(median(z$gap), 3), gap_max = round(max(z$gap), 3), gap_positive_pct = round(100 * mean(z$gap > 0), 1), separated_pct = round(100 * mean(z$separated), 1)))), row.names = FALSE)
DS <- do.call(rbind, lapply(list(c(1, 200), c(2, 150)), function(q) { z <- do.call(rbind, mclapply(1:50, function(k) met(sapply(D, function(d) { x <- d$r[[q[1]]]$x; Matrix::rowSums(downsampleMatrix(x, prop = q[2] / Matrix::colSums(x), bycol = TRUE)) })), mc.cores = min(CORES, 25))); data.frame(target = q[2], rep = 1:50, z, check.names = FALSE) }))
cat("\ndownsampled pseudobulk, 50 repeats:\n"); for (q in c(200, 150)) { z <- DS[DS$target == q, -(1:2)]; cat("target", q, "\n"); print(round(sapply(z, function(v) c(mean = mean(v), min = min(v), max = max(v))), 3)) }
write.csv(info, "out_pb/pb_cells.csv", row.names = FALSE); write.csv(lc(PB[[1]]), "out_pb/pb_primary_log2cpm.csv"); write.csv(PB[[1]][P10, ], "out_pb/pb_primary_counts.csv"); write.csv(S, "out_pb/pb_score_by_selection.csv")
write.csv(CT, "out_pb/pb_contamination.csv", row.names = FALSE); write.csv(DS, "out_pb/pb_downsampled.csv", row.names = FALSE)
