# Per-sample signature scores (singscore), Hedges g per contrast, locked pooling (DL tau2, modified Hartung-Knapp)
suppressPackageStartupMessages(library(singscore)); options(width = 200)
cat(R.version.string, "| singscore", as.character(packageVersion("singscore")), "\n")
s <- strsplit(readLines("/home/marko-b2/.cache/gseapy/Enrichr.MSigDB_Hallmark_2020.gmt"), "\t"); names(s) <- sapply(s, `[`, 1); s <- lapply(s, function(x) unique(x[-(1:2)][nzchar(x[-(1:2)])]))
TN <- "TNF-alpha Signaling via NF-kB"; I6 <- "IL-6/JAK/STAT3 Signaling"; IR <- "Inflammatory Response"; infl <- unique(unlist(s[c(TN, I6, IR)]))
SETS <- c(list("Hypoxia" = s$Hypoxia, "Hypoxia without shared" = setdiff(s$Hypoxia, infl), "Shared genes only" = intersect(s$Hypoxia, infl)), s[c(TN, I6, IR, "Glycolysis", "Interferon Alpha Response", "Interferon Gamma Response")])
stopifnot(length(SETS[[3]]) == 36, all(lengths(SETS) > 0))
POS <- c(C1_GSE157103_ICU = "yes", C2_GSE212861_SDRA = "Covid19_SDRA", C3_GSE300696_severity = "Severe-Critical")
g1 <- function(x, pos) { a <- x[pos]; b <- x[!pos]; n1 <- length(a); n2 <- length(b); sp <- sqrt(((n1-1)*var(a) + (n2-1)*var(b))/(n1+n2-2)); d <- (mean(a)-mean(b))/sp; J <- 1 - 3/(4*(n1+n2-2)-1)
  c(g = J*d, v = J^2*((n1+n2)/(n1*n2) + d^2/(2*(n1+n2)))) }
pool <- function(g, v) { k <- length(g); w <- 1/v; Q <- sum(w*(g-sum(w*g)/sum(w))^2); t2 <- max(0, (Q-(k-1))/(sum(w)-sum(w^2)/sum(w))); w <- 1/(v+t2); m <- sum(w*g)/sum(w)
  se <- sqrt(max(1, sum(w*(g-m)^2)/(k-1))/sum(w)); h <- qt(.975, k-1)*se; c(pooled = m, lo = m-h, hi = m+h, I2 = if (Q > 0) 100*max(0, (Q-(k-1))/Q) else 0) }
suppressPackageStartupMessages(library(edgeR))
rdm <- function(n, mode, qc) { ref <- read.delim(sprintf("revision/scale_b/norm/lcpm_%s_%s.tsv", n, mode), check.names = FALSE); ref$group <- as.character(ref$group)
  cnt <- as.matrix(read.delim(sprintf("revision/scale_b/counts/counts_%s.tsv", n), row.names = 1, check.names = FALSE))
  stopifnot(is.numeric(cnt), !anyDuplicated(ref$GSM), all(ref$GSM %in% colnames(cnt)), all(ref$group == qc$group[match(ref$GSM, qc$GSM)]))
  y <- DGEList(counts = round(cnt[, ref$GSM]), group = factor(ref$group)); y <- y[filterByExpr(y, group = y$samples$group, min.count = 10, min.total.count = 15), , keep.lib.sizes = FALSE]
  X <- cpm(calcNormFactors(y, method = "TMM"), log = TRUE, prior.count = 2); g <- setdiff(names(ref), c("GSM", "group")); stopifnot(all(g %in% rownames(X)), identical(colnames(X), ref$GSM))
  m <- max(abs(t(X[g, ]) - as.matrix(ref[, g]))); cat(sprintf("%s %s: %d samples, %d genes | full matrix rebuilt, max difference from locked panel values %.2g\n", n, mode, ncol(X), nrow(X), m)); stopifnot(m < 0.001); X }
E <- list(); PT <- list(); CO <- list()
for (mode in c("primary", "sens")) for (n in names(POS)) {
  qc <- read.delim(sprintf("revision/scale_b/norm/qc_%s.tsv", n), check.names = FALSE, colClasses = "character")
  X <- rdm(n, mode, qc); stopifnot(is.numeric(X), !anyDuplicated(qc$GSM), all(colnames(X) %in% qc$GSM)); pos <- qc$group[match(colnames(X), qc$GSM)] == POS[[n]]; stopifnot(!anyNA(pos), any(pos), any(!pos))
  rk <- rankGenes(X); sc <- sapply(SETS, function(g) { z <- simpleScore(rk, upSet = intersect(g, rownames(X))); setNames(z$TotalScore, rownames(z))[colnames(X)] }); stopifnot(!anyNA(sc))
  M <- cbind(sc, "control: HIF1A gene" = X["HIF1A", ])
  for (v in colnames(M)) { r <- g1(M[, v], pos); E[[length(E)+1]] <- data.frame(mode, contrast = substr(n, 1, 2), n_pos = sum(pos), n_neg = sum(!pos), set = v, genes = if (v %in% names(SETS)) length(intersect(SETS[[v]], rownames(X))) else 1, g = r[["g"]], v = r[["v"]], lo = r[["g"]]-1.96*sqrt(r[["v"]]), hi = r[["g"]]+1.96*sqrt(r[["v"]])) }
  if (mode == "primary") { res <- sc - apply(sc, 2, function(z) ave(z, pos)); CO[[n]] <- cor(res[, "Hypoxia without shared"], res[, c("Shared genes only", TN, I6, IR)], method = "spearman"); PT[[n]] <- data.frame(contrast = substr(n, 1, 2), GSM = colnames(X), severe = pos, sc, check.names = FALSE) } }
E <- do.call(rbind, E); PO <- do.call(rbind, lapply(split(E, list(E$set, E$mode), drop = TRUE), function(z) { stopifnot(nrow(z) == 3); data.frame(mode = z$mode[1], set = z$set[1], t(pool(z$g, z$v))) }))
f <- function(d) { i <- sapply(d, is.numeric); d[i] <- lapply(d[i], round, 3); d }; o <- c(names(SETS), "control: HIF1A gene")
cat("\nHedges g per contrast, primary:\n"); print(f(E[E$mode == "primary", -c(1, 8)]), row.names = FALSE)
for (q in c("primary", "sens")) { z <- PO[PO$mode == q, ]; cat("\npooled C1-C3,", q, ":\n"); print(f(z[match(o, z$set), -1]), row.names = FALSE) }
k <- E[E$mode == "primary" & E$set == "control: HIF1A gene", "g"]; p <- PO[PO$mode == "primary" & PO$set == "control: HIF1A gene", ]
cat("\ncontrol reproduces locked HIF1A results:", all(abs(k - c(.485, 1.090, .672)) < .002) && all(abs(unlist(p[c("pooled", "lo", "hi")]) - c(.708, -.108, 1.524)) < .002), "\n")
cat("\nwithin-group Spearman, Hypoxia without shared vs:\n"); CC <- do.call(rbind, CO); rownames(CC) <- substr(names(CO), 1, 2); print(round(CC, 3))
write.csv(E, "revision/scale_b/results/singscore_effects.csv", row.names = FALSE); write.csv(PO, "revision/scale_b/results/singscore_pooled.csv", row.names = FALSE); write.csv(do.call(rbind, PT), "revision/scale_b/results/singscore_per_sample.csv", row.names = FALSE); write.csv(CC, "revision/scale_b/results/singscore_within_group_cor.csv")
writeLines(capture.output(sessionInfo()), "revision/scale_b/results/singscore_sessionInfo.txt")
