# usage: 19_emptydrops_worker.R TASK NITERS OUTDIR   (tasks 0-179 = grid, 180-185 = determinism repeats)
suppressMessages({library(DropletUtils); library(BiocParallel); library(Matrix); library(rhdf5); library(data.table)})
a <- commandArgs(TRUE); task <- as.integer(a[1]); niters <- as.integer(a[2]); outdir <- a[3]
files <- sort(list.files("raw", pattern = "\\.h5$", full.names = TRUE)); stopifnot(length(files) == 6)
grid <- expand.grid(lib = 1:6, lower = c(20, 30, 40, 50, 75, 100), seed = 1:5); grid$rep <- "main"
grid <- rbind(grid, data.frame(lib = 1:6, lower = 50, seed = 1, rep = "repeat")); stopifnot(nrow(grid) == 186)
g <- grid[task + 1, ]; fp <- files[g$lib]; lib <- paste0("S", sub("^GSM[0-9]+_([0-9]{4}).*", "\\1", basename(fp)))
rd <- function(k) as.vector(h5read(fp, paste0("matrix/", k)))
m <- sparseMatrix(i = as.integer(rd("indices")), p = as.integer(rd("indptr")), x = as.numeric(rd("data")), dims = as.integer(rd("shape")), index1 = FALSE)
m <- m[rd("features/feature_type") == "Gene Expression", ]; bc <- sub("-.*", "", rd("barcodes")); stopifnot(nrow(m) == 36601, ncol(m) == length(bc))
workers <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "8")); set.seed(g$seed)
e <- emptyDrops(m, lower = g$lower, retain = Inf, test.ambient = TRUE, niters = niters, BPPARAM = MulticoreParam(workers))
tot <- e$Total; p <- e$PValue
knee <- tryCatch(as.numeric(metadata(barcodeRanks(m, lower = g$lower))$knee), error = function(err) NA_real_)
q <- p; q[tot <= g$lower] <- NA; fdr0 <- p.adjust(q, "BH")
q2 <- q; if (is.finite(knee)) q2[tot >= knee] <- 0; fdrk <- p.adjust(q2, "BH")
up <- which(tot > g$lower & tot > 0); amb <- which(tot > g$lower / 2 & tot <= g$lower)
tag <- sprintf("%s_l%03d_s%d_%s", lib, g$lower, g$seed, g$rep); dir.create(outdir, showWarnings = FALSE)
fwrite(data.table(barcode = bc[up], total = tot[up], p = p[up], fdr_noretain = fdr0[up], fdr_knee = fdrk[up]), file.path(outdir, paste0("cells_", tag, ".csv.gz")))
fwrite(data.table(lib = lib, lower = g$lower, seed = g$seed, rep = g$rep, niters = niters, knee = knee, tested = length(up), n_ambient_window = length(amb),
  ambient_p05 = mean(p[amb] <= 0.05), called_knee = sum(fdrk <= 0.001, na.rm = TRUE), called_noretain = sum(fdr0 <= 0.001, na.rm = TRUE),
  limited_not_called = sum(e$Limited[up] & fdr0[up] > 0.001, na.rm = TRUE)), file.path(outdir, paste0("sum_", tag, ".csv")))
cat("done", tag, "\n")
