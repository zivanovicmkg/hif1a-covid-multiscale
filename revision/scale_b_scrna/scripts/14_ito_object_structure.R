# Structure of the authors' Seurat object (Ito et al.), read as data. No interpretation here.
suppressMessages(library(Matrix)); options(width = 220)
has_so <- suppressWarnings(requireNamespace("SeuratObject", quietly = TRUE))
if (has_so) suppressMessages(library(SeuratObject))
cat("SeuratObject package available:", has_so, "\n")
D <- "/home/marko-b2/COVID_AI_Project/revision_mbr/ito_seurat"
o <- readRDS(file.path(D, "240117_jamb_sctransform.rds"))
cat("class:", class(o), "| S4:", isS4(o), "| object version:", tryCatch(as.character(attr(o, "version")), error = function(e) "NA"), "\n")
cat("top-level slots:", paste(names(attributes(o)), collapse = ", "), "\n")
as_ <- attr(o, "assays"); cat("active assay:", attr(o, "active.assay"), "| assays:", paste(names(as_), collapse = ", "), "\n")
for (n in names(as_)) {
  a <- as_[[n]]; cat("\nassay", n, "| class", class(a), "| parts:", paste(setdiff(names(attributes(a)), "class"), collapse = ", "), "\n")
  for (s in c("counts", "data", "scale.data")) {
    m <- tryCatch(attr(a, s), error = function(e) NULL)
    if (!is.null(m) && length(dim(m)) == 2) {
      x <- if (isS4(m)) attr(m, "x") else as.vector(m[seq_len(min(nrow(m), 200)), seq_len(min(ncol(m), 200))])
      x <- x[seq_len(min(length(x), 200000))]
      cat(sprintf("  %-10s %d genes x %d cells | integer-valued: %s | max: %.3f\n", s, nrow(m), ncol(m), all(x == round(x)), if (length(x)) max(x) else NA))
    } else cat(sprintf("  %-10s absent or empty\n", s))
  }
  ly <- tryCatch(attr(a, "layers"), error = function(e) NULL)
  if (!is.null(ly)) for (k in names(ly)) cat("  layer", k, ":", paste(dim(ly[[k]]), collapse = " x "), "\n")
}
cat("\nreductions:", paste(names(attr(o, "reductions")), collapse = ", "), "\n")
md <- attr(o, "meta.data"); cat("meta.data:", nrow(md), "cells x", ncol(md), "columns\n")
cat("columns:", paste(colnames(md), collapse = ", "), "\n\nfirst rows:\n"); print(head(md, 3))
bc <- rownames(md); cat("\nbarcode examples:", paste(head(bc, 3), collapse = "  "), "...", paste(tail(bc, 2), collapse = "  "), "\n")
cat("barcode patterns (16-mer replaced by N16):\n"); print(sort(table(gsub("[ACGT]{16}", "N16", bc)), decreasing = TRUE)[1:min(20, length(unique(gsub("[ACGT]{16}", "N16", bc))))])
cat("barcodes unique:", !any(duplicated(bc)), "| 16-mers unique:", !any(duplicated(regmatches(bc, regexpr("[ACGT]{16}", bc)))), "\n")
for (cn in colnames(md)) { v <- md[[cn]]; u <- length(unique(v))
  if (u <= 40) { cat("\n--", cn, "(", u, "levels, NA:", sum(is.na(v)), ")\n"); print(table(v, useNA = "ifany")) }
  else if (is.numeric(v)) cat("\n--", cn, ": numeric, median", round(median(v, na.rm = TRUE), 2), "| range", round(min(v, na.rm = TRUE), 2), "-", round(max(v, na.rm = TRUE), 2), "\n")
  else cat("\n--", cn, ":", u, "distinct values, e.g.", paste(head(unique(v), 4), collapse = ", "), "\n") }
write.csv(md, file.path(D, "ito_meta.csv"))
cat("\nwritten:", file.path(D, "ito_meta.csv"), "\n")
