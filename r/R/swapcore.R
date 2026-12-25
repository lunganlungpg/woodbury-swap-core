# Create a design object.
# layout:  treatment of each plot (1, ..., v)
# factors: a list of label vectors, for example list(block) or list(row, column)
# coef:    1 for fixed effects; k g / (1 + k g) for random blocks of k plots with
#          variance ratio g
# within:  labels of groups that swaps must not leave, usually the replicate
swap_design <- function(layout, factors, coef = rep(1, length(factors)), within = NULL) {
  if (!is.list(factors)) factors <- list(factors)
  code <- function(f) as.integer(factor(f, levels = unique(f))) - 1L
  p <- sc_blocks(as.integer(layout) - 1L, lapply(factors, code), as.numeric(coef),
                 if (is.null(within)) integer(0) else code(within), as.integer(max(layout)))
  structure(list(pointer = p), class = "swap_design")
}

# trace(C^+); multiply by 2 / (v - 1) for the average variance of a comparison
design_value <- function(x) sc_value(x$pointer)
design_layout <- function(x) sc_layout(x$pointer) + 1L
swap_gain <- function(x, i, j) sc_gain(x$pointer, i - 1L, j - 1L)

# These two change x in place.
swap_plots <- function(x, i, j) invisible(sc_swap(x$pointer, i - 1L, j - 1L))
optimise_design <- function(x, evaluations = 1e7, seed = 1) {
  sc_optimise(x$pointer, evaluations, seed)
  invisible(x)
}

# Lower bound of trace(C^+) for binary block designs with v treatments, r replicates
# and blocks of k plots
block_bound <- function(v, r, k) sc_bound(v, r, k)
