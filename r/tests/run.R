library(swapcore)
set.seed(1)
v <- 12; r <- 4; k <- 4; n <- v * r
layout <- as.vector(replicate(r, sample.int(v)))
block <- (seq_len(n) - 1) %/% k + 1
rep_id <- (seq_len(n) - 1) %/% v + 1

direct <- function(d) {
  X <- outer(d, 1:v, "==") + 0
  Z <- outer(block, unique(block), "==") + 0
  C <- crossprod(X) - crossprod(X, Z) %*% t(crossprod(X, Z)) / k
  sum(diag(solve(C + 1 / v))) - 1
}

x <- swap_design(layout, block, within = rep_id)
stopifnot(abs(design_value(x) - direct(layout)) < 1e-9)
g <- swap_gain(x, 1, 7)
swap_plots(x, 1, 7)
stopifnot(abs(direct(layout) - g - direct(design_layout(x))) < 1e-9)
optimise_design(x)
stopifnot(design_value(x) < direct(layout), design_value(x) >= block_bound(v, r, k) - 1e-9)
stopifnot(all(tapply(design_layout(x), rep_id, function(z) length(unique(z))) == v))
stopifnot(is.infinite(swap_gain(x, 1, 40)))
cat("R checks passed; efficiency", round(block_bound(v, r, k) / design_value(x), 4), "\n")
