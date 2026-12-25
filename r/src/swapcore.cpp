#include <Rcpp.h>

#include "swapcore/engine.hpp"

using swapcore::Engine;
using Ptr = Rcpp::XPtr<Engine>;

// [[Rcpp::export]]
SEXP sc_blocks(std::vector<int> treatment, Rcpp::List factors, std::vector<double> coef,
               std::vector<int> within, int v) {
  std::vector<std::vector<int>> f;
  for (R_xlen_t i = 0; i < factors.size(); ++i) f.push_back(Rcpp::as<std::vector<int>>(factors[i]));
  return Ptr(new Engine(Engine::blocks(treatment, f, coef, within, v)), true);
}

// [[Rcpp::export]]
double sc_value(SEXP p) { return Ptr(p)->value(); }

// [[Rcpp::export]]
std::vector<int> sc_layout(SEXP p) { return Ptr(p)->treatment(); }

// [[Rcpp::export]]
double sc_gain(SEXP p, int i, int j) { return Ptr(p)->gain(i, j); }

// [[Rcpp::export]]
double sc_swap(SEXP p, int i, int j) { return Ptr(p)->swap(i, j); }

// [[Rcpp::export]]
double sc_optimise(SEXP p, double evaluations, double seed) {
  return static_cast<double>(
      Ptr(p)->optimise(static_cast<std::uint64_t>(evaluations), static_cast<std::uint64_t>(seed)));
}

// [[Rcpp::export]]
double sc_bound(double v, double r, double k) { return swapcore::block_bound(v, r, k); }
