// swapcore: constant-time evaluation of treatment swaps for A-optimal design.
// Header-only C++17, no dependencies. MIT licence.
//
// Information matrix C = X'MX of v treatments, criterion f = trace(C^+).
// With G = (C + J/v)^-1 the engine stores Q = B'GB and R = B'GGB for the extended
// matrix B = [I_v, X'ML], where L spans the plot directions that a swap can use:
//   blocks:  columns of X'ML are average treatment counts of the blocks,
//   kernel:  L = I, one column for each plot.
// Every number that the rank-two Woodbury formula needs is then an entry of Q or R, so
// a swap is evaluated in O(1). Making a swap costs O((v + m)^2).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace swapcore {

using Vec = std::vector<double>;
constexpr double kInf = std::numeric_limits<double>::infinity();

// Invert a symmetric positive definite matrix in place (Cholesky). False if singular.
inline bool invert_spd(Vec& a, std::size_t n) {
  for (std::size_t j = 0; j < n; ++j) {
    double* aj = &a[j * n];
    for (std::size_t k = 0; k < j; ++k) {
      const double* ak = &a[k * n];
      const double f = ak[j];
      for (std::size_t i = j; i < n; ++i) aj[i] -= f * ak[i];
    }
    if (!(aj[j] > 1e-10)) return false;
    const double d = 1.0 / std::sqrt(aj[j]);
    for (std::size_t i = j; i < n; ++i) aj[i] *= d;
  }
  // now A = U'U with U in the upper triangle; form U^-1, then U^-1 U^-T
  Vec w(n * n, 0.0);
  for (std::size_t i = n; i-- > 0;) {
    w[i * n + i] = 1.0 / a[i * n + i];
    for (std::size_t k = i + 1; k < n; ++k) {
      const double f = a[i * n + k] * w[i * n + i];
      if (f == 0) continue;
      for (std::size_t j = k; j < n; ++j) w[i * n + j] -= f * w[k * n + j];
    }
  }
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i; j < n; ++j) {
      double s = 0;
      for (std::size_t k = j; k < n; ++k) s += w[i * n + k] * w[j * n + k];
      a[i * n + j] = a[j * n + i] = s;
    }
  return true;
}

// Sparse combination of the columns of B: (column, coefficient) pairs.
using Direction = std::vector<std::pair<std::size_t, double>>;

class Engine {
 public:
  // Blocks and other factors with independent errors: M = I - sum_f c_f P_f - c_0 P_1,
  // where P_f averages over the levels of factor f and c_0 = 1 - sum c_f. c = 1 is a
  // fixed effect. A random effect with variance ratio g and level size k has
  // c = k g / (1 + k g). Rows and columns of a rectangle: c = (1, 1).
  static Engine blocks(std::vector<int> treatment, std::vector<std::vector<int>> factors,
                       Vec coef, std::vector<int> restrict_to, int v) {
    Engine s;
    s.init(std::move(treatment), std::move(restrict_to), v);
    s.factors_ = std::move(factors);
    s.coef_ = std::move(coef);
    if (s.coef_.size() != s.factors_.size()) throw std::invalid_argument("one coefficient per factor");
    std::size_t at = s.v_;
    for (auto& f : s.factors_) {
      if (f.size() != s.n_) throw std::invalid_argument("factor has the wrong length");
      if (*std::min_element(f.begin(), f.end()) < 0) throw std::invalid_argument("factor labels must be 0, 1, ...");
      const int levels = 1 + *std::max_element(f.begin(), f.end());
      s.offset_.push_back(at);
      s.size_.emplace_back(levels, 0.0);
      for (int l : f) s.size_.back()[l] += 1;
      at += levels;
    }
    s.N_ = at;
    s.refresh();
    return s;
  }

  // Any symmetric kernel M (n x n, row-major) with M 1 = 0, for example for spatially
  // correlated errors after removing fixed effects.
  static Engine kernel(std::vector<int> treatment, Vec M, std::vector<int> restrict_to, int v) {
    Engine s;
    s.init(std::move(treatment), std::move(restrict_to), v);
    if (M.size() != s.n_ * s.n_) throw std::invalid_argument("M must be n x n");
    s.M_ = std::move(M);
    s.N_ = s.v_ + s.n_;
    s.refresh();
    return s;
  }

  // trace(C^+); infinite if a contrast cannot be estimated
  double value() const { return value_; }
  const std::vector<int>& treatment() const { return d_; }
  std::size_t plots() const { return n_; }
  std::size_t treatments() const { return v_; }

  bool allowed(std::size_t i, std::size_t j) const {
    return i < n_ && j < n_ && d_[i] != d_[j] && group_[i] == group_[j];
  }

  // Decrease of trace(C^+) when plots i and j swap their treatments. O(1).
  double gain(std::size_t i, std::size_t j) const {
    if (!allowed(i, j)) return -kInf;
    Small s;
    return small(i, j, s) ? s.gain : -kInf;
  }

  // Swap two plots and update everything. Returns the gain.
  double swap(std::size_t i, std::size_t j) {
    if (!allowed(i, j)) throw std::invalid_argument("this swap is not allowed");
    Small s;
    if (!small(i, j, s)) throw std::runtime_error("this swap disconnects the design");
    const std::size_t N = N_;
    // A = U'GB, E = U'GGB with U = [u, w]
    Vec A(2 * N), E(2 * N);
    const Direction zu = {{d_[j], 1.0}, {d_[i], -1.0}}, zw = direction_w(i, j);
    rows(Q_, zu, zw, A);
    rows(R_, zu, zw, E);
    // S = (S0^-1 + U'GU)^-1, T = U'GGU
    const double S00 = s.c / s.det, S01 = -s.b / s.det, S11 = s.a / s.det;
    // SA = S A,  L = -(S E) + 1/2 S T S A:  Q -= A'SA, R += A'L + L'A
    Vec SA(2 * N), L(2 * N);
    const double t00 = S00 * s.T00 + S01 * s.T01, t01 = S00 * s.T01 + S01 * s.T11;
    const double t10 = S01 * s.T00 + S11 * s.T01, t11 = S01 * s.T01 + S11 * s.T11;
    for (std::size_t k = 0; k < N; ++k) {
      const double a0 = A[k], a1 = A[N + k], e0 = E[k], e1 = E[N + k];
      const double x0 = S00 * a0 + S01 * a1, x1 = S01 * a0 + S11 * a1;
      SA[k] = x0;
      SA[N + k] = x1;
      L[k] = -(S00 * e0 + S01 * e1) + 0.5 * (t00 * x0 + t01 * x1);
      L[N + k] = -(S01 * e0 + S11 * e1) + 0.5 * (t10 * x0 + t11 * x1);
    }
    for (std::size_t r = 0; r < N; ++r) {
      double *q = &Q_[r * N], *p = &R_[r * N];
      const double a0 = A[r], a1 = A[N + r], l0 = L[r], l1 = L[N + r];
      for (std::size_t k = 0; k < N; ++k) {
        q[k] -= a0 * SA[k] + a1 * SA[N + k];
        p[k] += a0 * L[k] + a1 * L[N + k] + l0 * A[k] + l1 * A[N + k];
      }
    }
    shift(i, j, Q_);
    shift(i, j, R_);
    std::swap(d_[i], d_[j]);
    value_ -= s.gain;
    ++swaps_;
    return s.gain;
  }

  // Recompute all stored matrices from the layout: O(N v^2).
  void refresh() {
    const std::size_t v = v_, N = N_, m = N - v;
    Vec C(v * v, 0.0), B(v * m, 0.0);
    if (!M_.empty()) {
      for (std::size_t i = 0; i < n_; ++i)
        for (std::size_t j = 0; j < n_; ++j) B[d_[i] * m + j] += M_[i * n_ + j];
      for (std::size_t j = 0; j < n_; ++j)
        for (std::size_t a = 0; a < v; ++a) C[a * v + d_[j]] += B[a * m + j];
    } else {
      Vec r(v, 0.0);
      for (int k : d_) r[k] += 1;
      double c0 = 1;
      for (std::size_t a = 0; a < v; ++a) C[a * v + a] = r[a];
      for (std::size_t f = 0; f < factors_.size(); ++f) {
        c0 -= coef_[f];
        const std::size_t o = offset_[f] - v;
        for (std::size_t i = 0; i < n_; ++i) B[d_[i] * m + o + factors_[f][i]] += 1 / size_[f][factors_[f][i]];
        // C -= c N K^-1 N'
        for (std::size_t i = 0; i < n_; ++i)
          for (std::size_t a = 0; a < v; ++a) C[a * v + d_[i]] -= coef_[f] * B[a * m + o + factors_[f][i]];
      }
      for (std::size_t a = 0; a < v; ++a)
        for (std::size_t b = 0; b < v; ++b) C[a * v + b] -= c0 * r[a] * r[b] / static_cast<double>(n_);
    }
    trace_c_ = 0;
    for (std::size_t a = 0; a < v; ++a) trace_c_ += C[a * v + a];
    for (double& x : C) x += 1.0 / static_cast<double>(v);
    Q_.assign(N * N, 0.0);
    R_.assign(N * N, 0.0);
    if (!invert_spd(C, v)) {
      value_ = kInf;
      return;
    }
    Vec Bt(v * N, 0.0);  // [I, B]
    for (std::size_t a = 0; a < v; ++a) {
      Bt[a * N + a] = 1;
      std::copy_n(&B[a * m], m, &Bt[a * N + v]);
    }
    const Vec GB = product(C, Bt, v, v, N);
    gram(Bt, GB, Q_);
    gram(GB, GB, R_);
    value_ = -1;
    for (std::size_t a = 0; a < v; ++a) value_ += C[a * v + a];
  }

  // Difference between the updated and a freshly computed criterion.
  double drift() const {
    Engine copy = *this;
    copy.refresh();
    return std::abs(copy.value_ - value_);
  }

  // Lower bound (v-1)^2 / trace(C) for the current trace: arithmetic-harmonic means.
  double trace_bound() const {
    double t = 0;
    if (M_.empty()) {
      Engine c = *this;
      c.refresh();
      t = c.trace_c_;
    } else {
      for (std::size_t i = 0; i < n_; ++i)
        for (std::size_t j = 0; j < n_; ++j)
          if (d_[i] == d_[j]) t += M_[i * n_ + j];
    }
    const double q = static_cast<double>(v_) - 1;
    return q * q / t;
  }

  // Draw random swaps in batches, make the best one of each batch if it helps, and stop
  // when a full scan finds nothing (or the number of evaluations is used up).
  // A layout in which some comparison cannot be estimated is shuffled first, because no
  // single swap has a finite gain there.
  std::uint64_t optimise(std::uint64_t evaluations, std::uint64_t seed, std::size_t batch = 0) {
    std::mt19937_64 rng(seed);
    if (!std::isfinite(value_)) connect(rng);
    if (batch == 0) batch = std::max<std::size_t>(200, N_);
    std::uint64_t used = 0;
    int dry = 0;
    while (used < evaluations) {
      double best = 1e-10 * std::max(1.0, value_);
      const double floor = best;
      std::size_t bi = 0, bj = 0;
      if (dry < 5) {
        for (std::size_t t = 0; t < batch; ++t) {
          const std::size_t i = rng() % n_, j = rng() % n_;
          const double g = gain(i, j);
          if (g > best) best = g, bi = i, bj = j;
        }
        used += batch;
      } else {
        for (std::size_t i = 0; i < n_ && used < evaluations; ++i) {
          for (std::size_t j = i + 1; j < n_; ++j) {
            const double g = gain(i, j);
            if (g > best) best = g, bi = i, bj = j;
          }
          used += n_ - i - 1;
        }
      }
      if (best > floor) {
        swap(bi, bj);
        dry = 0;
        if (swaps_ % 1000 == 0) refresh();
      } else if (dry >= 5) {
        break;
      } else {
        ++dry;
      }
    }
    refresh();
    return used;
  }

 private:
  // Shuffle the treatments inside their groups until every comparison can be estimated.
  template <class Rng>
  void connect(Rng& rng) {
    for (int t = 0; t < 200; ++t) {
      for (std::size_t i = n_; i-- > 1;) {
        const std::size_t j = rng() % (i + 1);
        if (group_[i] == group_[j]) std::swap(d_[i], d_[j]);
      }
      refresh();
      if (std::isfinite(value_)) return;
    }
    throw std::runtime_error("no layout was found in which all comparisons can be estimated");
  }

  struct Small {
    double a, b, c, det, T00, T01, T11, gain;
  };

  void init(std::vector<int> treatment, std::vector<int> restrict_to, int v) {
    d_ = std::move(treatment);
    n_ = d_.size();
    v_ = static_cast<std::size_t>(v);
    if (v < 2 || n_ < v_) throw std::invalid_argument("need at least two treatments and v plots");
    for (int k : d_)
      if (k < 0 || k >= v) throw std::invalid_argument("treatments must be 0, ..., v - 1");
    group_ = restrict_to.empty() ? std::vector<int>(n_, 0) : std::move(restrict_to);
    if (group_.size() != n_) throw std::invalid_argument("restriction has the wrong length");
  }

  // The 2 x 2 algebra of one swap: every number is read from Q and R.
  bool small(std::size_t i, std::size_t j, Small& s) const {
    const std::size_t a = d_[i], b = d_[j], N = N_;
    const auto q = [&](const Vec& S, double& uu, double& uw, double& ww) {
      uu = S[a * N + a] + S[b * N + b] - 2 * S[a * N + b];
      if (!M_.empty()) {
        const std::size_t p = v_ + i, r = v_ + j;
        uw = S[b * N + p] - S[b * N + r] - S[a * N + p] + S[a * N + r];
        ww = S[p * N + p] + S[r * N + r] - 2 * S[p * N + r];
        return;
      }
      // w = e_a - e_b - sum_f c_f (n_p - n_q)
      uw = -uu;
      ww = uu;
      for (std::size_t f = 0; f < factors_.size(); ++f) {
        const std::size_t p = offset_[f] + factors_[f][i], r = offset_[f] + factors_[f][j];
        if (p == r) continue;
        const double x = S[b * N + p] - S[b * N + r] - S[a * N + p] + S[a * N + r];
        uw -= coef_[f] * x;
        ww += 2 * coef_[f] * x;
        for (std::size_t h = 0; h < factors_.size(); ++h) {
          const std::size_t y = offset_[h] + factors_[h][i], z = offset_[h] + factors_[h][j];
          ww += coef_[f] * coef_[h] * (S[p * N + y] - S[p * N + z] - S[r * N + y] + S[r * N + z]);
        }
      }
    };
    double uu, uw, ww, g;
    q(Q_, uu, uw, ww);
    if (!M_.empty()) {
      g = M_[i * n_ + i] + M_[j * n_ + j] - 2 * M_[i * n_ + j];
    } else {
      g = 2;
      for (std::size_t f = 0; f < factors_.size(); ++f) {
        const int p = factors_[f][i], r = factors_[f][j];
        if (p != r) g -= coef_[f] * (1 / size_[f][p] + 1 / size_[f][r]);
      }
    }
    s.a = uu;
    s.b = 1 + uw;
    s.c = ww - g;
    s.det = s.a * s.c - s.b * s.b;
    if (!(s.det < -1e-10)) return false;
    q(R_, s.T00, s.T01, s.T11);
    s.gain = (s.c * s.T00 - 2 * s.b * s.T01 + s.a * s.T11) / s.det;
    return true;
  }

  // w = X'M(e_i - e_j) as a combination of the columns of B
  Direction direction_w(std::size_t i, std::size_t j) const {
    if (!M_.empty()) return {{v_ + i, 1.0}, {v_ + j, -1.0}};
    Direction z = {{d_[i], 1.0}, {d_[j], -1.0}};
    for (std::size_t f = 0; f < factors_.size(); ++f) {
      z.push_back({offset_[f] + factors_[f][i], -coef_[f]});
      z.push_back({offset_[f] + factors_[f][j], coef_[f]});
    }
    return z;
  }

  // [z_u' S; z_w' S] for S = Q or R
  void rows(const Vec& S, const Direction& zu, const Direction& zw, Vec& out) const {
    const std::size_t N = N_;
    std::fill(out.begin(), out.end(), 0.0);
    for (auto [k, c] : zu)
      for (std::size_t t = 0; t < N; ++t) out[t] += c * S[k * N + t];
    for (auto [k, c] : zw)
      for (std::size_t t = 0; t < N; ++t) out[N + t] += c * S[k * N + t];
  }

  // B gets the rank-one change u m'; S = B'KB becomes S + q'm + m'q + (u'Ku) m'm.
  void shift(std::size_t i, std::size_t j, Vec& S) const {
    const std::size_t N = N_, a = d_[i], b = d_[j];
    Vec q(N);
    for (std::size_t t = 0; t < N; ++t) q[t] = S[b * N + t] - S[a * N + t];
    const double qq = q[b] - q[a];
    if (!M_.empty()) {
      for (std::size_t t = 0; t < n_; ++t) q[v_ + t] += 0.5 * qq * (M_[i * n_ + t] - M_[j * n_ + t]);
      for (std::size_t r = 0; r < N; ++r) {
        double* p = &S[r * N];
        const double qr = q[r], mr = r < v_ ? 0.0 : M_[i * n_ + r - v_] - M_[j * n_ + r - v_];
        for (std::size_t t = 0; t < n_; ++t) p[v_ + t] += qr * (M_[i * n_ + t] - M_[j * n_ + t]);
        if (mr != 0)
          for (std::size_t t = 0; t < N; ++t) p[t] += mr * q[t];
      }
      return;
    }
    std::vector<std::pair<std::size_t, double>> m;
    for (std::size_t f = 0; f < factors_.size(); ++f) {
      const int p = factors_[f][i], r = factors_[f][j];
      if (p == r) continue;
      m.push_back({offset_[f] + p, 1 / size_[f][p]});
      m.push_back({offset_[f] + r, -1 / size_[f][r]});
    }
    for (auto [k, c] : m) q[k] += 0.5 * qq * c;
    for (auto [k, c] : m)
      for (std::size_t t = 0; t < N; ++t) S[k * N + t] += c * q[t];
    for (std::size_t t = 0; t < N; ++t)
      for (auto [k, c] : m) S[t * N + k] += c * q[t];
  }

  static Vec product(const Vec& A, const Vec& B, std::size_t r, std::size_t m, std::size_t c) {
    Vec out(r * c, 0.0);
    for (std::size_t i = 0; i < r; ++i)
      for (std::size_t k = 0; k < m; ++k) {
        const double f = A[i * m + k];
        if (f == 0) continue;
        for (std::size_t j = 0; j < c; ++j) out[i * c + j] += f * B[k * c + j];
      }
    return out;
  }

  // out = A'B for v x N matrices with a symmetric result
  void gram(const Vec& A, const Vec& B, Vec& out) const {
    std::fill(out.begin(), out.end(), 0.0);
    for (std::size_t k = 0; k < v_; ++k)
      for (std::size_t i = 0; i < N_; ++i) {
        const double f = A[k * N_ + i];
        if (f == 0) continue;
        for (std::size_t j = 0; j < N_; ++j) out[i * N_ + j] += f * B[k * N_ + j];
      }
  }

  std::size_t n_ = 0, v_ = 0, N_ = 0;
  std::vector<int> d_, group_;
  std::vector<std::vector<int>> factors_;
  std::vector<std::size_t> offset_;
  std::vector<Vec> size_;
  Vec coef_, M_, Q_, R_;
  double value_ = kInf, trace_c_ = 0;
  std::uint64_t swaps_ = 0;
};

// Lower bound for trace(C^+) over all equireplicate block designs with v treatments, r
// replicates, blocks of k <= v plots and independent errors.
// The off-diagonal concurrences are integers that add up to r(k-1) in each row. This
// fixes the sum of the canonical variances and gives a smallest sum of their squares;
// the harmonic mean is then bounded (compare John and Williams 1995, chapter 2).
inline double block_bound(double v, double r, double k) {
  const double q = v - 1, sum = v * r * (k - 1) / k, mean = sum / q;
  const double lam = r * (k - 1) / q, lo = std::floor(lam + 1e-9), frac = lam - lo;
  const double sq = lo * lo + frac * (2 * lo + 1);  // smallest mean square of integers
  const double diag = r * (k - 1) / k;
  const double squares = v * diag * diag + v * q * sq / (k * k);
  const double D = std::max(0.0, squares - sum * mean);
  if (q < 2 || D < 1e-12) return q / mean;
  const double big = mean + std::sqrt((q - 1) / q * D), rest = mean - std::sqrt(D / (q * (q - 1)));
  return 1 / big + (q - 1) / rest;
}

}  // namespace swapcore
