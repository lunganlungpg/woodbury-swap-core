// g++ -std=c++17 -O2 -Iinclude tests/test_engine.cpp -o /tmp/t && /tmp/t
#include <cassert>
#include <cstdio>

#include "swapcore/engine.hpp"

using swapcore::Engine;
using swapcore::Vec;

static void check(Engine e, std::uint64_t seed, const char* name) {
  std::mt19937_64 rng(seed);
  int made = 0;
  for (int t = 0; t < 4000 && made < 200; ++t) {
    const std::size_t i = rng() % e.plots(), j = rng() % e.plots();
    const double g = e.gain(i, j);
    if (!std::isfinite(g)) continue;
    const double before = e.value();
    e.swap(i, j);
    Engine fresh = e;
    fresh.refresh();
    assert(std::abs(before - g - fresh.value()) < 1e-7 * before);
    // the updated tables must predict the next gains as well as fresh ones
    const std::size_t a = rng() % e.plots(), b = rng() % e.plots();
    const double x = e.gain(a, b), y = fresh.gain(a, b);
    assert((!std::isfinite(x) && !std::isfinite(y)) || std::abs(x - y) < 1e-6 * before);
    ++made;
  }
  assert(made == 200 && e.drift() < 1e-7);
  std::printf("%s: %d swaps checked\n", name, made);
}

int main() {
  const int v = 12, r = 4, k = 6, n = v * r;
  std::mt19937_64 rng(1);
  std::vector<int> d(n), block(n), row(n), col(n), rep(n);
  for (int i = 0; i < n; ++i) {
    d[i] = i % v;
    rep[i] = i / v;
    block[i] = i / k;
    row[i] = i / 8;
    col[i] = i % 8;
  }
  std::shuffle(d.begin(), d.end(), rng);
  check(Engine::blocks(d, {block}, {1.0}, {}, v), 1, "fixed blocks");
  check(Engine::blocks(d, {block}, {0.7}, {}, v), 2, "random blocks");
  check(Engine::blocks(d, {row, col}, {1.0, 1.0}, {}, v), 3, "rows and columns");
  std::vector<int> uneven(n);
  for (int i = 0; i < n; ++i) uneven[i] = i < 10 ? 0 : i < 17 ? 1 : i < 30 ? 2 : 3;
  check(Engine::blocks(d, {uneven}, {1.0}, {}, v), 4, "unequal blocks");

  // AR(1) x AR(1) errors on a 6 x 8 field, intercept removed
  Vec V(n * n), one(n, 0.0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      V[i * n + j] = std::pow(0.6, std::abs(i / 8 - j / 8) + std::abs(i % 8 - j % 8)) + 0.2 * (i == j);
  assert(swapcore::invert_spd(V, n));
  double total = 0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) one[i] += V[i * n + j], total += V[i * n + j];
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) V[i * n + j] -= one[i] * one[j] / total;
  check(Engine::kernel(d, V, {}, v), 5, "spatial kernel");

  // a balanced incomplete block design reaches the bound: (7, 3, 1)
  std::vector<int> fano = {0, 1, 2, 0, 3, 4, 0, 5, 6, 1, 3, 5, 1, 4, 6, 2, 3, 6, 2, 4, 5}, fb(21);
  for (int i = 0; i < 21; ++i) fb[i] = i / 3;
  Engine f = Engine::blocks(fano, {fb}, {1.0}, {}, 7);
  assert(std::abs(f.value() - swapcore::block_bound(7, 3, 3)) < 1e-9);
  assert(std::abs(f.value() - f.trace_bound()) < 1e-9);
  std::printf("bound reached by the Fano plane\n");
}
