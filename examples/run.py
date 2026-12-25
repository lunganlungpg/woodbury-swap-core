"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys
import time

import figstyle as fs
import numpy as np

import swapcore as S

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])


def timed(f, least=0.3):
    """Seconds per call."""
    n, t = 0, time.perf_counter()
    while time.perf_counter() - t < (0.01 if QUICK else least) or n == 0:
        f()
        n += 1
    return (time.perf_counter() - t) / n


def speed():
    """Example 1: one swap, judged in three ways."""
    rows = []
    for v in [50, 100] if QUICK else [50, 100, 200, 500, 1000, 2000]:
        rng = np.random.default_rng(v)
        d = S.BlockDesign.resolvable(v, 3, 10, rng)
        i = rng.integers(0, v, 200_000)  # pairs inside the first replicate
        j = rng.integers(0, v, 200_000)
        fast = timed(lambda d=d, i=i, j=j: d.gains(i, j)) / len(i)
        X, Z = np.eye(v)[d.layout], np.eye(3 * v // 10)[np.arange(3 * v) // 10]
        NZ = X.T @ Z
        A = np.diag(X.sum(0)) - NZ @ NZ.T / 10 + 1 / v
        direct = timed(lambda A=A: np.trace(np.linalg.inv(A)))
        G = np.linalg.inv(A)
        H = G @ G
        U = np.stack([X[3] - X[1], NZ[:, 0] / 10 - NZ[:, 1] / 10], 1)

        def stored(G=G, H=H, U=U):  # classical rank-two update with dense products
            return U.T @ (G @ U), U.T @ (H @ U)

        two = timed(stored)
        ok = next(k for k in range(100) if np.isfinite(d.gain(int(i[k]), int(j[k]))))
        make = timed(lambda d=d, a=int(i[ok]), b=int(j[ok]): d.swap(a, b))
        rows.append(
            dict(treatments=v, plots=3 * v, direct_us=1e6 * direct, stored_inverse_us=1e6 * two,
                 swapcore_us=1e6 * fast, make_swap_ms=1e3 * make, speedup=direct / fast)
        )  # fmt: skip
    fs.table("speed", rows, 3)
    return rows


def quality():
    """Example 2: efficiency against the bound."""
    rows = []
    sizes = (
        [(24, 3, 6)]
        if QUICK
        else [
            (24, 3, 6),
            (48, 4, 8),
            (100, 3, 10),
            (100, 4, 10),
            (300, 3, 15),
            (1000, 3, 20),
            (1000, 2, 20),
        ]
    )
    for v, r, k in sizes:
        best, start, t = None, [], time.perf_counter()
        starts = 2 if QUICK else (20 if v <= 100 else 1)
        for s in range(starts):
            d = S.BlockDesign.resolvable(v, r, k, np.random.default_rng(s))
            start.append(d.bound() / d.value)
            d.optimise(2_000_000_000 if v > 100 else 100_000_000, seed=s)
            if best is None or d.value < best.value:
                best = d
        rows.append(
            dict(treatments=v, replicates=r, block_size=k, random=float(np.mean(start)),
                 optimised=best.bound() / best.value, starts=starts, seconds=round(time.perf_counter() - t, 1))
        )  # fmt: skip
    fs.table("quality", rows, 4)


def progress():
    """Example 3: 1000 treatments, efficiency against time."""
    v = 100 if QUICK else 1000
    d = S.BlockDesign.resolvable(v, 3, 20 if v == 1000 else 10, np.random.default_rng(3))
    bound, x, y, t = d.bound(), [0.0], [d.bound() / d.value], time.perf_counter()
    for s in range(3 if QUICK else 40):
        used = d.optimise(20_000_000, seed=s)
        x.append(time.perf_counter() - t)
        y.append(bound / d.value)
        if used < 20_000_000:
            break
    return x, y


def spatial():
    """Example 4: rows, columns and correlated errors for 60 treatments."""
    rows_, cols, v = 15, 12, 60
    r, c = np.divmod(np.arange(rows_ * cols), cols)
    dist = np.abs(np.subtract.outer(r, r)) + np.abs(np.subtract.outer(c, c))
    Vi = np.linalg.inv(0.8 * 0.7**dist + 0.2 * np.eye(len(r)))
    rep = np.arange(len(r)) // v
    W = np.eye(3)[rep]
    M = Vi - Vi @ W @ np.linalg.solve(W.T @ Vi @ W, W.T @ Vi)
    rng = np.random.default_rng(4)
    d = S.KernelDesign(S.start_layout(v, 3, rng), M, within=rep)
    random = np.mean(
        [S.KernelDesign(S.start_layout(v, 3, rng), M).pair_variance for _ in range(20)]
    )
    t = time.perf_counter()
    used = d.optimise(1_000_000 if QUICK else 50_000_000, seed=1)
    fs.table("spatial", [dict(treatments=v, plots=len(r), random=float(random), optimised=d.pair_variance,
                              evaluations=used, seconds=round(time.perf_counter() - t, 2))], 4)  # fmt: skip


if __name__ == "__main__":
    rows = speed()
    quality()
    x, y = progress()
    spatial()
    fig, ax = fs.plt.subplots(1, 2, figsize=(9.5, 3.5))
    v = [q["treatments"] for q in rows]
    for key, color, label in (
        ("direct_us", fs.GREY, "invert again"),
        ("stored_inverse_us", fs.ORANGE, "stored inverse"),
        ("swapcore_us", fs.BLUE, "swapcore"),
    ):
        ax[0].plot(v, [q[key] for q in rows], "o-", color=color, ms=5, label=label)
    ax[0].set(
        xscale="log",
        yscale="log",
        xlabel="treatments",
        ylabel="microseconds to judge one swap",
        xticks=v,
    )
    ax[0].set_xticklabels(v)
    ax[0].minorticks_off()
    ax[0].legend()
    ax[1].plot(x, y, color=fs.BLUE)
    ax[1].set(xlabel="seconds on one CPU core", ylabel="efficiency (share of the upper bound)")
    ax[1].set_title("1000 treatments, 3 replicates, blocks of 20", fontsize=10)
    fs.save(fig, "speed")
