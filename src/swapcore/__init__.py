"""Fast swap search for A-optimal designs with a compiled engine.

`BlockDesign` is for block, row-column and random-block models with independent errors,
`KernelDesign` for any other linear mixed model, given its kernel matrix M.
"""

from __future__ import annotations

import numpy as np

from ._core import Engine, block_bound

__all__ = ["BlockDesign", "KernelDesign", "block_bound", "random_coefficient", "start_layout"]
__version__ = "0.1.0"


def random_coefficient(ratio: float, size: int) -> float:
    """Coefficient of a random block effect: variance ratio block/error, plots per block."""
    return size * ratio / (1 + size * ratio)


def start_layout(v: int, replicates: int, rng: np.random.Generator) -> np.ndarray:
    """Each run of v plots contains every treatment once, in random order."""
    return np.concatenate([rng.permutation(v) for _ in range(replicates)])


class _Design:
    _e: Engine
    v: int

    @property
    def layout(self) -> np.ndarray:
        """Treatment of each plot."""
        return np.array(self._e.treatment)

    @property
    def value(self) -> float:
        """trace(C^+), infinite if a treatment comparison cannot be estimated."""
        return self._e.value

    @property
    def pair_variance(self) -> float:
        """Average variance of a treatment comparison, in units of the error variance."""
        return 2 * self.value / (self.v - 1)

    def gain(self, i: int, j: int) -> float:
        """Decrease of `value` if plots i and j swap; -inf if the swap is not allowed."""
        return self._e.gain(i, j)

    def gains(self, i, j) -> np.ndarray:
        """`gain` for arrays of plots."""
        return self._e.gains(np.ravel(i), np.ravel(j))

    def swap(self, i: int, j: int) -> float:
        """Swap two plots and return the gain."""
        return self._e.swap(i, j)

    def optimise(self, evaluations: int = 10_000_000, seed: int = 0) -> int:
        """Search until no swap helps or the evaluations are used up."""
        return self._e.optimise(evaluations, seed)

    def drift(self) -> float:
        """Rounding error collected in `value` since the last refresh."""
        return self._e.drift()

    def refresh(self) -> None:
        self._e.refresh()

    @property
    def trace_bound(self) -> float:
        """Lower bound of trace(C^+) for all designs with the same trace of C."""
        return self._e.trace_bound()


class BlockDesign(_Design):
    """Block structure with independent errors.

    factors: one or more label arrays, for example blocks, or rows and columns.
    coefficients: 1 for fixed effects, `random_coefficient(...)` for random blocks.
    within: labels of groups that swaps must not leave (usually the replicate).
    """

    def __init__(self, layout, factors, coefficients=None, within=None, v: int | None = None):
        layout = np.asarray(layout, int)
        factors = [np.unique(f, return_inverse=True)[1].tolist() for f in np.atleast_2d(factors)]
        c = (
            [1.0] * len(factors)
            if coefficients is None
            else [float(x) for x in np.atleast_1d(coefficients)]
        )
        self.v = int(layout.max()) + 1 if v is None else v
        self._e = Engine.blocks(layout.tolist(), factors, c, _labels(within), self.v)
        self._sizes = np.bincount(factors[0]) if len(factors) == 1 and c[0] == 1 else None

    def bound(self) -> float:
        """Lower bound of `value` over all binary designs with the same v, r and k.

        For one fixed block factor, equal replication and equal blocks of at most v plots.
        """
        r = np.bincount(self.layout, minlength=self.v)
        k = self._sizes
        if k is None or len(set(r.tolist())) > 1 or len(set(k.tolist())) > 1 or k[0] > self.v:
            raise ValueError("the bound needs equal replication and equal fixed blocks, k <= v")
        return block_bound(self.v, int(r[0]), int(k[0]))

    @classmethod
    def resolvable(cls, v: int, replicates: int, block_size: int, rng) -> BlockDesign:
        """Random start: complete replicates, each cut into blocks of `block_size`."""
        if v % block_size:
            raise ValueError("block_size must divide v")
        n = v * replicates
        plot = np.arange(n)
        return cls(start_layout(v, replicates, rng), plot // block_size, within=plot // v, v=v)


class KernelDesign(_Design):
    """Any model, given the n x n kernel M = V^-1 - V^-1 W (W'V^-1 W)^- W'V^-1."""

    def __init__(self, layout, M, within=None, v: int | None = None):
        layout, M = np.asarray(layout, int), np.asarray(M, float)
        if not np.allclose(M, M.T) or not np.allclose(M.sum(1), 0, atol=1e-8):
            raise ValueError("M must be symmetric with M 1 = 0")
        self.v = int(layout.max()) + 1 if v is None else v
        self._e = Engine.kernel(layout.tolist(), M, _labels(within), self.v)


def _labels(within) -> list[int]:
    return [] if within is None else np.unique(within, return_inverse=True)[1].tolist()
