import numpy as np
import pytest

import swapcore as S


def trace_pinv(layout, v, M):
    X = np.eye(v)[layout]
    return np.trace(np.linalg.pinv(X.T @ M @ X))


def projector(f):
    Z = np.eye(max(f) + 1)[f]
    return Z @ np.linalg.inv(Z.T @ Z) @ Z.T


V, R, K = 12, 4, 6
N = V * R
BLOCK = np.arange(N) // K
ROW, COL = np.divmod(np.arange(N), 8)


def cases():
    rng = np.random.default_rng(0)
    d = rng.permutation(np.repeat(np.arange(V), R))
    eye, one = np.eye(N), np.full((N, N), 1 / N)
    c = S.random_coefficient(0.8, K)
    dist = np.abs(np.subtract.outer(ROW, ROW)) + np.abs(np.subtract.outer(COL, COL))
    Vi = np.linalg.inv(0.8 * 0.6**dist + 0.2 * eye)
    M = Vi - np.outer(Vi.sum(1), Vi.sum(1)) / Vi.sum()
    return {
        "blocks": (S.BlockDesign(d, BLOCK), eye - projector(BLOCK)),
        "random blocks": (S.BlockDesign(d, BLOCK, c), eye - c * projector(BLOCK) - (1 - c) * one),
        "rows and columns": (
            S.BlockDesign(d, [ROW, COL]),
            eye - projector(ROW) - projector(COL) + one,
        ),
        "spatial": (S.KernelDesign(d, M), M),
    }


@pytest.mark.parametrize("name", ["blocks", "random blocks", "rows and columns", "spatial"])
def test_value_and_gain_against_pseudo_inverse(name):
    design, M = cases()[name]
    assert design.value == pytest.approx(trace_pinv(design.layout, V, M))
    rng = np.random.default_rng(1)
    for _ in range(30):
        i, j = rng.integers(0, N, 2)
        g = design.gain(i, j)
        if not np.isfinite(g):
            continue
        d = design.layout
        d[i], d[j] = d[j], d[i]
        assert design.value - g == pytest.approx(trace_pinv(d, V, M))
        assert design.swap(i, j) == pytest.approx(g)
        assert np.array_equal(design.layout, d)
    assert design.drift() < 1e-8


def test_random_coefficient_is_the_mixed_model():
    """I - c P equals the inverse of I + g ZZ'."""
    g = 0.7
    Z = np.eye(8)[BLOCK]
    c = S.random_coefficient(g, K)
    assert np.allclose(np.linalg.inv(np.eye(N) + g * Z @ Z.T), np.eye(N) - c * projector(BLOCK))


def test_optimise_keeps_replicates_and_stays_above_the_bound():
    d = S.BlockDesign.resolvable(24, 3, 6, np.random.default_rng(2))
    before = d.value
    d.optimise(5_000_000, seed=1)
    assert d.bound() - 1e-9 <= d.value < before
    assert np.all(np.sort(d.layout.reshape(3, 24), 1) == np.arange(24))
    i, j = np.triu_indices(72, 1)
    assert d.gains(i, j).max() <= 1e-9 * d.value


def test_bound_is_reached_by_balanced_designs():
    fano = np.array([0, 1, 2, 0, 3, 4, 0, 5, 6, 1, 3, 5, 1, 4, 6, 2, 3, 6, 2, 4, 5])
    d = S.BlockDesign(fano, np.arange(21) // 3)
    assert d.value == pytest.approx(d.bound())
    assert d.value == pytest.approx(d.trace_bound)


def test_bound_holds_for_every_small_design():
    """All binary designs with 4 treatments in 4 blocks of 2 and 2 replicates."""
    from itertools import combinations_with_replacement

    pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    best = np.inf
    for blocks in combinations_with_replacement(pairs, 4):
        d = np.array(blocks).ravel()
        if np.array_equal(np.bincount(d, minlength=4), [2, 2, 2, 2]):
            best = min(best, S.BlockDesign(d, np.arange(8) // 2, v=4).value)
    assert best >= S.block_bound(4, 2, 2) - 1e-9
    assert best == pytest.approx(2.5)  # the 4-cycle


def test_disconnected_designs():
    d = S.BlockDesign([0, 1, 0, 1, 2, 3, 2, 3], np.arange(8) // 2, v=4)
    assert d.value == float("inf")


def test_forbidden_swaps_and_bad_input():
    d = S.BlockDesign.resolvable(6, 2, 3, np.random.default_rng(0))
    assert d.gain(0, 7) == -np.inf
    with pytest.raises(ValueError):
        d.swap(0, 7)
    with pytest.raises(ValueError):
        S.KernelDesign([0, 1, 0, 1], np.eye(4))
    with pytest.raises(ValueError):
        S.BlockDesign([0, 0, 1], [0, 0, 1]).bound()


def test_search_starts_from_a_disconnected_layout():
    """Two separate halves: no single swap can be evaluated, so the search used to do nothing."""
    start = [0, 1, 0, 1, 2, 3, 2, 3]
    d = S.BlockDesign(start, np.arange(8) // 2, v=4)
    assert d.value == np.inf
    d.optimise()
    assert d.value == pytest.approx(2.5)  # the best possible, see above
    assert np.array_equal(np.bincount(d.layout), [2, 2, 2, 2])


def test_a_hopeless_structure_is_reported():
    d = S.BlockDesign([0, 1, 2, 3], [0, 0, 1, 1], v=4)  # 4 plots in 2 blocks, 4 treatments
    with pytest.raises(RuntimeError, match="no layout"):
        d.optimise()
