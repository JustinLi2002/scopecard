"""Empirical coupling bounds. Counts x, y are twice above plus tie count."""
import numpy as np

METRICS = {"MRR": None, "H1": 1, "H10": 10}
BINS = (2, 4, 8, 16, 32, 64)
WIDTHS = (8, 4, 2, 1)


def rank(x):
    return 1 + (x + 1) // 2


def value(x, k=None):
    return 1.0 / rank(x) if k is None else (rank(x) <= k).astype(float)


def _max_success(a, b, limit):
    # Match the largest remaining a with the smallest b that is still available.
    j = 0
    for v in a[::-1]:
        if v + b[j] <= limit:
            j += 1
    return j


def threshold_bounds(a, b, k):
    """Sorted nonempty equal-size inputs. Return the minimum and maximum hit totals."""
    c = 2 * (k - 1)
    return (len(a) - _max_success(-a[::-1], -b[::-1], -c-1),
            _max_success(a, b, c))


def blocks(x, y, keys):
    # Without a row key, permutations within each block are unconstrained.
    order = np.lexsort(tuple(keys))
    markers = np.zeros(len(order)-1, bool)
    for key in keys:
        markers |= np.diff(key[order]) != 0
    xs, ys = x[order], y[order]
    starts = np.r_[0, 1+np.flatnonzero(markers), len(x)]
    for l, r in zip(starts[:-1], starts[1:]):
        yield np.sort(xs[l:r]), np.sort(ys[l:r])


def totals(x, y, keys, k, *, parity=False):
    lo = hi = 0.
    for a, b in blocks(x, y, keys):
        if k is not None:
            low, high = threshold_bounds(a, b, k)
        elif parity:
            assert np.all(a % 2 == a[0] % 2)
            low, high = value(a+b[::-1]).sum(), value(a+b).sum()
        else:
            # Outer lower bound rounds both separately. Outer upper ignores rounding.
            low = (1. / (rank(a) + rank(b[::-1]) - 1)).sum()
            high = (1. / (1. + .5*(a+b))).sum()
        lo += low
        hi += high
    return lo/len(x), hi/len(x)


def bounds(x, y, nu, k):
    """Levels of release for one metric and fit. Each interval is inclusive."""
    x, y, nu = (np.asarray(z, dtype=np.int64) for z in (x, y, nu))
    assert x.shape == y.shape == nu.shape and x.ndim == 1 and len(x)
    assert min(x.min(), y.min()) >= 0 and np.all(y <= 2*nu)
    o, u, full = [value(z, k).mean() for z in (x, y, x+y)]
    low_o = value(x+2*nu, k).mean()
    low_mean = max(low_o, o+u-1 if k is None or k == 1 else 0.)
    high_mean = min(o, u)
    a, b = totals(x, y, [nu], k)
    result = {"O": (low_o, o), "means": (low_mean, high_mean),
              "hist": (max(low_mean, a), min(high_mean, b))}
    keys = [nu, x % 2]
    result["parity"] = totals(x, y, keys, k, parity=True)
    if k is None:
        for B in BINS:
            band = B // rank(x)
            lo, hi = totals(x, y, keys+[band], k, parity=True)
            assert hi-lo <= 1/(2*B) + 1e-12
            result[f"bins{B}"] = (lo, hi)
    else:
        for w in WIDTHS:
            band = np.minimum(rank(x)-1, k) // w
            # Separate all already missed queries from in-range ranks.
            band[rank(x) > k] = k
            result[f"width{w}"] = totals(x, y, keys+[band], k, parity=True)
        assert abs(result["width1"][1]-result["width1"][0]) < 1e-12
    result["joined"] = (full, full)
    prev = (-1., 2.)
    for level, (lo, hi) in result.items():
        assert prev[0]-1e-12 <= lo <= full+1e-12 and full-1e-12 <= hi <= prev[1]+1e-12, (level, prev, lo, hi, full)
        prev = lo, hi
    return result


def change_budget(retained_rank, capacities, required_loss, k=None):
    """Minimum number of new strict outrankings to lose >= required_loss in SUM.
    Independent queries, no new ties, opponent unchanged. None if unreachable.
    Uses exact rational arithmetic for integer ranks and a rational loss.
    """
    from fractions import Fraction
    from heapq import heapify, heappop, heappush
    if len(retained_rank) != len(capacities) or min(retained_rank) < 1 or min(capacities) < 0:
        raise ValueError("Invalid ranks or capacities")
    need = Fraction(required_loss)
    if need <= 0:
        return 0
    if k is not None:
        costs = sorted(k+1-int(r) for r, cap in zip(retained_rank, capacities) if r <= k < r+cap)
        count = -(-need.numerator // need.denominator)
        return sum(costs[:count]) if len(costs) >= count else None
    heap = [(int(r), int(cap)) for r, cap in zip(retained_rank, capacities) if cap]
    heapify(heap)
    steps = 0
    while heap:
        r, left = heappop(heap)
        need -= Fraction(1, r*(r+1))
        steps += 1
        if need <= 0:
            return steps
        if left > 1:
            heappush(heap, (r+1, left-1))
    return None
