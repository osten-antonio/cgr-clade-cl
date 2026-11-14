from functools import lru_cache

import numpy as np

K = 6
CORNERS = {"A": (1, 1), "C": (-1, 1), "G": (-1, -1), "T": (1, -1)}
BASES = "ACGT"
CHANNELS = ("count", "mean", "std", "skewness", "kurtosis")
ESTIMATORS = ("population", "sample")
MIN_OCCURRENCES = {"std": 2, "skewness": 3, "kurtosis": 4}

_LUT = np.full(256, -1, dtype=np.int8)
for _code, _base in enumerate(BASES):
    _LUT[ord(_base)] = _code
    _LUT[ord(_base.lower())] = _code


@lru_cache(maxsize=None)
def pixel_index(k=K):
    """Flat 2^k x 2^k pixel index for every k-mer, k-mers in base-4 order (A,C,G,T)."""
    side = 2**k
    digits = (np.arange(4**k)[:, None] // 4 ** np.arange(k - 1, -1, -1)) % 4
    cx = np.array([CORNERS[b][0] for b in BASES])[digits]
    cy = np.array([CORNERS[b][1] for b in BASES])[digits]
    # CGR walk from (0,0): x_k = sum_j c_j / 2^(k-j+1); then complexcgr's
    # (row, col) = (2^k - ceil(y') + 1, ceil(x')) with x' = (x+1)/2 * 2^k.
    weights = 0.5 ** np.arange(k, 0, -1)
    x = (cx * weights).sum(axis=1)
    y = (cy * weights).sum(axis=1)
    col = np.ceil((x + 1) / 2 * side).astype(np.int64) - 1
    row = side - np.ceil((y + 1) / 2 * side).astype(np.int64)
    return row * side + col


def kmer_windows(seq, k=K):
    """Codes and 1-based genome start positions of every k-mer made only of A/C/G/T."""
    arr = _LUT[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)].astype(np.int64)
    n = arr.size - k + 1
    if n <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    invalid = np.concatenate(([0], np.cumsum(arr < 0)))
    valid = invalid[k:] - invalid[:n] == 0
    codes = np.zeros(n, dtype=np.int64)
    for j in range(k):
        codes = codes * 4 + arr[j : j + n]
    starts = np.arange(1, n + 1, dtype=np.int64)
    return codes[valid], starts[valid]


def _to_grid(values, k):
    side = 2**k
    grid = np.zeros(side * side, dtype=np.float32)
    grid[pixel_index(k)] = values
    return grid.reshape(side, side)


def fcgr(seq, k=K):
    codes, _ = kmer_windows(seq, k)
    return _to_grid(np.bincount(codes, minlength=4**k), k)


def positional_moments(seq, k=K, estimator="population"):
    """Per-k-mer count, mean, std, skewness and excess kurtosis of start positions.

    Statistics are 0 where undefined or below MIN_OCCURRENCES.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}")
    codes, pos = kmer_windows(seq, k)
    size = 4**k
    n = np.bincount(codes, minlength=size).astype(np.float64)
    present = n > 0
    mean = np.divide(np.bincount(codes, weights=pos, minlength=size), n, out=np.zeros(size), where=present)

    # Two-pass central sums: same values as Welford/Terriberry, avoids precision loss of raw p^4 sums.
    d = pos - mean[codes]
    m2, m3, m4 = (np.bincount(codes, weights=d**p, minlength=size) for p in (2, 3, 4))

    ok_std = n >= MIN_OCCURRENCES["std"]
    ok_skew = (n >= MIN_OCCURRENCES["skewness"]) & (m2 > 0)
    ok_kurt = (n >= MIN_OCCURRENCES["kurtosis"]) & (m2 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        g1 = np.sqrt(n) * m3 / m2**1.5
        g2 = n * m4 / m2**2 - 3
        if estimator == "population":
            std = np.sqrt(m2 / n)
            skew, kurt = g1, g2
        else:
            std = np.sqrt(m2 / (n - 1))
            skew = g1 * np.sqrt(n * (n - 1)) / (n - 2)
            kurt = ((n + 1) * g2 + 6) * (n - 1) / ((n - 2) * (n - 3))

    return np.stack(
        [
            n,
            mean,
            np.where(ok_std, std, 0.0),
            np.where(ok_skew, skew, 0.0),
            np.where(ok_kurt, kurt, 0.0),
        ]
    )


def pfcgr(seq, k=K, estimator="population"):
    return np.stack([_to_grid(v, k) for v in positional_moments(seq, k, estimator)])
