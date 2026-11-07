import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from encoding import kmer_windows, pfcgr, pixel_index, positional_moments  # noqa: E402

SAMPLE_FASTA = Path(__file__).resolve().parents[1] / "data" / "sample" / "sequences.fasta.zst"


def random_seq(rng, length, alphabet="ACGT", n_frac=0.0):
    seq = rng.choice(list(alphabet), size=length)
    if n_frac:
        seq[rng.random(length) < n_frac] = "N"
    return "".join(seq)


def complexcgr_fcgr(seq, k):
    # Port of complexcgr 0.8.0 FCGR (AlgoLab, MIT): its numpy<2 pin blocks installing it here.
    corners = {"A": (1, 1), "C": (-1, 1), "G": (-1, -1), "T": (1, -1)}
    side = 2**k
    grid = np.zeros((side, side))
    counts = defaultdict(int)
    for i in range(len(seq) - k + 1):
        kmer = seq[i : i + k]
        if "N" not in kmer:
            counts[kmer] += 1
    for kmer, freq in counts.items():
        x = y = 0.0
        for b in kmer:
            x = (x + corners[b][0]) / 2
            y = (y + corners[b][1]) / 2
        cx, cy = np.ceil(np.array([(x + 1) / 2, (y + 1) / 2]) * side)
        grid[side - int(cy), int(cx) - 1] = freq
    return grid


def terriberry(positions):
    n = mean = m2 = m3 = m4 = 0.0
    for x in positions:
        n1 = n
        n += 1
        delta = x - mean
        delta_n = delta / n
        delta_n2 = delta_n * delta_n
        term1 = delta * delta_n * n1
        mean += delta_n
        m4 += term1 * delta_n2 * (n * n - 3 * n + 3) + 6 * delta_n2 * m2 - 4 * delta_n * m3
        m3 += term1 * delta_n * (n - 2) - 3 * delta_n * m2
        m2 += term1
    return n, mean, m2, m3, m4


def positions_by_kmer(seq, k):
    out = defaultdict(list)
    for i in range(len(seq) - k + 1):
        kmer = seq[i : i + k]
        if set(kmer) <= set("ACGT"):
            out[kmer].append(i + 1)
    return out


def kmer_code(kmer):
    return int("".join(str("ACGT".index(b)) for b in kmer), 4)


@pytest.mark.parametrize("k", [1, 2, 3, 6])
def test_pixel_index_is_bijection(k):
    idx = pixel_index(k)
    assert sorted(idx) == list(range(4**k))


@pytest.mark.parametrize("k", [2, 4, 6])
@pytest.mark.parametrize("n_frac", [0.0, 0.01])
def test_fcgr_matches_complexcgr(k, n_frac):
    rng = np.random.default_rng(k)
    seq = random_seq(rng, 5_000, n_frac=n_frac)
    np.testing.assert_array_equal(pfcgr(seq, k)[0], complexcgr_fcgr(seq, k))


def test_fcgr_matches_complexcgr_on_real_genome():
    if not SAMPLE_FASTA.exists():
        pytest.skip("run src/sample.py first")
    from splitting import open_fasta_text
    from Bio import SeqIO

    with open_fasta_text(SAMPLE_FASTA) as fh:
        record = next(SeqIO.parse(fh, "fasta"))
    seq = "".join(b if b in "ACGT" else "N" for b in str(record.seq).upper())
    np.testing.assert_array_equal(pfcgr(seq)[0], complexcgr_fcgr(seq, 6))


def test_ambiguous_windows_skipped_and_positions_kept():
    codes, starts = kmer_windows("ACGTACNGTACG", 3)
    assert starts.tolist() == [1, 2, 3, 4, 8, 9, 10]
    assert codes[4] == kmer_code("GTA")


@pytest.mark.parametrize("k", [2, 3])
def test_population_matches_welford_terriberry(k):
    rng = np.random.default_rng(0)
    seq = random_seq(rng, 3_000, n_frac=0.01)
    got = positional_moments(seq, k, "population")
    for kmer in map("".join, product("ACGT", repeat=k)):
        pos = positions_by_kmer(seq, k).get(kmer, [])
        c = kmer_code(kmer)
        n, mean, m2, m3, m4 = terriberry(pos)
        assert got[0, c] == n
        if n >= 1:
            assert got[1, c] == pytest.approx(mean)
        if n >= 2:
            assert got[2, c] == pytest.approx(np.sqrt(m2 / n))
        if n >= 3:
            assert got[3, c] == pytest.approx(np.sqrt(n) * m3 / m2**1.5, abs=1e-9)
        if n >= 4:
            assert got[4, c] == pytest.approx(n * m4 / m2**2 - 3, abs=1e-9)


@pytest.mark.parametrize("k", [2, 3])
def test_sample_matches_scipy(k):
    rng = np.random.default_rng(1)
    seq = random_seq(rng, 3_000)
    got = positional_moments(seq, k, "sample")
    for kmer, pos in positions_by_kmer(seq, k).items():
        c = kmer_code(kmer)
        pos = np.asarray(pos, dtype=float)
        if len(pos) >= 2:
            assert got[2, c] == pytest.approx(np.std(pos, ddof=1))
        if len(pos) >= 3:
            assert got[3, c] == pytest.approx(stats.skew(pos, bias=False), abs=1e-9)
        if len(pos) >= 4:
            assert got[4, c] == pytest.approx(stats.kurtosis(pos, fisher=True, bias=False), abs=1e-9)


@pytest.mark.parametrize("estimator", ["population", "sample"])
def test_thresholds_zero_out_rare_kmers(estimator):
    single = positional_moments("AAACTTTT", 2, estimator)
    ac = kmer_code("AC")
    assert single[0, ac] == 1 and single[1, ac] == 3
    assert (single[2:, ac] == 0).all()

    pair = positional_moments("GC" + "A" * 5 + "GC", 2, estimator)
    gc = kmer_code("GC")
    assert pair[0, gc] == 2 and pair[2, gc] > 0
    assert pair[3, gc] == 0 and pair[4, gc] == 0

    triple = positional_moments("CA" + "T" * 4 + "CA" + "T" * 10 + "CA", 2, estimator)
    ca = kmer_code("CA")
    assert triple[0, ca] == 3 and triple[2, ca] > 0
    assert triple[3, ca] != 0
    assert triple[4, ca] == 0


def test_absent_kmers_are_zero():
    got = pfcgr("AAAAAAAAAA", 2)
    assert got[:, :, :].sum(axis=(1, 2))[0] == 9
    mask = np.ones((4, 4), dtype=bool)
    mask.flat[pixel_index(2)[kmer_code("AA")]] = False
    assert (got[:, mask] == 0).all()
