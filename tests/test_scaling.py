import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import scaling  # noqa: E402
from encoding import fcgr, pfcgr  # noqa: E402


@pytest.fixture
def batch():
    rng = np.random.default_rng(3)
    seqs = ["".join(rng.choice(list("ACGTN"), p=[0.24, 0.24, 0.24, 0.24, 0.04], size=n)) for n in (3000, 3500, 4000)]
    lengths = np.array([len(s) for s in seqs])
    p = np.stack([pfcgr(s, 4) for s in seqs])
    f = np.stack([fcgr(s, 4) for s in seqs])[:, None]
    return p, f, lengths


def test_relative_counts_sum_to_one_and_positions_are_fractions(batch):
    p, f, lengths = batch
    rel = scaling.relative(p, lengths)
    np.testing.assert_allclose(rel[:, 0].sum(axis=(1, 2)), 1, rtol=1e-5)
    np.testing.assert_allclose(rel[:, 1], p[:, 1] / lengths[:, None, None], rtol=1e-6)
    np.testing.assert_allclose(rel[:, 2], p[:, 2] / lengths[:, None, None], rtol=1e-6)
    np.testing.assert_array_equal(rel[:, 3:], p[:, 3:])
    assert rel[:, 1].max() <= 1 and rel[:, 2].max() <= 0.5
    np.testing.assert_allclose(scaling.relative(f, lengths)[:, 0], rel[:, 0], rtol=1e-6)


def test_fit_matches_numpy_and_is_chunk_independent(batch, monkeypatch):
    p, _, lengths = batch
    rel = scaling.relative(p, lengths).astype(np.float64)
    expected_mean = rel.mean(axis=(0, 2, 3))
    expected_std = rel.std(axis=(0, 2, 3))
    monkeypatch.setattr(scaling, "CHUNK", 1)
    stats = scaling.fit(p, lengths)
    np.testing.assert_allclose(stats["mean"], expected_mean, rtol=1e-6)
    np.testing.assert_allclose(stats["std"], expected_std, rtol=1e-5)


def test_transform_standardises_fit_data_and_reuses_frozen_stats(batch, tmp_path):
    p, _, lengths = batch
    stats = scaling.fit(p, lengths)
    scaling.save_stats(stats, tmp_path / "s.json")
    frozen = scaling.load_stats(tmp_path / "s.json")
    out = scaling.transform(p, lengths, frozen, tmp_path / "out.npy")
    np.testing.assert_allclose(out.mean(axis=(0, 2, 3)), 0, atol=1e-4)
    np.testing.assert_allclose(out.std(axis=(0, 2, 3)), 1, atol=1e-4)
    again = scaling.transform(p[:1], lengths[:1], frozen, tmp_path / "one.npy")
    np.testing.assert_array_equal(again[0], out[0])
