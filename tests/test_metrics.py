import numpy as np
import pytest

from app.metrics import SQNR_CAP_DB, TensorStats, compare_arrays


def test_identical():
    a = np.arange(10, dtype="float32")
    m = compare_arrays(a, a)
    assert m["cosine"] == pytest.approx(1.0) and m["max_abs_diff"] == 0 and m["mean_abs_diff"] == 0
    assert m["sqnr_db"] == SQNR_CAP_DB


def test_known_values():
    ref = np.array([1.0, 0.0, 0.0, 0.0])
    q = np.array([1.0, 0.1, 0.0, 0.0])
    m = compare_arrays(ref, q)
    assert m["max_abs_diff"] == pytest.approx(0.1)
    assert m["mean_abs_diff"] == pytest.approx(0.025)
    assert m["sqnr_db"] == pytest.approx(20.0, abs=1e-6)
    assert m["cosine"] == pytest.approx(1 / np.sqrt(1.01))


def test_zero_reference_and_nan():
    z = np.zeros(4)
    assert compare_arrays(z, z)["cosine"] == 1.0
    assert compare_arrays(z, np.ones(4))["cosine"] == 0.0
    assert compare_arrays(z, np.ones(4))["sqnr_db"] is None
    m = compare_arrays(np.ones(3), np.array([1, np.nan, 1]))
    assert m["has_nan"] is True


def test_streaming_matches_batch():
    rng = np.random.default_rng(1)
    r, q = rng.normal(size=(3, 50)), rng.normal(size=(3, 50))
    st = TensorStats()
    for i in range(3):
        st.update(r[i], q[i])
    a, b = st.result(), compare_arrays(r, q)
    for k in ("cosine", "sqnr_db", "max_abs_diff", "mean_abs_diff"):
        assert a[k] == pytest.approx(b[k])
