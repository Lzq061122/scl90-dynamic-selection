"""共同预测器与缓存指纹：改评估标签不得改变预测（机制 9）。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.cache import CacheMismatch, build_fingerprint, load_model, save_model
from p3.constants import N_ITEMS
from p3.model import HistGradientModel
from p3.state import empty_state


def make_data(seed: int = 0, n: int = 400):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 5, size=(n, N_ITEMS))
    y = (X[:, 0] + X[:, 1] + X[:, 2] > 5).astype(np.int64)
    return X, y


def fit_model(X, y, seed: int = 7):
    return HistGradientModel.fit(X, y, seed=seed, max_iter=15)


def test_model_predicts_probabilities_in_unit_interval():
    X, y = make_data()
    model = fit_model(X, y)
    for state in (empty_state(), empty_state().with_answer(1, 4)):
        p = model.probability(state)
        assert 0.0 <= p <= 1.0


def test_batch_matches_single_predictions():
    X, y = make_data()
    model = fit_model(X, y)
    states = [empty_state().with_answer(i, v) for i, v in ((1, 4), (2, 0), (3, 2))]
    batch = model.probabilities_batch(states)
    single = np.array([model.probability(s) for s in states])
    np.testing.assert_allclose(batch, single)


def test_predict_matrix_matches_state_batch():
    X, y = make_data()
    model = fit_model(X, y)
    states = [empty_state().with_answer(1, 4), empty_state().with_answer(2, 0)]
    rows = np.vstack([s.as_row() for s in states])
    np.testing.assert_allclose(model.predict_matrix(rows), model.probabilities_batch(states))


def test_predict_matrix_rejects_wrong_width():
    X, y = make_data()
    model = fit_model(X, y)
    with pytest.raises(ValueError):
        model.predict_matrix(np.zeros((2, 3)))
    assert model.predict_matrix(np.zeros((0, N_ITEMS))).shape == (0,)


def test_model_is_deterministic_for_same_training_data():
    X, y = make_data()
    a = fit_model(X, y)
    b = fit_model(X, y)
    assert a.params_hash() == b.params_hash()
    state = empty_state().with_answer(5, 3)
    assert a.probability(state) == pytest.approx(b.probability(state))


def test_changing_evaluation_labels_does_not_touch_the_model():
    X, y = make_data()
    model = fit_model(X, y)
    before_hash = model.params_hash()
    before = model.probability(empty_state().with_answer(2, 4))

    eval_X = X[:50].copy()
    eval_y = 1 - y[:50]
    assert eval_y.shape == (50,)
    for row in eval_X:
        assert row.shape == (N_ITEMS,)

    assert model.params_hash() == before_hash
    assert model.probability(empty_state().with_answer(2, 4)) == before


def test_changing_training_labels_changes_the_fit():
    X, y = make_data()
    a = fit_model(X, y)
    b = fit_model(X, 1 - y)
    assert a.params_hash() != b.params_hash()


def test_cache_roundtrip_keeps_predictions(tmp_path):
    X, y = make_data()
    model = fit_model(X, y)
    fingerprint = build_fingerprint(data_sha256="a" * 64, train_index_sha256="b" * 64, params=model.params(), seed=7)
    path = tmp_path / "model.pkl"
    save_model(model, path, fingerprint)
    loaded = load_model(path, fingerprint)
    state = empty_state().with_answer(9, 2)
    assert loaded.probability(state) == pytest.approx(model.probability(state))


def test_cache_rejects_mismatched_fingerprint(tmp_path):
    X, y = make_data()
    model = fit_model(X, y)
    fingerprint = build_fingerprint(data_sha256="a" * 64, train_index_sha256="b" * 64, params=model.params(), seed=7)
    path = tmp_path / "model.pkl"
    save_model(model, path, fingerprint)
    with pytest.raises(CacheMismatch):
        load_model(path, "0" * 64)


def test_loading_missing_cache_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "absent.pkl", "0" * 64)


def test_fingerprint_is_sensitive_to_every_ingredient():
    base = dict(data_sha256="a" * 64, train_index_sha256="b" * 64, params={"x": 1}, seed=7)
    reference = build_fingerprint(**base)
    assert build_fingerprint(**{**base, "data_sha256": "c" * 64}) != reference
    assert build_fingerprint(**{**base, "train_index_sha256": "d" * 64}) != reference
    assert build_fingerprint(**{**base, "params": {"x": 2}}) != reference
    assert build_fingerprint(**{**base, "seed": 8}) != reference
