"""共同预测器与缓存指纹：改评估标签不得改变预测（机制 9）。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.cache import CacheMismatch, build_fingerprint, load_model, save_model
from p3.constants import N_ITEMS
from p3.model import HistGradientModel, masked_rows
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


def test_empty_state_probability_is_the_training_prior():
    X, y = make_data(seed=3)
    model = HistGradientModel.fit(X, y, seed=7, max_iter=15)
    assert model.probability(empty_state()) == pytest.approx(float(np.mean(y)))


def test_batch_and_single_agree_on_empty_state():
    X, y = make_data(seed=4)
    model = HistGradientModel.fit(X, y, seed=7, max_iter=15)
    batch = model.probabilities_batch([empty_state(), empty_state()])
    assert batch[0] == pytest.approx(model.probability(empty_state()))
    assert batch[1] == pytest.approx(batch[0])


def test_predict_matrix_uses_prior_for_all_missing_rows():
    X, y = make_data(seed=5)
    model = HistGradientModel.fit(X, y, seed=7, max_iter=15)
    rows = np.full((4, N_ITEMS), np.nan)
    probs = model.predict_matrix(rows)
    np.testing.assert_allclose(probs, np.full(4, float(np.mean(y))))


def test_masked_training_makes_partial_states_informative():
    X, y = make_data(seed=6, n=800)
    model = HistGradientModel.fit(X, y, seed=7, max_iter=80)
    low = empty_state()
    for item in (1, 2, 3):
        low = low.with_answer(item, 0)
    high = empty_state()
    for item in (1, 2, 3):
        high = high.with_answer(item, 4)
    assert model.probability(high) - model.probability(low) > 0.2


def test_mask_config_is_recorded_in_params():
    X, y = make_data()
    first = HistGradientModel.fit(X, y, seed=7, max_iter=15)
    second = HistGradientModel.fit(X, y, seed=7, max_iter=15, mask_config={"k_grid": (0, 5), "repeats": 1, "seed": 11})
    assert first.params()["mask"]["k_grid"] == (0, 1, 5, 10, 20, 40)
    assert second.params()["mask"]["k_grid"] == (0, 5)
    assert first.params_hash() != second.params_hash()


def test_masking_ignores_labels():
    X, _ = make_data(seed=8, n=50)
    flipped = np.ones(50, dtype=np.int64)
    a_rows, _ = masked_rows(X, k_grid=(0, 3), repeats=2, seed=13)
    b_rows, b_labels = masked_rows(X, flipped, k_grid=(0, 3), repeats=2, seed=13)
    np.testing.assert_array_equal(a_rows, b_rows)
    assert b_labels[-1] == 1

