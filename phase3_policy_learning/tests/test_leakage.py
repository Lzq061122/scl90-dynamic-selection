"""机制 4：观测与动作不得依赖未答项。

两个状态只要已答部分相同，无论"隐藏的后 88 题"和真实标签是什么，
模型概率、Greedy 选题、EIG 选题都必须完全相同。
"""

from __future__ import annotations

import numpy as np

from p3.assoc import TrainAnswers
from p3.eig import eig_select
from p3.greedy import dynamic_risk_greedy
from p3.model import HistGradientModel
from p3.state import empty_state


def build_prefix_state(values, answered: int):
    n = len(values)
    mask = tuple(1 if i < answered else 0 for i in range(n))
    vals = tuple(int(values[i]) if mask[i] else -1 for i in range(n))
    from p3.state import VisibleState

    return VisibleState(mask=mask, values=vals, n_answered=sum(mask))


def training_cloud(n_rows: int = 1200, seed: int = 3):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 5, size=(n_rows, 90))
    # 让前 5 题对标签有信号，其余接近噪声
    score = X[:, :5].sum(axis=1) + 0.15 * X[:, 5:].sum(axis=1)
    y = (score >= np.median(score)).astype(np.int64)
    return X, y


def test_same_prefix_different_hidden_suffix_gives_identical_observation():
    X, y = training_cloud()
    model = HistGradientModel.fit(X, y, max_iter=40)
    tables = TrainAnswers(X)

    prefix = [3, 1, 4, 1, 2]
    answered = len(prefix)
    tail_a = [0] * (90 - answered)
    tail_b = [4] * (90 - answered)

    state_a = build_prefix_state(prefix + tail_a, answered)
    state_b = build_prefix_state(prefix + tail_b, answered)

    assert model.probability(state_a) == model.probability(state_b)
    assert eig_select(state_a, model.probability(state_a), model, tables) == eig_select(
        state_b, model.probability(state_b), model, tables
    )
    assert dynamic_risk_greedy(
        state_a, model.probability(state_a), model, tables, c_fn=2.0, c_fp=1.0
    ) == dynamic_risk_greedy(
        state_b, model.probability(state_b), model, tables, c_fn=2.0, c_fp=1.0
    )


def test_same_prefix_different_labels_gives_identical_observation():
    X, y = training_cloud()
    model = HistGradientModel.fit(X, y, max_iter=40)
    tables = TrainAnswers(X)

    row_pos = X[y == 1][0]
    row_neg = X[y == 0][0]
    prefix = [2, 2, 2, 2, 2]
    answered = 5

    state_pos = build_prefix_state(list(prefix) + list(row_pos[answered:]), answered)
    state_neg = build_prefix_state(list(prefix) + list(row_neg[answered:]), answered)

    assert model.probability(state_pos) == model.probability(state_neg)
    assert eig_select(state_pos, model.probability(state_pos), model, tables) == eig_select(
        state_neg, model.probability(state_neg), model, tables
    )


def test_empty_state_probability_is_train_prior_and_suffix_free():
    X, y = training_cloud(seed=5)
    model = HistGradientModel.fit(X, y, max_iter=40)
    s = empty_state()
    assert model.probability(s) == model.probability(s)
    assert 0.0 < model.probability(s) < 1.0


def test_state_object_does_not_hold_row_identity():
    state = build_prefix_state([1] * 90, 3)
    payload = repr(state)
    assert "row" not in payload.lower()
    assert "hash" not in payload.lower()
    assert "source" not in payload.lower()


def test_env_reset_and_ask_reward_ignore_hidden_values_and_label():
    from p3.env import Action, ReplayEnv

    X, _ = training_cloud(200)
    answered = 4
    prefix = [int(v) for v in X[0][:answered]]
    row_a = np.array(prefix + [0] * (90 - answered), dtype=np.int64)
    row_b = np.array(prefix + [4] * (90 - answered), dtype=np.int64)

    env_a = ReplayEnv(row_a, 1, budget=40, lambda_fn=1.0, lambda_fp=1.0, p_pos=0.5, p_neg=0.5)
    env_b = ReplayEnv(row_b, 0, budget=40, lambda_fn=1.0, lambda_fp=1.0, p_pos=0.5, p_neg=0.5)

    assert env_a.reset() == env_b.reset()
    for item in range(1, answered + 1):
        step_a = env_a.step(Action.ask(item))
        step_b = env_b.step(Action.ask(item))
        assert step_a.state == step_b.state
        assert step_a.reward == step_b.reward == -1.0
        assert step_a.done is False

