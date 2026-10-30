"""q 多类诊断：随机 mask 探针、逐 probe 指标、与 fit 边际的配对差。"""

from __future__ import annotations

import numpy as np
import pytest

from p3.assoc import TrainAnswers
from p3.q_diagnostics import (
    QProbe,
    probe_states,
    score_probes,
    state_of_probe,
)


def _tables():
    rng = np.random.default_rng(0)
    rows = rng.integers(0, 5, size=(200, 6))
    rows[:, 5] = (rows[:, 4] + rows[:, 3]) % 5
    return TrainAnswers(rows), rows


def test_probes_are_deterministic_for_a_seed():
    _, rows = _tables()
    first = probe_states(rows, seed=7, n_values=(0, 1, 3))
    second = probe_states(rows, seed=7, n_values=(0, 1, 3))
    assert first == second


def test_probe_selection_depends_only_on_shape_and_seed():
    _, rows = _tables()
    probes = probe_states(rows, seed=7, n_values=(0, 2))
    shifted = (rows + 1) % 5
    also = probe_states(shifted, seed=7, n_values=(0, 2))
    assert [p.target_item for p in probes] == [p.target_item for p in also]
    assert [p.answered_items for p in probes] == [p.answered_items for p in also]


def test_each_subject_gets_one_probe_per_item_count():
    _, rows = _tables()
    n_values = (0, 1, 5)
    probes = probe_states(rows, seed=9, n_values=n_values)
    assert len(probes) == len(rows) * len(n_values)
    for probe in probes:
        assert probe.n_answered == len(probe.answered_items)
        assert probe.n_answered == len(probe.answered_values)
        assert probe.target_item not in probe.answered_items
        assert probe.answered_items == tuple(sorted(probe.answered_items))


def test_zero_answer_probe_uses_the_marginal():
    tables, rows = _tables()
    probes = [p for p in probe_states(rows, seed=3, n_values=(0,)) if p.subject == 0]
    probe = probes[0]
    q = tables.q_for(state_of_probe(probe), probe.target_item - 1)
    assert q == pytest.approx(tables.marginal()[probe.target_item - 1], abs=1e-12)


def test_hand_computable_scores():
    tables = TrainAnswers(np.array([[0, 0]] * 40 + [[0, 1]] * 10 + [[1, 0]] * 40 + [[1, 1]] * 10))
    probe = QProbe(
        n_answered=1,
        subject=0,
        target_item=2,
        answered_items=(1,),
        answered_values=(0,),
    )
    q = tables.q_for(state_of_probe(probe), 1)
    assert q[0] == pytest.approx(0.8, abs=1e-12)
    report = score_probes([probe], tables, np.array([[0, 0]]))
    item = report["probes"][0]
    assert item["log_loss"] == pytest.approx(-np.log(0.8), abs=1e-12)
    assert item["brier"] == pytest.approx((0.8 - 1.0) ** 2 + 0.2**2, abs=1e-12)


def test_paired_difference_against_the_unconditional_marginal():
    tables, rows = _tables()
    probes = probe_states(rows, seed=5, n_values=(0, 5))
    report = score_probes(probes, tables, rows)
    overall = report["overall"]
    assert overall["n"] == len(probes)
    assert overall["log_loss"] <= overall["baseline_log_loss"] + 0.05
    assert overall["paired_log_loss_delta"] == pytest.approx(
        overall["log_loss"] - overall["baseline_log_loss"], abs=1e-12
    )


def test_layers_cover_every_probe_and_reliability_bins_add_up():
    tables, rows = _tables()
    probes = probe_states(rows, seed=5, n_values=(0, 1, 5))
    report = score_probes(probes, tables, rows)
    assert set(report["by_n"]) == {0, 1, 5}
    assert sum(layer["n"] for layer in report["by_n"].values()) == len(probes)
    assert sum(bin_["n"] for bin_ in report["reliability"]) == len(probes)
    assert sum(layer["n"] for layer in report["by_target"].values()) == len(probes)
    assert report["scope"] == "random_mask"


def test_scope_can_be_relabelled_for_policy_paths():
    tables, rows = _tables()
    probes = probe_states(rows, seed=5, n_values=(0,))
    report = score_probes(probes, tables, rows, scope="policy_path")
    assert report["scope"] == "policy_path"


def test_empty_probe_list_returns_zero_counts():
    tables, rows = _tables()
    report = score_probes([], tables, rows)
    assert report["overall"]["n"] == 0
    assert report["overall"]["log_loss"] is None
    assert report["by_n"] == {}


def test_repeated_states_are_reported_but_not_counted_as_independent_units():
    rows = np.array([[0, 1, 2], [0, 1, 2], [3, 4, 0]], dtype=np.int64)
    tables = TrainAnswers(rows)
    probes = probe_states(rows, seed=1, n_values=(0, 1))
    report = score_probes(probes, tables, rows)
    overall = report["overall"]
    assert overall["n"] == len(probes)
    assert overall["n_unique_states"] < overall["n"]
    assert overall["n_subjects"] == len(rows)
    assert overall["independent_units"] == "subject"
