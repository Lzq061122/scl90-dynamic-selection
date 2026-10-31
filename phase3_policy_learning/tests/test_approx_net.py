"""Mechanism checks for the function-approximation entry; needs torch.

Run inside the task-local environment:

    phase3_policy_learning/.venv-approx/Scripts/python.exe -m pytest \
        phase3_policy_learning/tests/test_approx_net.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from p3 import approx  # noqa: E402
from p3.state import VisibleState  # noqa: E402


def make_state(values: dict[int, int]) -> VisibleState:
    mask = [0] * 90
    vals = [-1] * 90
    for item, value in values.items():
        mask[item - 1] = 1
        vals[item - 1] = value
    return VisibleState(mask=tuple(mask), values=tuple(vals), n_answered=len(values))


def flat_bias(agent: approx.ApproxAgent, values: list[float]) -> None:
    """Force a known Q pattern by zeroing the hidden weights and setting the bias."""
    with torch.no_grad():
        for layer in (agent.online.fc1, agent.online.fc2):
            layer.weight.zero_()
        agent.online.fc1.bias.zero_()
        agent.online.fc2.bias.copy_(torch.as_tensor(values, dtype=torch.float32))
        agent.target.load_state_dict(agent.online.state_dict())


def test_illegal_action_is_never_selected_even_with_the_highest_q() -> None:
    agent = approx.ApproxAgent(seed=1)
    bias = [0.0] * approx.N_ACTIONS
    bias[5] = 1e6  # item 6 is illegal: it is already answered
    flat_bias(agent, bias)
    state = make_state({6: 4})
    mask = approx.action_mask(state, budget=40)
    assert not mask[5]
    rng = np.random.default_rng(0)
    picked = {agent.select(approx.encode_state(state), mask, epsilon=0.0, rng=rng) for _ in range(5)}
    assert picked == {0}


def test_terminal_transition_does_not_bootstrap() -> None:
    agent = approx.ApproxAgent(seed=2, batch_size=8, gamma=1.0)
    state = approx.encode_state(make_state({1: 1}))
    next_state = approx.encode_state(make_state({1: 1, 2: 2}))
    mask = np.ones(approx.N_ACTIONS, dtype=bool)

    # give the next state a large value so bootstrapping would be visible
    bias = [0.0] * approx.N_ACTIONS
    bias[0] = 5.0
    flat_bias(agent, bias)
    q_next = agent.q_values(next_state, target=True)[0]
    assert q_next.max() > 4.0

    done_agent = approx.ApproxAgent(seed=2, batch_size=8, gamma=1.0)
    flat_bias(done_agent, bias)
    for _ in range(8):
        done_agent.remember(
            approx.Transition(state, 0, 1.0, next_state, True, mask)
        )
    live_agent = approx.ApproxAgent(seed=2, batch_size=8, gamma=1.0)
    flat_bias(live_agent, bias)
    for _ in range(8):
        live_agent.remember(
            approx.Transition(state, 0, 1.0, next_state, False, mask)
        )

    budget = approx.Budget()
    for _ in range(4):
        done_agent.remember(approx.Transition(state, 0, 1.0, next_state, True, mask))
    for _ in range(4):
        live_agent.remember(approx.Transition(state, 0, 1.0, next_state, False, mask))
    done_agent.maybe_update(budget)
    live_agent.maybe_update(approx.Budget())

    moved_done = abs(done_agent.q_values(state)[0][0] - 0.0)
    moved_live = abs(live_agent.q_values(state)[0][0] - 0.0)
    assert moved_done > 0.0
    assert moved_live > moved_done


def test_only_the_executed_action_receives_a_target() -> None:
    agent = approx.ApproxAgent(seed=3, batch_size=4)
    state = approx.encode_state(make_state({1: 3}))
    next_state = state
    mask = np.ones(approx.N_ACTIONS, dtype=bool)
    batch = [approx.Transition(state, 7, 1.0, next_state, True, mask) for _ in range(4)]

    states = torch.as_tensor(np.stack([t.state for t in batch]), dtype=torch.float32)
    q_all = agent.online(states)
    q_taken = q_all.gather(1, torch.as_tensor([t.action for t in batch]).unsqueeze(1)).squeeze(1)
    targets = torch.as_tensor([t.reward for t in batch], dtype=torch.float32)
    loss = torch.mean((q_taken - targets) ** 2)
    (grad,) = torch.autograd.grad(loss, q_all)
    assert grad[:, 7].abs().sum() > 0.0
    other = torch.cat([grad[:, :7], grad[:, 8:]], dim=1)
    assert torch.all(other == 0.0)


def test_target_network_receives_no_gradients() -> None:
    agent = approx.ApproxAgent(seed=4, batch_size=4)
    state = approx.encode_state(make_state({1: 2}))
    mask = np.ones(approx.N_ACTIONS, dtype=bool)
    for _ in range(4):
        agent.remember(approx.Transition(state, 1, 0.5, state, False, mask))
    agent.maybe_update(approx.Budget())
    for param in agent.target.parameters():
        assert param.requires_grad is False
        assert param.grad is None


def test_checkpoint_roundtrip_keeps_outputs_and_actions(tmp_path) -> None:
    agent = approx.ApproxAgent(seed=5)
    state = make_state({1: 3, 2: 0})
    encoded = approx.encode_state(state)
    mask = approx.action_mask(state, budget=40)
    before_q = agent.q_values(encoded)
    rng_a = np.random.default_rng(11)
    rng_b = np.random.default_rng(11)
    before_action = agent.select(encoded, mask, epsilon=0.0, rng=rng_a)

    path = tmp_path / "agent.pt"
    agent.save(path, extra={"note": "probe"})
    restored = approx.ApproxAgent.load(path)

    assert np.allclose(restored.q_values(encoded), before_q)
    assert restored.select(encoded, mask, epsilon=0.0, rng=rng_b) == before_action
    assert restored.transitions == agent.transitions


def test_one_update_changes_the_trained_output_and_keeps_parameters_finite() -> None:
    agent = approx.ApproxAgent(seed=6, batch_size=8)
    state = approx.encode_state(make_state({1: 4}))
    mask = np.ones(approx.N_ACTIONS, dtype=bool)
    for _ in range(8):
        agent.remember(approx.Transition(state, 3, -1.0, state, True, mask))
    before = agent.q_values(state)[0][3]
    budget = approx.Budget()
    assert agent.maybe_update(budget)
    after = agent.q_values(state)[0][3]
    assert abs(after - before) > 0.0
    for param in agent.online.parameters():
        assert torch.isfinite(param).all()


def test_hidden_suffix_and_label_do_not_change_the_current_action() -> None:
    agent = approx.ApproxAgent(seed=7)
    early = make_state({1: 2})
    mask = approx.action_mask(early, budget=40)
    rng = np.random.default_rng(3)
    first = agent.select(approx.encode_state(early), mask, epsilon=0.0, rng=rng)

    # a hypothetical continuation with other values in the unanswered slots
    later = make_state({1: 2, 40: 4, 55: 0})
    later_mask = approx.action_mask(early, budget=40)
    second = agent.select(approx.encode_state(early), later_mask, epsilon=0.0, rng=rng)
    assert first == second
    assert not np.array_equal(approx.encode_state(early), approx.encode_state(later))


def test_evaluation_never_updates() -> None:
    agent = approx.ApproxAgent(seed=8)
    state = approx.encode_state(make_state({1: 1}))
    mask = approx.action_mask(make_state({1: 1}), budget=40)
    before = agent.parameter_fingerprint()
    rng = np.random.default_rng(4)
    for _ in range(20):
        agent.select(state, mask, epsilon=0.0, rng=rng)
        agent.q_values(state)
    assert agent.parameter_fingerprint() == before
    assert agent.updates == 0


def test_target_sync_copies_the_online_weights_at_the_interval() -> None:
    agent = approx.ApproxAgent(seed=12, batch_size=4, sync_every=2)
    state = approx.encode_state(make_state({1: 2}))
    mask = np.ones(approx.N_ACTIONS, dtype=bool)
    for _ in range(4):
        agent.remember(approx.Transition(state, 1, -1.0, state, True, mask))
    budget = approx.Budget()
    agent.maybe_update(budget)
    assert agent.syncs == 0
    before = [p.detach().clone() for p in agent.target.parameters()]
    agent.maybe_update(budget)
    assert agent.syncs == 1
    after = list(agent.target.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    for online, target in zip(agent.online.parameters(), agent.target.parameters()):
        assert torch.equal(online.detach(), target.detach())


def test_budget_stops_further_gradient_updates() -> None:
    agent = approx.ApproxAgent(seed=9, batch_size=4)
    state = approx.encode_state(make_state({1: 0}))
    mask = np.ones(approx.N_ACTIONS, dtype=bool)
    for _ in range(4):
        agent.remember(approx.Transition(state, 2, 1.0, state, True, mask))
    budget = approx.Budget()
    budget.stop("wall")
    assert agent.maybe_update(budget) is False
    assert agent.updates == 0


def test_terminal_target_is_exactly_the_reward_even_with_an_all_false_next_mask() -> None:
    agent = approx.ApproxAgent(seed=21, batch_size=2)
    state = approx.encode_state(make_state({1: 1}))
    dead = np.zeros(approx.N_ACTIONS, dtype=bool)
    batch = [
        approx.Transition(state, approx.ID_STOP_POS, 0.0, state, True, dead),
        approx.Transition(state, approx.ID_STOP_NEG, -2.5, state, True, dead),
    ]
    targets = agent.td_targets(batch)
    assert np.isfinite(targets).all()
    assert targets == pytest.approx([0.0, -2.5])


def test_non_terminal_sample_without_a_legal_next_action_is_an_error() -> None:
    agent = approx.ApproxAgent(seed=22, batch_size=1)
    state = approx.encode_state(make_state({1: 1}))
    dead = np.zeros(approx.N_ACTIONS, dtype=bool)
    batch = [approx.Transition(state, 1, -1.0, state, False, dead)]
    with pytest.raises(approx.ApproxError):
        agent.td_targets(batch)


def test_maybe_update_rechecks_the_budget_instead_of_only_reading_the_flag() -> None:
    agent = approx.ApproxAgent(seed=23, batch_size=4)
    state = approx.encode_state(make_state({1: 0}))
    mask = np.ones(approx.N_ACTIONS, dtype=bool)
    for _ in range(4):
        agent.remember(approx.Transition(state, 2, 1.0, state, True, mask))
    budget = approx.Budget(max_gradients=0)
    assert budget.stopped_by is None
    assert agent.maybe_update(budget) is False
    assert agent.updates == 0
    assert budget.stopped_by == "gradients"
