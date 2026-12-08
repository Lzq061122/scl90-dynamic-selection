"""Offline two-decision acquisition with full-information counterfactual training trajectories."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from cohort import expose
from models import net_input

ACQUISITION = ("static", "one_step", "fitted_q", "hybrid")
BIAS = .025  # loss units of evidence required for a change from the static action


def decision_features(v, p):
    return np.column_stack([p, p * p, v.mean(1), v.std(1), v.max(1),
                            (v > 0).mean(1), v, (v > 0), v * p[:, None]])


def prefix_p(net, x, order, k):
    return net.predict_proba(net_input(expose(x, order, k), order[:k]))[:, 1]


def realized_loss(y, p):
    # One question costs .002; false-negative and false-positive costs are 3 and 1.
    decision = p >= .25
    return 3. * (y & ~decision) + (~y & decision).astype(float)


def learner(features, losses, ids):
    # Contrast with action 0 removes the common difficulty of the current record.
    return Ridge(alpha=22).fit(features[ids], (losses - losses[:, :1])[ids])


def choose(model, feat, bias=0.):
    values = model.predict(feat)
    values[:, 1:] += bias
    return np.argmin(values, axis=1)


def train_selectors(rows, orders, net):
    features0 = decision_features(expose(rows.x, orders[0], 5), prefix_p(net, rows.x, orders[0], 5))
    all_ids = np.arange(len(rows.y))
    splits = list(GroupKFold(3).split(all_ids, groups=rows.pattern))
    arms = {"one_step": [], "fitted_q": []}
    cost1 = np.empty((len(all_ids), 3))
    costq = np.empty_like(cost1)
    for a in range(3):
        order = orders[a * 3]
        p12 = prefix_p(net, rows.x, order, 12)
        feat = decision_features(expose(rows.x, order, 12), p12)
        p13 = np.column_stack([prefix_p(net, rows.x, o, 13) for o in orders[a * 3:a * 3 + 3]])
        p20 = np.column_stack([prefix_p(net, rows.x, o, 20) for o in orders[a * 3:a * 3 + 3]])
        one = (p13 - rows.y[:, None]) ** 2
        terminal = realized_loss(rows.y[:, None], p20) + .002 * 8
        arms["one_step"].append(learner(feat, one, all_ids))
        arms["fitted_q"].append(learner(feat, terminal, all_ids))
        # Backwards fitted policy evaluation with out-of-fold next actions on observed outcomes.
        continuation = np.empty(len(all_ids))
        for tr, va in splits:
            next_act = choose(learner(feat, terminal, tr), feat[va])
            continuation[va] = terminal[va, next_act]
        bridge_stop = (p12 <= .04) | (p12 >= .96)
        costq[:, a] = .002 * 7 + np.where(bridge_stop, realized_loss(rows.y, p12), continuation)
        cost1[:, a] = (prefix_p(net, rows.x, order, 6) - rows.y) ** 2
    for name, target in (("one_step", cost1), ("fitted_q", costq)):
        arms[name] = [learner(features0, target, all_ids)] + arms[name]
    return arms


def assign(policy_name, x, orders, net, arms):
    """The first decision receives five answers; the second receives twelve on its own path."""
    if policy_name == "static":
        return np.zeros(len(x), dtype=int)
    rule = arms["fitted_q" if policy_name == "hybrid" else policy_name]
    bias = BIAS if policy_name == "hybrid" else 0.
    o = orders[0]
    a = choose(rule[0], decision_features(expose(x, o, 5), prefix_p(net, x, o, 5)), bias)
    branch = a * 3
    for j in range(3):
        idx = np.where(a == j)[0]
        if not len(idx):
            continue
        o = orders[3 * j]
        v = expose(x[idx], o, 12)
        p = net.predict_proba(net_input(v, o[:12]))[:, 1]
        branch[idx] += choose(rule[1 + j], decision_features(v, p), bias)
    return branch

