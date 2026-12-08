"""Binary-only prefix model, auxiliary supervision, conditional rule residuals and error risk."""
from __future__ import annotations

from collections import namedtuple

import numpy as np
from scipy.special import expit, ndtr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

from cohort import CUT, LEVELS, MAPPING, SEED, certified, components, expose

Snapshot = namedtuple("Snapshot", "old net multi residual rule_features pure_features cert_pos cert_neg")


def net_input(values, items):
    n, k = values.shape
    z = np.zeros((n, 183), np.float32)
    if items.ndim == 1:
        z[:, items] = values
        z[:, 90 + items] = 1
    else:
        rows = np.arange(n)[:, None]
        z[rows, items] = values
        z[rows, 90 + items] = 1
    z[:, -3] = values.mean(1)
    z[:, -2] = (values > 0).mean(1)
    z[:, -1] = k / 90
    return z


def alternate(fit, prefix, depth, high, base):
    """Rank conditional residual correlations; keep complementarity after each addition."""
    items = list(prefix)
    x = fit.x.astype(float)
    mean = x[:, prefix].mean(1)
    pivot = np.quantile(mean, .60 if high else .35)
    weight = .12 + .88 * ((mean >= pivot) if high else (mean <= pivot))
    weight /= weight.sum()
    xc = x - weight @ x
    yc = fit.y - weight @ fit.y
    cov = xc.T @ (xc * weight[:, None])
    cov_y = xc.T @ (yc * weight)
    order_rank = np.argsort(base)
    for _ in range(depth):
        cur = np.array(items)
        sub = cov[np.ix_(cur, cur)] + np.eye(len(cur)) * .025
        adjustment = np.linalg.solve(sub, cov[cur])
        var = np.maximum(.015, np.diag(cov) - (cov[:, cur] * adjustment.T).sum(1))
        score = np.abs(cov_y - cov_y[cur] @ adjustment) / np.sqrt(var)
        score -= order_rank * 1e-8
        score[cur] = -np.inf
        items.append(int(score.argmax()))
    return items


def paths(fit, base):
    def expand(prefix, end, action):
        if action == 0:
            return (list(prefix) + [j for j in base if j not in prefix])[:end]
        return alternate(fit, prefix, end - len(prefix), high=(action == 2), base=base)
    orders = []
    for a in range(3):
        first = expand(list(base[:5]), 12, a)
        for b in range(3):
            second = expand(first, 20, b)
            orders.append(second + [j for j in base if j not in second])
    orders = np.array(orders, dtype=int)
    assert np.all(np.sort(orders, axis=1) == np.arange(90)) and np.array_equal(orders[0], base)
    return orders


def fit_networks(fit, orders):
    """Same draw, batches, architecture and training budget for both supervision ablations."""
    rng = np.random.default_rng(SEED)
    kwargs = dict(hidden_layer_sizes=(72, 36), activation="relu", batch_size=192,
                  alpha=.018, learning_rate_init=.0016, shuffle=False, random_state=SEED)
    binary = MLPClassifier(**kwargs)
    multi = MLPClassifier(**kwargs)
    # Short prefixes and the full form recur on each epoch; paths are independent of outcomes.
    heads = np.column_stack([fit.y, fit.cond[:, :2], fit.cond[:, 2:].any(1), fit.near, fit.cond[:, 2:]])
    for epoch in range(42):
        rows = rng.permutation(np.tile(np.arange(len(fit.y)), 2))
        krow = rng.choice(LEVELS, size=len(rows))
        path = rng.integers(len(orders), size=len(rows))
        batch = np.empty((len(rows), 183), np.float32)
        for k in LEVELS:
            where = np.where(krow == k)[0]
            if len(where):
                items = orders[path[where], :k]
                values = fit.x[rows[where, None], items]
                batch[where] = net_input(values, items)
        binary.partial_fit(batch, fit.y[rows], classes=[False, True] if epoch == 0 else None)
        multi.partial_fit(batch, heads[rows], classes=np.arange(heads.shape[1]) if epoch == 0 else None)
    return binary, multi


def basis(v):
    return np.column_stack((v, v > 0, v.mean(1), (v > 0).mean(1))).astype(np.float64)


class ResidualBank:
    """Predict each *unseen* condition sum using a ridge model, with binned residual scale."""
    def __init__(self, fit, orders):
        self.models = {}
        totals = components(fit.x, np.arange(90))[0]
        for order in orders:
            for k in LEVELS:
                items = order[:k]
                key = tuple(items)
                if key in self.models or k == 90:
                    continue
                v = expose(fit.x, order, k)
                lower, _, _ = components(v, items)
                target = totals - lower
                feat = basis(v)
                mu, avg = feat.mean(0), target.mean(0)
                A = feat - mu
                coef = np.linalg.solve(A.T @ A + 18 * np.eye(A.shape[1]), A.T @ (target - avg))
                bias = avg - mu @ coef
                exp = feat @ coef + bias
                err = target - exp
                # Conditional residual scale varies strongly with the observed score.
                edges = np.quantile(v.mean(1), [.2, .4, .6, .8])
                bins = np.searchsorted(edges, v.mean(1), side="right")
                sq = np.array([(np.square(err[bins == b]).sum(0) + 30 * np.square(err).mean(0))
                               / ((bins == b).sum() + 30) for b in range(5)])
                self.models[key] = (coef, bias, edges, np.sqrt(np.maximum(sq, .06)))

    def predict(self, values, items, lower, upper):
        if len(items) == 90:
            return (lower >= CUT).astype(float)
        coef, bias, edges, scales = self.models[tuple(items)]
        residual = basis(values) @ coef + bias
        sig = scales[np.searchsorted(edges, values.mean(1), side="right")]
        prob = ndtr((lower + residual - CUT + .5) / sig)
        prob[lower >= CUT] = 1
        prob[upper < CUT] = 0
        return prob


def snapshot(values, items, models):
    """All predictions consume a prefix array; there is no access to the unasked tail."""
    old, networks, bank = models
    n, k = values.shape
    features = net_input(values, items)
    net = networks[0].predict_proba(features)[:, 1]
    heads = networks[1].predict_proba(features)
    W, bias = old
    legacy = expit(bias + (W[items[None, :], values.astype(int) + 1] - W[items, 0]).sum(1))
    lower, upper, _ = components(values, items)
    pos, neg = certified(lower, upper)
    prob = bank.predict(values, items, lower, upper)
    # Independence is only an approximation; the risk learner can use each marginal separately.
    union = 1 - np.prod(1 - prob, axis=1)
    top = np.sort(prob, axis=1)[:, -3:]
    stats = np.column_stack([np.full(n, k / 90), values.mean(1), (values > 0).mean(1),
                             values.max(1), values.std(1)])
    pure = np.column_stack([net, legacy, stats])
    rule = np.column_stack([union, top, prob, heads, pure])
    return Snapshot(legacy, net, heads[:, 0], union, rule, pure, pos, neg)


def train_risk(risk, orders, models):
    """Disjoint risk rows, one independently drawn path per record and checkpoint."""
    feat_p, feat_r, yy, bb = [], [], [], []
    rng = np.random.default_rng(SEED + 29)
    for k in LEVELS:
        which = rng.integers(len(orders), size=len(risk.y))
        for j, order in enumerate(orders):
            ids = np.where(which == j)[0]
            s = snapshot(expose(risk.x[ids], order, k), order[:k], models)
            feat_p.append(s.pure_features)
            feat_r.append(s.rule_features)
            yy.append(risk.y[ids])
            bb.append(risk.near[ids])
    P, R = np.vstack(feat_p), np.vstack(feat_r)
    y, b = np.concatenate(yy), np.concatenate(bb)
    def learn(X, target):
        return HistGradientBoostingClassifier(max_iter=85, learning_rate=.055, max_leaf_nodes=9,
             min_samples_leaf=75, l2_regularization=5, early_stopping=False, random_state=SEED).fit(X, target)
    return learn(P, y), learn(R, y), learn(R, b)


def make_scores(s, risk):
    p = .55 * s.net + .45 * risk[0].predict_proba(s.pure_features)[:, 1]
    rule_p = risk[1].predict_proba(s.rule_features)[:, 1]
    boundary = risk[2].predict_proba(s.rule_features)[:, 1]
    def guard(v):
        return np.where(s.cert_pos, 1., np.where(s.cert_neg, 0., v))
    # For each method the first score governs negative stops and the second positive stops.
    return {"legacy": (s.old, s.old), "net": (s.net, s.net), "pure_risk": (p, p),
            "multitask": (s.multi, s.multi), "residual": (guard(s.residual), guard(s.residual)),
            "old_guard": (guard(s.old), guard(s.old)), "rule_risk": (guard(rule_p), guard(rule_p)),
            "boundary_risk": (guard(np.minimum(1, rule_p + .75 * boundary)), guard(rule_p)),
            "certificate": (np.where(s.cert_neg, 0., 1.), np.where(s.cert_pos, 1., 0.))}

