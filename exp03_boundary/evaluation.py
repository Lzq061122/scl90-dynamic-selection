"""Stopping families, finite candidate search, absolute safety endpoints and paired inference."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.stats import beta

TARGETS = {"primary": (.95, .90, .90), "screen": (.90, .90, .75), "intermediate": (.95, .90, .85),
           "strict": (.97, .95, .90), "high": (.98, .95, .95), "very_high": (.99, .97, .97)}
METRICS = ("recall", "specificity", "boundary_recall")
ALPHA = .05 / 6
BOOT = 5000

# name -> (route, predictor, acquisition, stopping family)
ARMS = {
    "legacy_conf": ("data", "legacy", "static", "symmetric"),
    "legacy_asym": ("data", "legacy", "static", "asymmetric"),
    "net_fixed": ("data", "net", "static", "fixed"),
    "net_conf": ("data", "net", "static", "symmetric"),
    "net_asym": ("data", "net", "static", "asymmetric"),
    "risk_static": ("data", "pure_risk", "static", "asymmetric"),
    "risk_one": ("data", "pure_risk", "one_step", "asymmetric"),
    "risk_q": ("data", "pure_risk", "fitted_q", "asymmetric"),
    "risk_hybrid": ("data", "pure_risk", "hybrid", "asymmetric"),
    "guard_conf": ("rule", "old_guard", "static", "symmetric"),
    "guard_asym": ("rule", "old_guard", "static", "asymmetric"),
    "mtl_asym": ("rule", "multitask", "static", "asymmetric"),
    "residual_asym": ("rule", "residual", "static", "asymmetric"),
    "rule_fixed": ("rule", "rule_risk", "static", "fixed"),
    "rule_asym": ("rule", "rule_risk", "static", "asymmetric"),
    "boundary_static": ("rule", "boundary_risk", "static", "asymmetric"),
    "boundary_hybrid": ("rule", "boundary_risk", "hybrid", "asymmetric"),
    "boundary_q": ("rule", "boundary_risk", "fitted_q", "asymmetric"),
    "certificate": ("rule", "certificate", "static", "certificate"),
    "latent_asym": ("data", "latent", "static", "asymmetric"),
    "latent_conf": ("data", "latent", "static", "symmetric"),
    "witness_exact": ("rule", "witness", "static", "certificate"),
    "tail12_fixed": ("rule", "tail12_fixed", "static", "tail12"),
    "tail12_adaptive": ("rule", "tail12_adaptive", "static", "tail12"),
    "tail20_fixed": ("rule", "tail20_fixed", "static", "tail20"),
    "tail20_adaptive": ("rule", "tail20_adaptive", "static", "tail20"),
}
REFERENCE = {"data": ("legacy_conf",), "rule": ("guard_conf", "guard_asym")}


@dataclass
class Trace:
    neg: np.ndarray
    pos: np.ndarray
    steps: np.ndarray


def first(conditions, start):
    view = conditions[:, start:]
    return np.where(view.any(1), view.argmax(1) + start, conditions.shape[1]).astype(np.uint8)


def decisions(trace, cfg):
    steps = trace.steps
    start = int(np.searchsorted(steps, cfg["first"]))
    end = int(np.where(steps == cfg["cap"])[0][0])
    n = first(trace.neg <= cfg["low"], start)
    p = first(trace.pos >= cfg["high"], start)
    return combine(trace, n, p, end, cfg["judge"])


def combine(trace, n, p, end, judge):
    stop = np.minimum(np.minimum(n, p), end)
    # At the cap the common terminal classifier takes precedence, even if there is a crossing.
    pred = np.where(stop < end, p <= n, trace.pos[:, end] >= judge)
    return pred, trace.steps[stop]


def configurations(family, steps, extra_tau=()):
    if family.startswith("tail"):
        for start, lo, hi in product([2,5,10], [0.,.003,.008,.015,.025,.04,.06,.09,.13,.18,.25],
                                     [.5,.6,.7,.78,.84,.90,.94,.965,.985,.997,1.]):
            yield start, 90, lo, hi, .5
        return
    if family == "certificate":
        yield 1, 90, 0., 1., .5
        return
    for cap in ([k for k in [5, 10, 12, 15, 20, 25, 30, 40, 60, 90] if k in steps]):
        if family == "fixed":
            for judge in np.arange(.1, .91, .05):
                yield cap, cap, -1., 2., round(judge, 5)
        elif family == "symmetric":
            thresholds = sorted({round(z, 3) for z in np.arange(.1, .901, .025)}
                               | {round(z, 3) for z in np.arange(.1, .901, .02)}
                               | {.5262945195316698} | set(extra_tau))
            for tau in thresholds:
                yield cap, cap, -1., 2., tau
            for start, tau, delta in product([2, 3, 5, 8, 10, 15, 20, 30], thresholds,
                                             [0., .02, .05, .10, .15, .20, .30, .40, .475, .50]):
                if start in steps and start <= cap:
                    yield start, cap, tau - delta, tau + delta, tau
        elif cap in (20, 40, 60, 90):
            for start, lo, hi, judge in product([2, 5, 10],
                [-.01, 0., .003, .008, .015, .025, .04, .06, .09, .13, .18, .25, .32, .4],
                [.5, .6, .7, .78, .84, .90, .94, .965, .985, .997, 1., 1.01], [.25, .4, .5, .6]):
                yield start, cap, lo, hi, judge


def config_dict(row):
    return {k: (int(row[k]) if k in ("first", "cap") else float(row[k]))
            for k in ("first", "cap", "low", "high", "judge")}


def grid(trace, family, r, extra_tau=()):
    steps = trace.steps
    @lru_cache(maxsize=None)
    def crossing(side, threshold, start):
        scores = trace.pos if side == 1 else trace.neg
        return first(scores >= threshold if side else scores <= threshold, start)
    neg, pos, near = ~r.y, r.y, r.near
    rows = []
    for start, cap, lo, hi, judge in configurations(family, steps, extra_tau):
        si, ei = steps.searchsorted([start, cap])
        pred, k = combine(trace, crossing(0, lo, si), crossing(1, hi, si), ei, judge)
        rows.append((start, cap, lo, hi, judge, int((pred & pos).sum()), int((~pred & neg).sum()),
                     int((pred & near).sum()), float(k.mean())))
    return rows


def lower_lookup(n):
    k = np.arange(1, n + 1)
    return np.r_[0., beta.ppf(ALPHA, k, n - k + 1)]


def lower_bounds(hit, n):
    return float(lower_lookup(n)[hit]) if n else np.nan


def metrics(r, pred, k):
    pos, neg, near = r.y, ~r.y, r.near
    tp, tn, hb = int((pred & pos).sum()), int((~pred & neg).sum()), int((pred & near).sum())
    out = {"n":len(k), "positive":int(pos.sum()), "negative":int(neg.sum()), "boundary":int(near.sum()),
           "tp":tp, "tn":tn, "fp":int(neg.sum())-tn, "fn":int(pos.sum())-tp, "boundary_fn":int(near.sum())-hb,
           "recall":tp/pos.sum(), "specificity":tn/neg.sum(), "boundary_recall":hb/near.sum(),
           "items":float(k.mean()), "median":float(np.median(k)), "p90":float(np.percentile(k,90)),
           "p95":float(np.percentile(k,95)), "full90":float(np.mean(k==90))}
    for key, hit, count in zip(METRICS, (tp, tn, hb), (pos.sum(), neg.sum(), near.sum())):
        out["lower_"+key] = lower_bounds(hit, count)
    return out


def select(frame, target):
    vals = frame[list(METRICS)].to_numpy()
    lbs = frame[["lower_"+key for key in METRICS]].to_numpy()
    deficit = np.maximum(0, np.asarray(target) - vals).max(1)
    certified = (lbs >= target).all(1)
    feasible = deficit == 0
    status = np.where(certified, 0, np.where(feasible, 1, 2))
    # Row order is deterministic for exact ties.
    i = np.lexsort((np.arange(len(frame)), frame["items"], deficit, status))[0]
    return frame.iloc[i], ("guarded", "point_only", "infeasible")[status[i]]


def nondominated(matrix):
    # Reduce ties and dominated points at equal cost first; then scan the accumulated envelope.
    util = matrix.copy()
    order = np.lexsort((-util[:, 3], -util[:, 2], -util[:, 1], util[:, 0]))
    keep = []
    for i in order:
        if any(np.all(util[j, 1:] >= util[i, 1:]) for j in keep):
            continue
        keep.append(i)
    # Distinct configurations with identical objectives share the same frontier status.
    keys = {tuple(util[i]) for i in keep}
    return np.array([tuple(v) in keys for v in util])


class PairedBootstrap:
    def __init__(self, r):
        self.y, self.near = r.y, r.near
        _, self.group = np.unique(r.pattern, return_inverse=True)
        G = self.group.max() + 1
        rng = np.random.default_rng(20261217)
        weights = rng.multinomial(G, np.repeat(1/G, G), size=BOOT)
        self.weights = weights.astype(np.float32)
        self.dens = [self.weights @ np.bincount(self.group, m, minlength=G).astype(np.float32)
                     for m in (np.ones(len(r.y)), r.y, ~r.y, r.near)]

    def compare(self, a, b):
        pa, ka = a
        pb, kb = b
        d = pa.astype(int) - pb.astype(int)
        cols = [ka-kb, d*self.y, -d*(~self.y), d*self.near]
        group_sums = np.column_stack([np.bincount(self.group, v) for v in cols]).astype(np.float32)
        draws = (self.weights @ group_sums) / np.column_stack(self.dens)
        pts = group_sums.sum(axis=0) / [len(d), self.y.sum(), (~self.y).sum(), self.near.sum()]
        return [{"metric": key, "difference":float(pts[j]),
                 "low95":float(np.quantile(draws[:, j], .025)), "high95":float(np.quantile(draws[:, j], .975))}
                for j, key in enumerate(("items", *METRICS))]

