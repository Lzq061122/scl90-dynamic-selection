"""Causal branch replay, component and selection diagnostics."""
from __future__ import annotations

import joblib
import numpy as np
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from cohort import CUT, LEVELS, MAPPING, MAXIMA, PRIVATE, expose
from extension import certificate_finish, surface_scores
from evaluation import ARMS, Trace
from models import make_scores, snapshot
from selection import ACQUISITION, assign, prefix_p, realized_loss


def dense_baseline(x, order, old):
    """Exact historical probability and deterministic certificates after each single answer."""
    v = x[:, order].astype(int)
    W, bias = old
    pp = expit(bias + (W[order, v + 1] - W[order, 0]).cumsum(1))
    n = len(x)
    yes, no = np.zeros((n,90), bool), np.zeros((n,90), bool)
    lo = np.zeros((n,len(CUT)), np.float32)
    remaining = MAPPING.sum(0).copy()
    for t, q in enumerate(order):
        incr = v[:, t, None] * MAPPING[q]
        incr[:, 1] = v[:, t] > 0
        lo += incr
        remaining -= MAPPING[q]
        yes[:, t] = (lo >= CUT).any(1)
        no[:, t] = ((lo + remaining * MAXIMA) < CUT).all(1)
    guard = np.where(yes, 2., np.where(no, -1., pp))
    return pp, guard, yes, no


def trajectories(r, orders, models, risks, selectors):
    net = models[1][0]
    all_traces, actions = {}, {}
    for policy in ACQUISITION:
        branch = assign(policy, r.x, orders, net, selectors)
        actions[policy] = branch
        names = sorted({v[1] for v in ARMS.values() if v[2] == policy and
                        v[1] not in ("latent","witness") and not v[1].startswith("tail")})
        # Evaluate only the classifier on the branch reachable from each observed history.
        for name in names:
            shape = (len(r.y), len(LEVELS))
            all_traces[name, policy] = Trace(np.empty(shape), np.empty(shape), LEVELS)
        for j in np.unique(branch):
            ids = np.where(branch == j)[0]
            order = orders[j]
            for col, k in enumerate(LEVELS):
                s = snapshot(expose(r.x[ids], order, k), order[:k], models)
                scores = make_scores(s, risks)
                for name in names:
                    neg, pos = scores[name]
                    if name in ("residual", "old_guard", "rule_risk", "boundary_risk"):
                        neg = np.where(s.cert_pos, 2., np.where(s.cert_neg, -1., neg))
                        pos = np.where(s.cert_pos, 2., np.where(s.cert_neg, -1., pos))
                    trace = all_traces[name, policy]
                    trace.neg[ids, col] = neg
                    trace.pos[ids, col] = pos
    pp, guard, cp, cn = dense_baseline(r.x, orders[0], models[0])
    steps = np.arange(1, 91)
    for name, low, hi in (("legacy", pp, pp), ("old_guard", guard, guard),
                          ("certificate", np.where(cn,0.,1.), cp.astype(float))):
        all_traces[name, "static"] = Trace(low, hi, steps)
    surface, recal, router = joblib.load(PRIVATE / "extension.joblib")
    lp = surface_scores(r.x, surface, recal, orders[0], all_traces["net","static"].pos)
    all_traces["latent","static"] = Trace(lp,lp,LEVELS)
    gate = all_traces["rule_risk","static"]
    for switch, adaptive, name in [(0,True,"witness"),(12,False,"tail12_fixed"),
            (12,True,"tail12_adaptive"),(20,False,"tail20_fixed"),(20,True,"tail20_adaptive")]:
        decision, time = certificate_finish(r.x,orders[0],router,switch,adaptive)
        low, hi = np.ones_like(pp), np.zeros_like(pp)
        for i,k in enumerate(LEVELS):
            if k <= switch:
                low[:,k-1], hi[:,k-1] = gate.neg[:,i], gate.pos[:,i]
        resolved = steps[None,:] >= time[:,None]
        proof = np.where(decision[:,None],2.,-1.)
        all_traces[name,"static"] = Trace(np.where(resolved,proof,low),
                                           np.where(resolved,proof,hi),steps)
    return all_traces, actions


def fixed_diagnostics(r, traces, tau=None):
    out, thresholds = [], {}
    for (name, policy), tr in traces.items():
        if name in ("certificate","witness") or name.startswith("tail"):
            continue
        for k in (5, 10, 12, 16, 20, 30, 40, 60, 90):
            t = tr.steps.searchsorted(k)
            if tr.steps[t] != k:
                continue
            p = np.clip(tr.pos[:, t], 0, 1)
            key = f"{name}/{policy}/{k}"
            if tau is None:
                # Lowest strict threshold giving >=90% specificity under >=, accounting for ties.
                cut = np.sort(p[~r.y])[int(np.ceil(.90 * (~r.y).sum())) - 1]
                cut = np.nextafter(cut, np.inf)
            else:
                cut = tau[key]
            thresholds[key] = float(cut)
            pred = p >= cut
            out.append(dict(predictor=name, selection=policy, k=k, tau=cut, auc=roc_auc_score(r.y,p),
                       brier=brier_score_loss(r.y,p), logloss=log_loss(r.y,np.clip(p,1e-8,1-1e-8)),
                       recall=pred[r.y].mean(), specificity=(~pred[~r.y]).mean(),
                       boundary_recall=pred[r.near].mean(), positives=int(r.y.sum()),
                       boundary_n=int(r.near.sum()), split=r.role))
    return out, thresholds


def action_diagnostics(r, orders, net, actions):
    p = np.column_stack([prefix_p(net, r.x, o, 20) for o in orders])
    costs = realized_loss(r.y[:, None], p)
    out = []
    for name, path in actions.items():
        ix = np.arange(len(path))
        chosen = costs[ix, path]
        out.append(dict(split=r.role, selection=name, n=len(path), first_switch=np.mean(path//3 != 0),
             second_switch=np.mean(path%3 != 0), actual_first_question_switch=np.mean(orders[path,5]!=orders[0,5]),
             any_path_switch=np.mean(path != 0), distinct_paths=len(np.unique(path)),
             fixed20_realized_cost=chosen.mean(), cost_minus_static=(chosen-costs[:,0]).mean(),
             fraction_helped_vs_static=np.mean(chosen<costs[:,0]), fraction_harmed_vs_static=np.mean(chosen>costs[:,0]),
             hindsight_min_cost=costs.min(1).mean(), gap_to_hindsight=(chosen-costs.min(1)).mean()))
    return out

