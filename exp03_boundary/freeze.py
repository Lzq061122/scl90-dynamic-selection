"""Choose all candidate workpoints on historical val and seal the two primary comparisons."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cohort import HERE, OLD_WORK, OUT, PRIVATE, cohort_summary, load_roles, sha, write_json
from evaluation import ARMS, METRICS, REFERENCE, TARGETS, config_dict, grid, lower_lookup, select
from replay import action_diagnostics, dense_baseline, fixed_diagnostics, trajectories
from selection import train_selectors


def identity():
    return {p.name: sha(p) for p in sorted(HERE.glob("*.py")) if p.name in {
        "cohort.py","models.py","selection.py","train.py","evaluation.py","freeze.py","replay.py","confirm.py",
        "extend.py","extension.py"}}


def main():
    rows = load_roles(["value", "risk", "val"])
    val = rows["val"]
    if len(np.unique(val.pattern)) != len(val.y):
        raise ValueError("exact pattern-wise binomial acceptance requires singleton evaluation patterns")
    orders, models, risk = joblib.load(PRIVATE / "model.joblib")
    sel = train_selectors(rows["value"], orders, models[1][0])
    joblib.dump(sel, PRIVATE / "selectors.joblib", compress=1)
    print("Replaying selection split", flush=True)
    traces, actions = trajectories(val, orders, models, risk, sel)
    fi, thresholds = fixed_diagnostics(val, traces)
    pd.DataFrame(fi).to_csv(OUT / "fixed_val.csv", index=False)
    pd.DataFrame(action_diagnostics(val, orders, models[1][0], actions)).to_csv(OUT / "actions_val.csv", index=False)
    cols = ["first","cap","low","high","judge","tp","tn","near_tp","items"]
    denom = (val.y.sum(), (~val.y).sum(), val.near.sum())
    lookups = [lower_lookup(n) for n in denom]
    # Reconstruct every historical specificity-quantile candidate on its original calibration pool.
    from exp02.evaluate import threshold_for_specificity
    old_cal_x = np.vstack([rows[s].x for s in ("value","risk")])
    old_cal_y = np.concatenate([rows[s].y for s in ("value","risk")])
    old_scores = dense_baseline(old_cal_x, orders[0], models[0])[0]
    old_tau = {threshold_for_specificity(old_cal_y,old_scores[:,k-1],round(s,2))["threshold"]
               for k in (5,10,15,20,30,40,60,90) for s in np.arange(.85,.991,.01)}
    points, score_grid = [], []
    for arm, (route, model, policy, family) in ARMS.items():
        # All symmetric arms also get score-adapted thresholds on selection data.
        tr = traces[model,policy]
        tau = set()
        if family == "symmetric":
            if arm in ("legacy_conf","guard_conf"):
                tau.update(old_tau)
            for k in (5,10,15,20,30,40,60,90):
                if k in tr.steps:
                    v = tr.pos[:,tr.steps.searchsorted(k)]
                    tau.update(threshold_for_specificity(val.y,v,s)["threshold"] for s in (.85,.9,.95,.99))
            tau = {v for v in tau if 0. <= v <= 1.}
        frame = pd.DataFrame(grid(tr, family, val, tau), columns=cols)
        frame["arm"] = arm
        frame["route"] = route
        for met, col, n, lookup in zip(METRICS, ["tp","tn","near_tp"], denom, lookups):
            frame[met] = frame[col] / n
            frame["lower_"+met] = lookup[frame[col].to_numpy()]
        for target, limits in TARGETS.items():
            row, status = select(frame, limits)
            points.append(dict(arm=arm, route=route, target=target, val_status=status, **config_dict(row),
                **{k:float(row[k]) for k in ("items", *METRICS, *["lower_"+m for m in METRICS])}))
        score_grid.append(frame)
        print(arm, len(frame), flush=True)
    all_cells = pd.concat(score_grid, ignore_index=True)
    all_cells.to_csv(OUT / "development_grid.csv.gz", index=False, float_format="%.12g",
                     compression={"method":"gzip","mtime":0,"compresslevel":3})
    points = pd.DataFrame(points)
    points.to_csv(OUT / "frozen_workpoints.csv", index=False)
    winners, comparators = {}, {}
    for target, limits in TARGETS.items():
        for route, refs in REFERENCE.items():
            subset = points[(points.route == route) & (points.target == target)].sort_values("arm")
            for dest, options in ((winners, subset), (comparators, subset[subset.arm.isin(refs)])):
                row, _ = select(options, limits)
                dest[f"{route}/{target}"] = row.arm
    old = json.loads(OLD_WORK.read_text(encoding="utf-8-sig"))["workpoints"]["static_greedy|r0.95|s0.90"]["config"]
    write_json(OUT / "lock.json", {"roles_seen_for_selection":["fit","value","risk","val"],
       "test_used_for_selection":False, "test_permission":"frozen workpoints only","protocol":sha(HERE / "PROTOCOL.md"),
       "code":identity(), "model":sha(PRIVATE / "model.joblib"), "selector":sha(PRIVATE / "selectors.joblib"),
       "extension":sha(PRIVATE / "extension.joblib"), "iteration_note":sha(HERE/"ITERATION.md"),
       "workpoints":sha(OUT / "frozen_workpoints.csv"), "training":sha(OUT / "training.json"),
       "val_cohort":cohort_summary({"val":val})[0], "limits":TARGETS, "winners":winners, "comparators":comparators,
       "fixed_thresholds":thresholds, "legacy_old":{"first":old["k_min"],"cap":old["k_max"],
        "low":old["tau_judge"]-old["delta"],"high":old["tau_judge"]+old["delta"],"judge":old["tau_judge"]}})
    print("Frozen", winners, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

