"""Evaluate the complete, preselected policy set in a single holdout pass. No tuning here."""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cohort import HERE, OUT, PRIVATE, cohort_summary, load_roles, sha, write_json
from evaluation import ARMS, METRICS, TARGETS, PairedBootstrap, config_dict, decisions, metrics, nondominated
from freeze import identity
from replay import action_diagnostics, fixed_diagnostics, trajectories


def check_lock(lock):
    for key, path in [("workpoints",OUT/"frozen_workpoints.csv"),("training",OUT/"training.json"),
                      ("model",PRIVATE/"model.joblib"),("selector",PRIVATE/"selectors.joblib"),
                      ("protocol",HERE/"PROTOCOL.md"),("iteration_note",HERE/"ITERATION.md"),
                      ("extension",PRIVATE/"extension.joblib")]:
        if sha(path) != lock[key]:
            raise ValueError(f"frozen content changed: {key}")
    if identity() != lock["code"]:
        raise ValueError("frozen source digest changed")


def groups(r, pred, k, arm):
    masks = {"all":np.ones(len(k),bool),"positive":r.y,"negative":~r.y,"boundary":r.near,
             "other_positive":r.y & ~r.near, "all_positive_d4":r.y & (r.distance<=4),
             "all_positive_d1":r.y & (r.distance<=1)}
    masks.update({f"G{g}":r.group==g for g in range(8)})
    masks.update({f"gender_code_{g}":r.gender==g for g in sorted(set(r.gender))})
    result = []
    for label, mask in masks.items():
        m, y, b = int(mask.sum()), r.y & mask, r.near & mask
        neg = ~r.y & mask
        result.append(dict(arm=arm, subgroup=label, n=m, positive=int(y.sum()), negative=int(neg.sum()),
             boundary=int(b.sum()), fn=int((~pred & y).sum()), fp=int((pred & neg).sum()),
             boundary_fn=int((~pred & b).sum()), recall=pred[y].mean() if y.sum()>=80 else None,
             specificity=(~pred[neg]).mean() if neg.sum()>=80 else None,
             boundary_recall=pred[b].mean() if b.sum()>=80 else None, mean_items=k[mask].mean() if m>=80 else None,
             p90_items=np.percentile(k[mask],90) if m>=80 else None))
    return result


def calibration(r, traces):
    result = []
    for name in ["legacy","net","pure_risk","multitask","rule_risk"]:
        trace = traces[name,"static"]
        for k in (5,12,20,40):
            score = np.clip(trace.pos[:, trace.steps.searchsorted(k)], 0, 1)
            for positive in [False,True]:
                chosen = (score>=.5) == positive
                error = (1-score) if positive else score
                for lo, hi in [(0,.02),(.02,.05),(.05,.10),(.10,.25),(.25,.50001)]:
                    sub = chosen & (error>=lo) & (error<hi)
                    if sub.any():
                        result.append(dict(predictor=name, k=k, positive_decision=positive,
                            error_min=lo, error_max=hi, n=int(sub.sum()), predicted_error=error[sub].mean(),
                            errors=int((r.y[sub]!=positive).sum()), observed_error=(r.y[sub]!=positive).mean()))
    return result


def main():
    lock = json.loads((OUT / "lock.json").read_text(encoding="utf-8"))
    check_lock(lock)
    r = load_roles(["test"])["test"]
    if len(np.unique(r.pattern)) != len(r.y):
        raise ValueError("test form clusters not singleton; exact binomial inference unsupported")
    orders, models, risk = joblib.load(PRIVATE / "model.joblib")
    sel = joblib.load(PRIVATE / "selectors.joblib")
    traces, actions = trajectories(r, orders, models, risk, sel)
    fixed, _ = fixed_diagnostics(r, traces, lock["fixed_thresholds"])
    pd.DataFrame(fixed).to_csv(OUT/"fixed_test.csv",index=False)
    pd.DataFrame(action_diagnostics(r,orders,models[1][0],actions)).to_csv(OUT/"actions_test.csv",index=False)
    pd.DataFrame(calibration(r,traces)).to_csv(OUT/"risk_calibration_test.csv",index=False)
    points = pd.read_csv(OUT/"frozen_workpoints.csv",float_precision="round_trip")
    recs, g, hist, chosen = [], [], [], {}
    for row in points.to_dict("records"):
        name, route, target = row["arm"], row["route"], row["target"]
        _, model, policy, _ = ARMS[name]
        pred, k = decisions(traces[model,policy], config_dict(row))
        chosen[name,target] = (pred,k)
        rec = metrics(r,pred,k)
        limits = TARGETS[target]
        recs.append(dict(arm=name,route=route,target=target,val_status=row["val_status"],
                     frozen_winner=(name==lock["winners"][f"{route}/{target}"]),
                     frozen_reference=(name==lock["comparators"][f"{route}/{target}"]),
                     point_pass=all(rec[m]>=v for m,v in zip(METRICS,limits)),
                     guarded_pass=all(rec["lower_"+m]>=v for m,v in zip(METRICS,limits)), **rec))
        if target=="primary":
            g.extend(groups(r,pred,k,name))
            for j, n in zip(*np.unique(k,return_counts=True)):
                hist.append(dict(arm=name,items=j,records=n,share=n/len(k)))
    old = decisions(traces["legacy","static"],lock["legacy_old"])
    old_m = metrics(r,*old)
    write_json(OUT/"legacy_test.json",old_m)
    g.extend(groups(r,*old,"historical_20_30"))
    pd.DataFrame(g).to_csv(OUT/"subgroups_test.csv",index=False)
    pd.DataFrame(hist).to_csv(OUT/"stop_distribution_test.csv",index=False)
    results = pd.DataFrame(recs)
    results.to_csv(OUT/"workpoints_test.csv",index=False)
    frontier = []
    for route, f in results.groupby("route"):
        mask = nondominated(f[["items",*METRICS]].to_numpy())
        frontier.append(f.loc[mask].copy())
    pd.concat(frontier).drop_duplicates(subset=["arm","items",*METRICS]).to_csv(OUT/"frontier_test.csv",index=False)
    bs = PairedBootstrap(r)
    pairs = []
    def contrast(target, a, b, label, expr_a=None, expr_b=None):
        aa = chosen[a,target] if expr_a is None else expr_a
        bb = chosen[b,target] if expr_b is None else expr_b
        for diff in bs.compare(aa,bb):
            pairs.append(dict(target=target,arm=a,reference=b,comparison=label,**diff))
    for key, a in lock["winners"].items():
        route,target = key.split("/")
        contrast(target,a,lock["comparators"][key],"frozen_route_reference")
        if target=="primary":
            contrast(target,a,"historical_20_30","historical_context",expr_b=old)
    for a,b in [("legacy_asym","legacy_conf"),("net_conf","legacy_conf"),("net_asym","net_fixed"),
                ("net_asym","net_conf"),("risk_static","net_asym"),("risk_one","risk_static"),
                ("risk_q","risk_static"),("risk_hybrid","risk_static"),("mtl_asym","net_asym"),
                ("guard_asym","legacy_asym"),("rule_asym","residual_asym"),("boundary_static","rule_asym"),
                ("boundary_hybrid","boundary_static"),("boundary_q","boundary_static"),
                ("boundary_static","guard_asym"),("boundary_static","certificate"),
                ("latent_asym","net_asym"),("latent_conf","net_conf"),
                ("witness_exact","certificate"),("tail12_adaptive","tail12_fixed"),
                ("tail20_adaptive","tail20_fixed")]:
        contrast("primary",a,b,"separately_tuned_ablation")
    for model, a, b in [("pure_risk","risk_one","risk_static"),("pure_risk","risk_q","risk_static"),
                        ("pure_risk","risk_hybrid","risk_static"),("boundary_risk","boundary_q","boundary_static"),
                        ("boundary_risk","boundary_hybrid","boundary_static")]:
        cfg = config_dict(points[(points.arm==b)&(points.target=="primary")].iloc[0])
        aa = decisions(traces[model,ARMS[a][2]],cfg)
        contrast("primary",a,b,"identical_stop_thresholds",expr_a=aa)
    for length in (12,20):
        a,b = f"tail{length}_adaptive",f"tail{length}_fixed"
        cfg = config_dict(points[(points.arm==b)&(points.target=="primary")].iloc[0])
        aa = decisions(traces[a,"static"],cfg)
        contrast("primary",a,b,"identical_stop_thresholds",expr_a=aa)
    pd.DataFrame(pairs).to_csv(OUT/"paired_test.csv",index=False)
    write_json(OUT/"confirmation.json",{"lock_sha256":sha(OUT/"lock.json"),"cohort":cohort_summary({"test":r})[0],
               "paired_draws":5000,"familywise_endpoints":6,"outcome_scope":"full R0 agreement",
               "score_scope":"answered prefix","n_frozen_arm_targets":len(recs)})
    print(results[(results.target=="primary") & (results.frozen_winner|results.frozen_reference)]
          [["arm","route","items",*METRICS,"point_pass","guarded_pass"]].to_string(index=False), flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

