"""Run the locked internal audit and emit only aggregate results."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from common import HERE, PRIOR, RESULTS, MODELS, STEPS, TARGETS, METRICS, data, metrics, sha, write_json, cohort_summary, save_table
from acquisition import collect, probabilities
from certificate import exact_static, certificate_finish
from develop import base_arm
from evaluation import PairedBootstrap
from gates import replay
from mechanism import interpret
from structure import Surface


def frontier(frame):
    frame = frame.copy()
    frame["frontier"] = False
    for _,group in frame.groupby(frame.arm.str.startswith("rule")):
        obj = group[["items",*METRICS]].to_numpy()
        unique, inv = np.unique(obj,axis=0,return_inverse=True)
        order = np.lexsort((-unique[:,3],-unique[:,2],-unique[:,1],unique[:,0]))
        active = np.empty((0,3))
        keep = np.zeros(len(unique),bool)
        for i in order:
            v = unique[i,1:]
            if np.any((active>=v).all(1)):
                continue
            keep[i] = True
            active = np.vstack((active[~(active<=v).all(1)],v))
        frame.loc[group.index,"frontier"] = keep[inv]
    return frame


def actions_summary(arm, trace, x):
    path = trace[4]
    mean = np.take_along_axis(x,path[:,:4],axis=1).mean(1)
    rows = []
    for k in (5,10,20,32):
        for label,mask in (("all",np.ones(len(x),bool)),("zero",mean==0),("low",(mean>0)&(mean<1)),("high",mean>=1)):
            counts = np.bincount(path[mask,k-1],minlength=90)
            top = np.argsort(-counts,kind="stable")[:3]
            shares = counts[counts>0]/max(1,counts.sum())
            rows.append(dict(arm=arm,step=k,prefix4_group=label,n=int(mask.sum()),distinct_items=int((counts>0).sum()),
                          entropy_bits=float(-(shares*np.log2(shares)).sum()),top_item=int(top[0]+1),
                          top_share=counts[top[0]]/max(1,mask.sum()),top_three=" ".join(map(str,top[counts[top]>0]+1))))
    return rows


def main():
    lock = json.loads((RESULTS/"lock.json").read_text(encoding="utf-8"))
    for path,digest in lock["sha256"].items():
        if sha(HERE/path)!=digest:
            raise ValueError("modified frozen input: "+path)
    rows = data("val")["val"]
    save_table("audit_cohort",cohort_summary({"val":rows}))
    unique = np.unique(rows.pattern,return_index=True)[1]
    gates = {(g["arm"],g["target"]):g for g in lock["workpoints"]}
    policies = joblib.load(MODELS/"policies.joblib")
    scores,shared_cal,perf,actions,fixed_bins = {},{},[],[],[]
    for arm,(policy,cal) in policies.items():
        t = collect(policy,rows.x)
        actions.extend(actions_summary(arm,t,rows.x))
        for name in [n for n,target in gates if target=="primary" and base_arm(n)==arm]:
            bound = name.endswith("_bound")
            p = probabilities(t,cal,bound)
            scores[name] = p
            if arm.startswith("latent_"):
                shared_cal[name] = probabilities(t,policies["latent_static"][1],bound)
            for k in (5,10,20,32,90):
                pr = p[:,STEPS.searchsorted(k)]
                hit = pr>=.5
                fixed_bins.append(dict(arm=name,k=k,auc=roc_auc_score(rows.y,pr),brier=np.mean((pr-rows.y)**2),
                                  recall=hit[rows.y].mean(),specificity=(~hit[~rows.y]).mean(),
                                  boundary_recall=hit[rows.near].mean()))
    outcomes = {key:replay(scores[key[0]],g) for key,g in gates.items()}
    for (arm,target),(pred,num) in outcomes.items():
        measures = metrics(rows,pred,num)
        target_ok = all(measures["lower_"+s]>=g for s,g in zip(METRICS,TARGETS[target]))
        perf.append(dict(arm=arm,target=target,winner=lock["winners"][target]==arm,pass_lower=target_ok,
                         unique_patterns=len(unique),pattern_recall=pred[unique][rows.y[unique]].mean(),
                         pattern_specificity=(~pred[unique][~rows.y[unique]]).mean(),
                         pattern_boundary_recall=pred[unique][rows.near[unique]].mean(),**measures))
    pf = frontier(pd.DataFrame(perf))
    pf.to_csv(RESULTS/"audit_workpoints.csv",index=False,float_format="%.9g")
    save_table("audit_fixed_budget",fixed_bins)
    save_table("acquisition_states",actions)
    dev = pd.read_csv(RESULTS/"value_grid.csv.gz")
    front = frontier(dev)
    front[front.frontier].to_csv(RESULTS/"value_frontier.csv.gz",index=False,float_format="%.9g",compression={"method":"gzip","mtime":0})
    save_table("frontier_counts",[dict(partition="value",configs=len(dev),nondominated=int(front.frontier.sum())),
                                  dict(partition="audit",configs=len(pf),nondominated=int(pf.frontier.sum()))])
    bootstrap = PairedBootstrap(rows)
    pairs = []
    def compare(a,b,aa,bb,target,comparison):
        pairs.extend(dict(a=a,b=b,target=target,comparison=comparison,**v) for v in bootstrap.compare(aa,bb))
    for target in TARGETS:
        comparisons = [("latent_adaptive_bound","latent_static_bound"),("latent_adaptive","latent_static"),
                       ("latent_adaptive_bound","latent_adaptive"),("latent_router_bound","latent_adaptive_bound"),
                       ("latent_global_bound","latent_adaptive_bound"),("latent_static","single_static"),
                       ("rule_adaptive","rule_static"),("latent_adaptive_bound","rule_adaptive")]
        for a,b in comparisons:
            ag,bg = gates[a,target],gates[b,target]
            compare(a,b,outcomes[a,target],outcomes[b,target],target,"separately_tuned")
            compare(a,b,replay(scores[a],bg),outcomes[b,target],target,"same_gate_from_b")
            if a in shared_cal and b in shared_cal and b.startswith("latent_static"):
                compare(a,b,replay(shared_cal[a],bg),replay(shared_cal[b],bg),target,"same_static_predictor_and_gate")
    old = json.loads((RESULTS/"iteration1_lock.json").read_text(encoding="utf-8"))
    prior_gate = []
    for target,arm in old["winners"].items():
        g = next(x for x in old["workpoints"] if x["arm"]==arm and x["target"]==target)
        pred,num = replay(scores[arm],dict(g,judge=.5))
        prior_gate.append(dict(target=target,arm=arm,**metrics(rows,pred,num)))
    save_table("iteration1_audit",prior_gate)
    config = json.loads((MODELS/"certificate.json").read_text(encoding="utf-8"))
    keys = {"optimized_static":"static_one_based","predictive_static":"predictive_one_based","legacy_static":"old_one_based"}
    exact = {name:exact_static(rows.x,np.array(config[key])-1) for name,key in keys.items()}
    router = joblib.load(MODELS/"witness.joblib")
    exact["adaptive_certificate"] = certificate_finish(rows.x,np.array(config["predictive_one_based"])-1,router,0,True)
    if not all(np.array_equal(pred,rows.y) for pred,num in exact.values()):
        raise AssertionError("incorrect R0 certificate")
    save_table("certificate_audit",[dict(arm=a,**metrics(rows,*v)) for a,v in exact.items()])
    for a,b in (("optimized_static","legacy_static"),("optimized_static","predictive_static"),("adaptive_certificate","optimized_static"),
                ("adaptive_certificate","legacy_static")):
        compare(a,b,exact[a],exact[b],"certificate","same_exact_certificate")
    save_table("paired_ablation",pairs)
    interpret(Surface.load(MODELS/"surface.npz"),rows)
    history = pd.read_csv(PRIOR/"results/frozen_workpoints.csv")
    history[history.target.isin(TARGETS)&history.arm.isin(["latent_conf","latent_asym","rule_asym","witness_exact","certificate"])].to_csv(
        RESULTS/"previous_same_val.csv",index=False,float_format="%.9g")
    write_json(RESULTS/"audit_record.json",{"lock_sha256":sha(RESULTS/"lock.json"),"audit_source_sha256":sha(HERE/"audit.py"),
               "mechanism_source_sha256":sha(HERE/"mechanism.py"),"development_role":"val","historical_test_evaluated":False,
               "rows":len(rows.y),"patterns":len(unique),"frozen_workpoints":len(perf),"value_grid_rows":len(dev),
               "certificate_class_mismatches":0,"paired_resamples":5000})
    print(pf.loc[pf.winner,["arm","target","items",*METRICS,"pass_lower"]].to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

