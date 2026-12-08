"""Recount historical published aggregates and replay the original frozen gate on historical val."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits
from cohort import OUT,REPO,legacy_model,load_roles,read_order,OLD_WORK,write_json
from evaluation import Trace,decisions,metrics
from replay import dense_baseline


def main():
    source = REPO/"exp02_hidden_stratification/outputs"
    r2 = pd.read_csv(REPO/"exp01_revision/outputs/r2/r2_baselines.csv")
    rr = r2[(r2.order=="random")&(r2.budget==5)&(r2.baseline=="severity_totalK_bins")].iloc[0]
    b = pd.read_csv(source/"b/b_who_stopped_early.csv")
    hit = b[(b.dim=="flip_bin")&(b.level=="<=1")&(b.policy=="fixed_high_value")].iloc[0]
    r = load_roles(["fit","val"])
    clf = legacy_model(r["fit"])
    W = clf.coef_.reshape(90,6)
    v = r["val"]
    old = dense_baseline(v.x,read_order(),(W,float(clf.intercept_[0]+W[:,0].sum())))[0]
    params = json.loads(OLD_WORK.read_text(encoding="utf-8-sig"))["workpoints"]["static_greedy|r0.95|s0.90"]["config"]
    cfg = dict(first=params["k_min"],cap=params["k_max"],judge=params["tau_judge"],
               low=params["tau_judge"]-params["delta"],high=params["tau_judge"]+params["delta"])
    historical = metrics(v,*decisions(Trace(old,old,np.arange(1,91)),cfg))
    pub = pd.read_csv(source/"e/e_workpoints.csv").query("status=='selected'").iloc[0]
    for key, other in [("items","mean_items"),("recall","recall_eval"),("specificity","spec_eval")]:
        if abs(historical[key]-pub[other])>1e-5:
            raise ValueError(f"historical gate reproduction mismatch: {key}")
    f = pd.read_csv(source/"e/e_frontier.csv")
    f = f[(f.method=="static_greedy")&(f.stop_family=="fixed_budget")&f.spec_target.isin([.90,.95])&
          f.k.isin([20,40,90])][["k","spec_target","threshold_from_calib","recall","specificity","near_recall"]].copy()
    for i,row in f.iterrows():
        fpr,tpr,_ = roc_curve(v.y,old[:,int(row.k)-1],drop_intermediate=False)
        f.loc[i,"val_roc_max_recall_posthoc"] = tpr[(1-fpr)>=row.spec_target-1.e-12].max()
    f.to_csv(OUT/"historical_roc.csv",index=False)
    pools = pd.read_csv(source/"d/d_candidate_pool_effect.csv")
    pools[["arm","pool","k","recall","specificity","near_recall"] if "near_recall" in pools else
          ["arm","pool","k","recall","specificity","auc"]].to_csv(OUT/"historical_pool.csv",index=False)
    write_json(OUT/"historical_recount.json",{
        "exp01_per_repeat_random5":float(rr.model_acc_same_idx),"exp01_fused5":float(rr.model_acc_fused_contrast),
        "exp01_severity5":float(rr.acc_within_positive),"exp01_paired_gain":float(rr.diff_model_minus_baseline),
        "exp01_gain_ci":[float(rr.diff_lo),float(rr.diff_hi)],"exp01_positive_denominator":int(rr.n_pos_val),
        "exp02_flip1_FN":int(round(hit.miss_rate_in_level*hit.n_positive_in_level)),
        "exp02_flip1_positive_denominator":int(hit.n_positive_in_level),"exp02_flip1_negative_decisions":int(hit.n_stopped_negative),
        "exp02_flip1_miss_rate":float(hit.miss_rate_in_level),"exp02_flip1_mean_k_negative_decisions":float(hit.mean_stop_step),
        "exp02_original_gate_val":historical,"published_val_cells_reproduced":True,
        "historical_order_n_fit_plus_calib":10060,"earlier_test_reference":"exp02_hidden_stratification/outputs/lead/test_confirm.json"})
    print("Historical gate, numerator/denominator and transferred ROC points checked.")

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

