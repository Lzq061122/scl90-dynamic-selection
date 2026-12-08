"""Verify aggregate consistency and compute a selection-robust descriptive sensitivity analysis."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta
from cohort import HERE, OUT, PRIVATE, sha, write_json
from evaluation import METRICS, TARGETS

def main():
    f = pd.read_csv(OUT/"workpoints_test.csv")
    points = pd.read_csv(OUT/"frozen_workpoints.csv")
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    conf = json.loads((OUT/"confirmation.json").read_text(encoding="utf-8"))
    assert conf["lock_sha256"] == sha(OUT/"lock.json")
    assert len(f)==len(points)==156 and f.groupby(["target","arm"]).size().max()==1
    assert (f.tp+f.fn==f.positive).all() and (f.tn+f.fp==f.negative).all()
    assert np.allclose(f.boundary_recall,1-f.boundary_fn/f.boundary)
    assert np.allclose(f.specificity, f.tn/f.negative) and np.allclose(f.recall,f.tp/f.positive)
    hist=pd.read_csv(OUT/"stop_distribution_test.csv")
    primary = f[f.target=="primary"].set_index("arm")
    for arm,g in hist.groupby("arm"):
        assert g.records.sum()==2155 and np.isclose((g.records*g["items"]).sum()/2155,primary.loc[arm,"items"])
    for arm in ("certificate","witness_exact"):
        assert primary.loc[arm,["fn","fp","boundary_fn"]].sum()==0
    for _,row in f[f.frozen_winner].iterrows():
        assert row.arm==lock["winners"][f"{row.route}/{row.target}"]
    # A posteriori sensitivity: simultaneous bounds cover every frozen method x target x endpoint.
    a = .05/(len(f)*3)
    sens = f[["target","arm","route","items"]].copy()
    for name,hits,dens in zip(METRICS,(f.tp,f.tn,f.boundary-f.boundary_fn),(f.positive,f.negative,f.boundary)):
        sens["all_cells_lower_"+name] = np.where(hits>0,beta.ppf(a,hits,dens-hits+1),0)
    sens["clears_primary_absolute_thresholds"]=(sens[["all_cells_lower_"+m for m in METRICS]].to_numpy()
                                                 >= TARGETS["primary"]).all(1)
    sens.to_csv(OUT/"simultaneous_sensitivity.csv",index=False)
    reproduced={}
    for a,b in [("preconfirm_replication.csv","frozen_workpoints.csv"),("preconfirm_fixed.csv","fixed_val.csv")]:
        if (PRIVATE/a).exists():
            assert sha(PRIVATE/a)==sha(OUT/b)
            reproduced[b]=sha(OUT/b)
    grid_n=sum(len(block) for block in pd.read_csv(OUT/"development_grid.csv.gz",usecols=["arm"],chunksize=50000))
    write_json(OUT/"verification.json",{"cohort_denominators_and_confusions":True,"histograms_match_means":True,
       "all_frozen_winners_match_lock":True,"certificate_resolution_errors":0,"development_configurations":grid_n,
       "distinct_arms":int(f.arm.nunique()),"targets":int(f.target.nunique()),"simultaneous_sensitivity_tests":len(f)*3,
       "retraining_development_tables_byte_equal":reproduced,
       "pattern_singletons_in_holdout":conf["cohort"]["patterns"]==conf["cohort"]["records"]})
    print("Aggregate checks passed",grid_n,"configs",len(f),"frozen operating points")

if __name__=="__main__":
    main()

