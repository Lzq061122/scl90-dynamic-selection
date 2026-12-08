"""Fit prefix calibration and freeze all choices before the internal audit."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import json
import platform
import joblib
import numpy as np
import pandas as pd
import scipy, sklearn
from threadpoolctl import threadpool_limits
from common import HERE, MODELS, RESULTS, ANALYSIS_READY_SHA256, TARGETS, cohort_summary, data, save_table, sha, write_json
from acquisition import Moments, Policy, calibrate, collect, probabilities, rule_surface
from gates import freeze_winner, pick, search
from structure import Surface
from routing import fit_router

ARMS = {"latent_static":"static","latent_adaptive":"adaptive","latent_global":"global","latent_router":"learned",
        "single_static":"static","rule_static":"static","rule_adaptive":"adaptive"}


def base_arm(name):
    return name.removesuffix("_bound")


def main():
    roles = data("fit","risk","value")
    fit,risk,value = (roles[key] for key in ("fit","risk","value"))
    save_table("development_cohort",cohort_summary(roles))
    moment = Moments.fit(fit.x,fit.y)
    main_model = Surface.load(MODELS/"surface.npz")
    single = Surface.load(MODELS/"single.npz")
    rule = rule_surface(fit.x)
    trained, grids, selected = {},[],[]
    for name,mode in ARMS.items():
        informed = name.startswith("rule")
        model = rule if informed else (single if name=="single_static" else main_model)
        policy = Policy(model,moment,mode,fit.x,informed)
        if mode=="learned":
            policy.router, stats = fit_router(policy,fit.x,fit.y)
            write_json(RESULTS/"routing_fit.json",stats)
        calibration = calibrate(collect(policy,risk.x),risk.y)
        trace = collect(policy,value.x)
        trained[name] = policy,calibration
        variants = (False,True) if name.startswith("latent_") else (False,)
        for bound in variants:
            label = name+("_bound" if bound else "")
            scores = probabilities(trace,calibration,bound)
            grid = search(label,scores,value)
            grids.append(grid)
            selected.extend(pick(grid,t) for t in TARGETS)
            print("dev",label,[(t["target"],round(t["value_items"],2),t["selection"]) for t in selected[-2:]],flush=True)
    joblib.dump(trained,MODELS/"policies.joblib",compress=3)
    pd.concat(grids,ignore_index=True).to_csv(RESULTS/"value_grid.csv.gz",index=False,float_format="%.9g",compression={"method":"gzip","mtime":0})
    save_table("value_workpoints",selected)
    winners = {t:freeze_winner(selected,t) for t in TARGETS}
    files = ["PROTOCOL.md","structure.py","common.py","gates.py","acquisition.py","routing.py","develop.py","certificate.py",
             "models/surface.npz","models/single.npz","models/policies.joblib","models/certificate.json",
             "models/witness.joblib","results/structure_choice.json","results/value_workpoints.csv"]
    lock = dict(roles={"structure":"fit","calibration":"risk","selection":"value","internal_audit":"val"},
                sha256_data=ANALYSIS_READY_SHA256, versions={"python":platform.python_version(),"sklearn":sklearn.__version__,
                "numpy":np.__version__,"scipy":scipy.__version__,"joblib":joblib.__version__},winners=winners,
                workpoints=selected,sha256={name:sha(HERE/name) for name in files})
    write_json(RESULTS/"lock.json",lock)
    print("frozen",winners,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

