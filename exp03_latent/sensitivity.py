"""Descriptive post-lock checks. Do not change any policy, threshold or intended winner."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import json
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from scipy.stats import beta
from threadpoolctl import threadpool_limits
from common import HERE, PRIOR, RESULTS, MODELS, METRICS, TARGETS, data, save_table, write_json, sha
from acquisition import collect, probabilities
from cohort import LEVELS, expose
from evaluation import Trace, PairedBootstrap, config_dict, decisions
from extension import surface_scores
from models import net_input
from gates import replay
from structure import Surface,features,TEMP


def longer_fit():
    roles=data("fit","value")
    f,v=roles["fit"],roles["value"]
    m=Surface.load(MODELS/"surface.npz")
    design=np.column_stack((features(f.x),np.ones(len(f.y))))
    start=np.vstack((m.w,m.b))
    lam=json.loads((RESULTS/"structure_choice.json").read_text())["penalty"]
    def obj(theta):
        theta=theta.reshape(start.shape)
        t=design@theta/TEMP
        n=logsumexp(t,axis=1)
        z=TEMP*n
        grad=design.T@((expit(z)-f.y)[:,None]*np.exp(t-n[:,None]))/len(z)
        grad[:-1]+=lam+.00004*theta[:-1]
        return (np.mean(np.logaddexp(0,z)-f.y*z)+lam*theta[:-1].sum()+.00002*(theta[:-1]**2).sum(),grad.ravel())
    r=minimize(obj,start.ravel(),jac=True,method="L-BFGS-B",
               bounds=[(0,None)]*m.w.size+[(None,None)]*len(m.b),
               options={"maxiter":250,"maxcor":8,"ftol":1e-10,"gtol":.00002})
    b=r.x.reshape(start.shape)
    alt=Surface(b[:-1],b[-1])
    return dict(additional_iterations=int(r.nit),optimizer_converged=bool(r.success),
                value_loss_locked=m.loss(v.x,v.y).mean(),value_loss_extended=alt.loss(v.x,v.y).mean(),
                value_class_disagreement=float(np.mean((logsumexp(m.logits(v.x)/TEMP,axis=1)>=0) !=
                                                       (logsumexp(alt.logits(v.x)/TEMP,axis=1)>=0))))


def simultaneous():
    table=pd.read_csv(RESULTS/"audit_workpoints.csv")
    alpha=.05/(3*len(table))
    out=[]
    for r in table.itertuples():
        hits=[r.tp,r.tn,r.boundary-r.boundary_fn]
        ns=[r.positive,r.negative,r.boundary]
        lower=[float(beta.ppf(alpha,h,n-h+1)) if h else 0 for h,n in zip(hits,ns)]
        out.append(dict(arm=r.arm,target=r.target,alpha=alpha,**dict(zip(METRICS,lower)),
                        all_pass=all(a>=b for a,b in zip(lower,TARGETS[r.target]))))
    save_table("all_endpoint_sensitivity",out)


def historical_and_subgroups():
    rows=data("val")["val"]
    new_lock=json.loads((RESULTS/"lock.json").read_text())
    policies=joblib.load(MODELS/"policies.joblib")
    chosen={}
    table=[]
    for name in ("latent_router_bound","latent_adaptive_bound","latent_global"):
        target="strict" if name=="latent_global" else "primary"
        policy,cal=policies[name.removesuffix("_bound")]
        scores=probabilities(collect(policy,rows.x),cal,name.endswith("_bound"))
        gate=next(g for g in new_lock["workpoints"] if g["arm"]==name and g["target"]==target)
        pred,num=replay(scores,gate)
        chosen[name]=(pred,num)
        for group in range(8):
            mask=rows.group==group
            table.append(dict(arm=name,target=target,group=group,n=int(mask.sum()),
                              positive=int(rows.y[mask].sum()),false_negative=int((mask&rows.y&~pred).sum()),
                              false_positive=int((mask&~rows.y&pred).sum()),near_n=int((mask&rows.near).sum()),
                              near_false_negative=int((mask&rows.near&~pred).sum()),total_items=int(num[mask].sum())))
    save_table("r0_subgroups",table)
    private=PRIOR/"private"
    if not (private/"model.joblib").exists() or not (private/"extension.joblib").exists():
        print("Historical paired replay needs the original EXP-03 fitted models; its released aggregate is included.")
        return
    lock=json.loads((PRIOR/"results/lock.json").read_text())
    for file,key in (("model.joblib","model"),("extension.joblib","extension")):
        if sha(private/file)!=lock[key]:
            raise ValueError("previous fitted object differs from previous lock")
    orders,models,_=joblib.load(private/"model.joblib")
    surface,recal,_=joblib.load(private/"extension.joblib")
    order=orders[0]
    net=models[1][0]
    pp=np.column_stack([net.predict_proba(net_input(expose(rows.x,order,k),order[:k]))[:,1] for k in LEVELS])
    full=surface_scores(rows.x,surface,recal,order,pp)
    points=pd.read_csv(PRIOR/"results/frozen_workpoints.csv",float_precision="round_trip")
    g=points[(points.arm=="latent_conf")&(points.target=="primary")].iloc[0]
    old=decisions(Trace(full,full,LEVELS),config_dict(g))
    if (not np.isclose(old[1].mean(),g["items"]) or not np.isclose(old[0][rows.near].mean(),g.boundary_recall)):
        raise ValueError("previous workpoint replay differs")
    bs=PairedBootstrap(rows)
    out=[]
    for arm in ("latent_router_bound","latent_adaptive_bound"):
        for rec in bs.compare(chosen[arm],old):
            out.append(dict(a=arm,b="previous_latent_conf",target="primary",**rec))
    save_table("historical_paired",out)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        write_json(RESULTS/"optimizer_sensitivity.json",longer_fit())
        simultaneous()
        historical_and_subgroups()

