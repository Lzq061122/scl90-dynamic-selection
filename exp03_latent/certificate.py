"""Optimize the average *exact* stopping time of a single shared permutation on fit."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from common import CUT, MAPPING, SEED, MODELS, RESULTS, data, save_table, write_json
from acquisition import fixed_order
from cohort import read_order
from extension import WitnessPolicy, certificate_finish


def crossing(cumulative, limit, times):
    hit = cumulative>=limit
    return np.where(hit.any(1), times[hit.argmax(1)], 91)


def exact_static(x, order):
    times = np.arange(1,91)
    v = x[:,order]
    yes = np.full(len(x),91,int)
    no = np.zeros(len(x),int)
    for j,cut in enumerate(CUT.astype(int)):
        ids = np.where(MAPPING[order,j])[0]
        obs = (v[:,ids]>0) if j==1 else v[:,ids]
        high = 1 if j==1 else 4
        cum = np.cumsum(obs,axis=1,dtype=np.int16)
        yes = np.minimum(yes,crossing(cum,cut,times[ids]))
        no = np.maximum(no,crossing(high*np.arange(1,len(ids)+1)-cum,
                                    high*len(ids)-cut+1,times[ids]))
    if np.any(np.minimum(yes,no)>90):
        raise AssertionError("unresolved full form")
    return yes<no, np.minimum(yes,no)


def proposals(order, rng, iteration):
    n = len(order)
    a = int(rng.integers(n))
    radius = 7 if iteration%3==0 else 89
    b = int(np.clip(a+rng.integers(-radius,radius+1),0,n-1))
    if iteration%2:
        arr = order.copy()
        arr[[a,b]] = arr[[b,a]]
        return arr
    return np.insert(np.delete(order,a), b, order[a])


def main():
    fit = data("fit")["fit"]
    rank = fixed_order(fit.x,fit.y)
    router = WitnessPolicy(fit,rank)
    rng = np.random.default_rng(SEED+65)
    subset = rng.choice(len(fit.y),1024,replace=False)
    x = fit.x[subset]
    fac = MAPPING[:,2:]
    # Interleave factors by within-factor rank as a non-adaptive coverage start.
    level = np.zeros(90)
    for mask in [*fac.T.astype(bool), ~fac.any(1)]:
        items = rank[mask[rank]]
        level[items] = (np.arange(len(items))+.5)/len(items)
    interleave = np.lexsort((np.argsort(rank),level))
    starts = {"predictive":rank,"factor_interleave":interleave,"legacy":read_order(),
              "mean_answer":np.argsort(-fit.x.mean(0),kind="stable")}
    candidates, log = [],[]
    for name,start in starts.items():
        perm = start.copy()
        best = exact_static(x,perm)[1].mean()
        initial = best
        accepted = 0
        for step in range(480):
            candidate = proposals(perm,rng,step)
            cost = exact_static(x,candidate)[1].mean()
            if cost < best:
                perm,best = candidate,cost
                accepted += 1
        for tag,seq in (("initial",start),("optimized",perm)):
            pred,num = exact_static(fit.x,seq)
            if not np.array_equal(pred,fit.y):
                raise AssertionError("certificate differs from full R0")
            log.append(dict(start=name,stage=tag,search_n=len(x),fit_n=len(fit.y),attempts=480 if tag=="optimized" else 0,
                            accepted=accepted if tag=="optimized" else 0,search_items=best if tag=="optimized" else initial,
                            fit_items=num.mean()))
            candidates.append((num.mean(),name+"_"+tag,seq.copy()))
        print("certificate",name,round(best,3),flush=True)
    _,label,order = min(candidates,key=lambda row:row[0])
    save_table("certificate_search",log)
    write_json(MODELS/"certificate.json",{"chosen":label,"static_one_based":(order+1).tolist(),
               "predictive_one_based":(rank+1).tolist(),"old_one_based":(read_order()+1).tolist()})
    joblib.dump(router,MODELS/"witness.joblib",compress=3)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

