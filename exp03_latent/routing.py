"""Learn when a state-specific query beats the strong fixed-order alternative."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from common import SEED


def fit_router(policy,x,y):
    rng = np.random.default_rng(SEED+121)
    xs,targets = [],[]
    for idx in np.array_split(rng.permutation(len(y)),7):
        state = policy.start(len(idx))
        for k in range(32):
            fixed = np.where(state.seen,91,policy.rank).argmin(1)
            info = state.information_item()
            if k in (2,4,6,8,10,13,16,20,24,28):
                # All features precede either query. Only this offline target uses both answers.
                distinct = info!=fixed
                if distinct.any():
                    loss = []
                    for proposal in (fixed,info):
                        nxt = state.fork()
                        nxt.observe(proposal,x[idx,proposal])
                        post = nxt.evidence()[1]
                        loss.append((post-y[idx])**2)
                    xs.append(state.route_features(info,fixed)[distinct])
                    targets.append((loss[0]-loss[1])[distinct])
            item = np.where((k>=2)&(rng.random(len(idx))<.55),info,fixed)
            state.observe(item,x[idx,item])
    X,Y = np.vstack(xs),np.concatenate(targets)
    router = HistGradientBoostingRegressor(max_iter=72,max_leaf_nodes=8,min_samples_leaf=150,
               learning_rate=.06,l2_regularization=4,early_stopping=False,random_state=SEED).fit(X,Y)
    return router, {"counterfactual_pairs":len(Y),"mean_brier_gain":float(Y.mean()),
                    "target_sd":float(Y.std()),"min_predicted_gain":.002}

