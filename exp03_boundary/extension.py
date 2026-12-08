"""Development iteration two: learned binary-label decision surface and adaptive exact curtailment."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp, ndtr
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from cohort import CUT, LEVELS, MAPPING, MAXIMA, SEED, expose
from models import basis

def ordinal(x):
    return np.concatenate([x, x > 0], axis=1).astype(np.float32)


class LatentSurface:
    """Mixture of monotone linear experts. Item memberships and cutoffs are all learned."""
    def __init__(self, fit, order):
        self.order = order
        x, y = ordinal(fit.x), fit.y
        rng = np.random.default_rng(SEED + 83)
        h = 16
        pos = x[y]
        shapes = pos / (.5 + pos.mean(1, keepdims=True))
        km = KMeans(n_clusters=h, n_init=3, random_state=SEED).fit(shapes)
        w = np.maximum(km.cluster_centers_ - shapes.mean(0), 0).T.copy() * .6
        b = -np.quantile(x[~y] @ w, .92, axis=0).astype(np.float32) - 2
        weight = np.row_stack([w, b]) if hasattr(np, "row_stack") else np.vstack([w,b])
        xa = np.column_stack([x, np.ones(len(y),np.float32)])
        mom = np.zeros_like(weight)
        var = np.zeros_like(weight)
        step = 0
        for epoch in range(230):
            ids = rng.permutation(len(y))
            temperature = max(.25, .9 - epoch / 260)
            for start in range(0, len(ids), 256):
                q = ids[start:start+256]
                logits = xa[q] @ weight
                normal = logsumexp(logits / temperature, axis=1, keepdims=True)
                resp = np.exp(logits / temperature - normal)
                error = expit((temperature * normal).ravel()) - y[q]
                grad = xa[q].T @ (error[:,None] * resp) / len(q)
                grad[:-1] += .00024
                step += 1
                mom = .9*mom + .1*grad
                var = .999*var + .001*grad**2
                rate = .014 if epoch < 155 else .007
                weight -= rate * (mom/(1-.9**step)) / ((var/(1-.999**step))**.5+1.e-8)
                weight[:-1] = np.maximum(weight[:-1], 0)
        self.w, self.b = weight[:-1], weight[-1]
        self.partial = {}
        latent = xa @ weight
        for k in LEVELS[:-1]:
            v = expose(fit.x, order, k)
            A = basis(v)
            center = A.mean(0)
            B = A-center
            coef = np.linalg.solve(B.T @ B + 16*np.eye(B.shape[1]), B.T @ (latent-latent.mean(0)))
            bias = latent.mean(0) - center @ coef
            residual = latent-(A @ coef + bias)
            edges = np.quantile(v.mean(1), np.arange(1,8)/8)
            bins = np.searchsorted(edges, v.mean(1), side="right")
            pools = []
            for j in range(8):
                idx = np.where(bins==j)[0]
                if len(idx)==0:
                    idx = np.arange(len(bins))
                pools.append(residual[rng.choice(idx, 96, replace=len(idx)<96)].astype(np.float32))
            self.partial[int(k)] = (coef,bias,edges,pools)

    def features(self, v, k):
        if k == 90:
            # Map the full prefix back to its item identities.
            full = v[:, np.argsort(self.order)]
            z = ordinal(full) @ self.w + self.b
            p = expit(.25 * logsumexp(z/.25,axis=1))
        else:
            coef,bias,edges,pools = self.partial[int(k)]
            z = (basis(v) @ coef + bias).astype(np.float32)
            bins = np.searchsorted(edges,v.mean(1),side="right")
            p = np.empty(len(v))
            for j in np.unique(bins):
                idx = np.where(bins==j)[0]
                scenarios = z[idx,None,:]+pools[j][None,:,:]
                p[idx] = expit(scenarios.max(2)).mean(1)
        return np.column_stack([p,np.sort(z,axis=1)[:,-4:],v.mean(1),(v>0).mean(1),np.full(len(v),k/90)])


def fit_surface(fit, risk, order):
    model = LatentSurface(fit, order)
    F = np.vstack([model.features(expose(risk.x, order, k), k) for k in LEVELS])
    learner = HistGradientBoostingClassifier(max_iter=80,learning_rate=.055,min_samples_leaf=75,
               max_leaf_nodes=8,l2_regularization=5,early_stopping=False,random_state=SEED)
    learner.fit(F,np.tile(risk.y,len(LEVELS)))
    return model, learner


def surface_scores(x, surface, learner, order, pure_net):
    probs = []
    for i,k in enumerate(LEVELS):
        f = surface.features(expose(x,order,k),k)
        calibrated = learner.predict_proba(f)[:,1]
        # Blend the teacher posterior with a disjoint-risk calibration and the binary network.
        blend = .45*f[:,0]+.4*calibrated+.15*pure_net[:,i]
        probs.append(blend)
    return np.column_stack(probs)


class WitnessPolicy:
    """Prioritize live rule conditions; routing uses only revealed sums and fit item means."""
    def __init__(self, fit, base):
        self.prior = fit.x.mean(0)
        self.frequency = (fit.x>0).mean(0)
        self.variance = fit.x.var(0)
        self.base_rank = 1 - np.argsort(base) / 90
        self.fac = MAPPING[:,2:]
        self.nfac = self.fac.sum(0)
        self.fac_prior = self.prior @ self.fac / self.nfac

    def next_item(self, seen, lo, remaining):
        # For each unresolved factor project its unseen sum by shrunk local symptom intensity.
        n_answered = self.nfac-remaining[:,2:]
        m = (lo[:,2:] + 2*self.fac_prior)/(n_answered+2)
        gap = CUT[2:]-lo[:,2:]
        rem = remaining[:,2:]
        active = (gap>0)&(gap<=4*rem)
        # Favors a quickly obtainable positive witness, or excluding a still-possible factor.
        probability = ndtr((rem*m-gap+.5)/np.sqrt(.2 + rem*(.35 + 1.4*m)))
        pos_value = probability * (m+.15)/np.maximum(1,gap)
        elimination = 1/(1+np.maximum(0,rem-(gap-1)/4))
        priority = active*(.36 + 4*pos_value + .20*elimination)
        item = (priority @ self.fac.T) * (.65+self.prior) + .05 * self.base_rank
        total_live = (lo[:,0] < CUT[0]) & (lo[:,0] + remaining[:,0]*4 >= CUT[0])
        count_live = (lo[:,1] < CUT[1]) & (lo[:,1] + remaining[:,1] >= CUT[1])
        item += .10 * (total_live[:,None]*self.prior + count_live[:,None]*self.frequency)
        item[seen] = -np.inf
        return item.argmax(1)


def certificate_finish(x, order, router, switch, adaptive):
    """Replay the shared prefix, then continue itemwise until one class has a proof."""
    n = len(x)
    seen = np.zeros_like(x, dtype=bool)
    lo = np.zeros((n,11),np.float32)
    rem = np.broadcast_to(MAPPING.sum(0),(n,11)).copy()
    alive = np.ones(n,bool)
    stop = np.zeros(n,int)
    pred = np.zeros(n,bool)
    for k in range(1,91):
        ids = np.where(alive)[0]
        if not len(ids):
            break
        if k <= switch or not adaptive:
            q = np.repeat(order[k-1],len(ids))
        else:
            q = router.next_item(seen[ids],lo[ids],rem[ids])
        if seen[ids,q].any():
            raise AssertionError("repeat acquisition")
        value = x[ids,q]  # single revealed answer per active record
        seen[ids,q] = True
        mass = value[:,None] * MAPPING[q]
        mass[:,1] = value>0
        lo[ids] += mass
        rem[ids] -= MAPPING[q]
        yes = (lo[ids]>=CUT).any(1)
        no = (lo[ids] + rem[ids]*MAXIMA < CUT).all(1)
        finished = ids[yes|no]
        stop[finished] = k
        pred[finished] = yes[yes|no]
        alive[finished] = False
    assert not alive.any()
    return pred, stop

