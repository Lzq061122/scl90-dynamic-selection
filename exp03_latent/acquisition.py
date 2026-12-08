"""Latent score filtering and one-item acquisition from observed answers only."""
from dataclasses import dataclass
from copy import copy
import numpy as np
from scipy.special import expit, logsumexp, ndtr, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from common import CUT, MAXIMA, MAPPING, SEED, STEPS
from structure import Surface, TEMP, features


def fixed_order(x, y):
    """Greedy partial regression gain of the answer and its nonzero indicator together."""
    f = features(x)
    f -= f.mean(0)
    cov = f.T @ f / len(f) + .018*np.eye(180)
    cross = f.T @ (y - y.mean()) / len(f)
    order = []
    ids = np.arange(90)
    for _ in range(90):
        a, b, c = cov[ids,ids], cov[ids,90+ids], cov[90+ids,90+ids]
        u, v = cross[:90], cross[90:]
        gain = (c*u*u-2*b*u*v+a*v*v)/np.maximum(a*c-b*b,1e-12)
        gain[order] = -np.inf
        j = int(gain.argmax())
        pair = np.array([j,90+j])
        t = np.linalg.solve(cov[np.ix_(pair,pair)],cov[pair])
        cross = cross - t.T @ cross[pair]
        cov = cov - cov[:,pair] @ t
        order.append(j)
    return np.array(order)


@dataclass
class Moments:
    center: np.ndarray
    load: np.ndarray
    noise: np.ndarray
    order: np.ndarray

    @classmethod
    def fit(cls, x, y, rank=8):
        f = features(x)
        center = f.mean(0)
        cov = np.cov(f, rowvar=False, ddof=0)
        sd = np.maximum(.04,np.sqrt(cov.diagonal()))
        eig, vec = np.linalg.eigh(cov / sd[:,None] / sd[None,:])
        load = (sd[:,None]*vec[:,-rank:]) * np.sqrt(np.maximum(0,eig[-rank:]-.4))
        by_item = np.stack((load[:90],load[90:]),axis=1)
        ids = np.arange(90)[:,None] + np.array([0,90])
        block = cov[ids[:,:,None],ids[:,None,:]]
        noise = block - by_item @ by_item.transpose(0,2,1) + .003*np.eye(2)
        return cls(center[ids],by_item,noise,fixed_order(x,y))


def rule_surface(x):
    w = np.zeros((180,11))
    w[:90,:] = MAPPING
    w[:90,1] = 0
    w[90:,1] = 1
    scale = 5 / np.maximum(1, (features(x) @ w).std(0))
    return Surface(w*scale,(-CUT+.5)*scale)


class Policy:
    def __init__(self, model, moments, mode, x_fit, rule=False):
        self.model, self.moments, self.mode, self.rule = model, moments, mode, rule
        self.weights = np.stack((model.w[:90],model.w[90:]),axis=1)
        self.mean = model.b + (moments.center[:,:,None]*self.weights).sum(axis=(0,1))
        self.loading = moments.load.transpose(0,2,1) @ self.weights
        self.noise_cross = moments.noise @ self.weights
        self.noise_var = (self.noise_cross*self.weights).sum(1)
        self.variance_design = np.stack([np.einsum("ir,is->irs",moments.load[:,a],moments.load[:,b]).reshape(90,-1)
                                          for a,b in ((0,0),(0,1),(1,1))])
        self.variance_design = self.variance_design.reshape(270,-1).T.copy()
        wins = np.bincount(model.logits(x_fit).argmax(1),minlength=len(model.b)) + .01*len(x_fit)
        self.global_mix = wins / wins.sum()
        self.rank = np.argsort(moments.order)

    def start(self, n=1):
        return State(self,n)


class State:
    def __init__(self, policy, n):
        self.policy = policy
        self.n, self.k = n, 0
        self.rows = np.arange(n)
        rank = policy.moments.load.shape[-1]
        self.mean_g = np.zeros((n,rank))
        self.cov = np.broadcast_to(np.eye(rank),(n,rank,rank)).copy()
        self.rem_load = np.broadcast_to(policy.loading.sum(0),(n,rank,len(policy.mean))).copy()
        self.rem_var = np.tile(policy.noise_var.sum(0),(n,1))
        self.known = np.zeros_like(self.rem_var)
        self.low_z = np.tile(policy.model.b,(n,1))
        self.remaining_range = np.tile((4*policy.weights[:,0]+policy.weights[:,1]).sum(0),(n,1))
        self.seen = np.zeros((n,90),bool)
        self.total = np.zeros(n)
        self.count = np.zeros(n)
        if policy.rule:
            self.lower = np.zeros((n,11))
            self.remaining = np.tile(MAPPING.sum(0),(n,1))

    def posterior(self):
        z = self.policy.mean + self.known + (self.mean_g[:,:,None]*self.rem_load).sum(1)
        var = np.maximum(0, self.rem_var + (self.rem_load*(self.cov @ self.rem_load)).sum(1))
        return z,var

    def next_item(self):
        p = self.policy
        if self.k >= 90:
            raise ValueError("complete form")
        if p.mode=="static":
            return np.full(self.n,p.moments.order[self.k],int)
        fixed = np.where(self.seen, 91, p.rank).argmin(1)
        if self.k >= 32 or (p.mode=="learned" and self.k<2):
            return fixed
        item = self.information_item()
        if p.mode=="learned":
            gain = p.router.predict(self.route_features(item,fixed))
            return np.where(gain > .002,item,fixed)
        return item

    def information_item(self):
        p = self.policy
        z,var = self.posterior()
        if p.mode!="global":
            scale = np.sqrt(2.9+var)
            mix = softmax(z/scale/.65,axis=1)/scale
            mix /= mix.sum(1,keepdims=True)
        else:
            mix = np.broadcast_to(p.global_mix, z.shape)
        projected = (self.cov @ (self.rem_load @ mix[:,:,None]))[:,:,0]
        ca = projected @ p.moments.load[:,0].T + mix @ p.noise_cross[:,0].T
        cb = projected @ p.moments.load[:,1].T + mix @ p.noise_cross[:,1].T
        s = (self.cov.reshape(self.n,-1) @ p.variance_design).reshape(self.n,3,90)
        aa,ab,bb = (s[:,0]+p.moments.noise[:,0,0], s[:,1]+p.moments.noise[:,0,1],
                    s[:,2]+p.moments.noise[:,1,1])
        gain = (bb*ca*ca-2*ab*ca*cb+aa*cb*cb)/np.maximum(aa*bb-ab*ab,1e-12)
        gain[self.seen] = -np.inf
        return gain.argmax(1)

    def fork(self):
        other = copy(self)
        for key,value in vars(self).items():
            if isinstance(value,np.ndarray):
                setattr(other,key,value.copy())
        return other

    def route_features(self, info, fixed):
        f = self.evidence()[0]
        z,var = self.posterior()
        mix = softmax(z/np.sqrt(2.9+var)/.65,axis=1)
        weight = self.policy.weights
        return np.column_stack((f, self.policy.rank[info]/90, self.policy.rank[fixed]/90,
                                (mix*(weight[info,0]-weight[fixed,0])).sum(1),
                                (mix*(weight[info,1]-weight[fixed,1])).sum(1)))

    def observe(self, item, answer):
        item, answer = np.asarray(item), np.asarray(answer)
        if (item.shape!=(self.n,) or answer.shape!=(self.n,) or item.dtype.kind not in "iu" or
                np.any((item<0)|(item>=90)) or self.seen[self.rows,item].any() or
                not np.isin(answer,[0,1,2,3,4]).all()):
            raise ValueError("one distinct valid item and ordinal answer per case required")
        p = self.policy
        ob = np.column_stack((answer, answer>0)) - p.moments.center[item]
        L = p.moments.load[item]
        u = self.cov @ L.transpose(0,2,1)
        innovation = p.moments.noise[item] + L @ u
        gain = np.linalg.solve(innovation, u.transpose(0,2,1)).transpose(0,2,1)
        self.mean_g += (gain @ (ob - (L @ self.mean_g[:,:,None])[:,:,0])[:,:,None])[:,:,0]
        self.cov -= gain @ u.transpose(0,2,1)
        self.known += (ob[:,:,None] * p.weights[item]).sum(1)
        self.low_z += answer[:,None]*p.weights[item,0] + (answer>0)[:,None]*p.weights[item,1]
        self.remaining_range -= 4*p.weights[item,0]+p.weights[item,1]
        self.rem_var -= p.noise_var[item]
        self.rem_load -= p.loading[item]
        self.seen[self.rows,item] = True
        self.total += answer
        self.count += (answer>0)
        if p.rule:
            self.lower += answer[:,None]*MAPPING[item]
            self.lower[:,1] += (answer>0).astype(float)-answer
            self.remaining -= MAPPING[item]
        self.k += 1

    def evidence(self):
        z,var = self.posterior()
        sd = np.sqrt(var)
        margin = z/np.sqrt(2.9+var)
        prob = ndtr(margin)
        pmax = prob.max(1)
        punion = 1-np.prod(1-prob,axis=1)
        raw = .45*pmax+.55*punion
        if self.k==90:
            raw = expit(TEMP*logsumexp(z/TEMP,axis=1))
        scalar = np.column_stack((np.full(self.n,self.k/90), self.total/self.k,
                                  self.count/self.k,pmax,punion,raw))
        f = np.column_stack((scalar,margin,sd))
        if self.policy.rule:
            yes = (self.lower>=CUT).any(1)
            no = (self.lower+self.remaining*MAXIMA<CUT).all(1)
        else:
            yes = no = np.zeros(self.n,bool)
        return f,raw,yes,no

    def learned_bounds(self):
        lower = TEMP*logsumexp(self.low_z/TEMP,axis=1)
        upper = TEMP*logsumexp((self.low_z+self.remaining_range)/TEMP,axis=1)
        return lower>=0,upper<0


def collect(policy, x):
    state = policy.start(len(x))
    feat, raw, yes, no, actions, learned_yes, learned_no = [],[],[],[],[],[],[]
    for k in range(1,91):
        item = state.next_item()
        state.observe(item,x[state.rows,item])
        actions.append(item)
        if k in STEPS:
            f,p,a,b = state.evidence()
            feat.append(f)
            raw.append(p)
            yes.append(a)
            no.append(b)
            a,b = state.learned_bounds()
            learned_yes.append(a)
            learned_no.append(b)
    return tuple(np.stack(v,axis=1) for v in (feat,raw,yes,no,actions,learned_yes,learned_no))


def calibrate(trace,y):
    x = trace[0]
    return HistGradientBoostingClassifier(max_iter=105,max_leaf_nodes=12,min_samples_leaf=65,
                   learning_rate=.06,l2_regularization=3,early_stopping=False,random_state=SEED).fit(
                   x.reshape(-1,x.shape[-1]),np.repeat(y,x.shape[1]))


def score(cal, f, raw, yes, no, full=False):
    estimated = .82*cal.predict_proba(f)[:,1]+.18*raw
    if full:
        estimated = raw
    return np.where(yes,1.,np.where(no,0.,estimated))


def probabilities(trace,cal,learned=False):
    f,raw,yes,no = trace[:4]
    if learned:
        yes,no = trace[5:]
    return np.column_stack([score(cal,f[:,i],raw[:,i],yes[:,i],no[:,i],int(k)==90)
                            for i,k in enumerate(STEPS)])

