"""Binary-only, sparse, monotone smooth maximum and resampling stability."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize, linear_sum_assignment
from scipy.special import expit, logsumexp
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from common import MODELS, RESULTS, SEED, data, save_table, write_json

CAPACITIES = (1, 4, 8, 12, 16)
PENALTIES = (.00015, .00065)
TEMP = .5


def features(x):
    return np.concatenate((x, x > 0), axis=1).astype(float)


@dataclass
class Surface:
    w: np.ndarray
    b: np.ndarray

    def logits(self, x):
        return features(x) @ self.w + self.b

    def loss(self, x, y):
        return loss_from_scores(self.logits(x), y)

    def save(self, file):
        np.savez_compressed(file, w=self.w, b=self.b)

    @classmethod
    def load(cls, file):
        with np.load(file) as obj:
            return cls(obj["w"], obj["b"])


def loss_from_scores(scores, y):
    z = TEMP * logsumexp(scores / TEMP, axis=1)
    return np.logaddexp(0, z) - y * z


def fit_surface(x, y, count, penalty, seed):
    f = features(x)
    # Low-intensity positive examples inform initialization; only X and binary y are used.
    pos = f[y]
    pos = pos[pos[:, :90].mean(1) <= np.quantile(pos[:, :90].mean(1), .76)]
    shapes = pos / (.25 + pos.mean(1, keepdims=True))
    if count > 1:
        centers = KMeans(count, n_init=3, max_iter=75, random_state=seed).fit(shapes).cluster_centers_
    else:
        centers = shapes.mean(0, keepdims=True)
    w = .065 + 1.2 * np.maximum(centers - shapes.mean(0) * .88, 0).T
    b = -np.quantile(f[~y] @ w, .965, axis=0)
    matrix = np.column_stack((f, np.ones(len(f))))
    start = np.vstack((w, b))
    def objective(theta):
        pars = theta.reshape(start.shape)
        terms = matrix @ pars / TEMP
        normal = logsumexp(terms, axis=1, keepdims=True)
        z = TEMP * normal[:, 0]
        error = (expit(z) - y) / len(y)
        grad = matrix.T @ (error[:, None] * np.exp(terms-normal))
        grad[:-1] += penalty + .00004 * pars[:-1]
        loss = np.mean(np.logaddexp(0, z)-y*z) + penalty*pars[:-1].sum() + .00002*np.square(pars[:-1]).sum()
        return loss, grad.ravel()
    result = minimize(objective, start.ravel(), jac=True, method="L-BFGS-B",
                      bounds=[(0, None)]*(180*count)+[(None, None)]*count,
                      options={"maxiter": 190, "ftol": 1e-10, "gtol": .00002, "maxcor": 8})
    mat = result.x.reshape(start.shape)
    return Surface(mat[:-1], mat[-1]), int(result.nit), bool(result.success)


def item_weights(model):
    return model.w[:90] + model.w[90:]


def normalized(w):
    return w / np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-12)


def diagnostics(model, fit, value):
    z = model.logits(value.x)
    loss = loss_from_scores(z, value.y)
    win = np.bincount(z[value.y].argmax(1), minlength=z.shape[1]) / value.y.sum()
    u = normalized(item_weights(model))
    sim = u.T @ u
    eig = np.maximum(0, np.linalg.eigvalsh(sim))
    proportions = eig[eig > 1e-12] / max(eig.sum(), 1e-12)
    # Group sandwich standard error for the mean held-development loss.
    _, inv = np.unique(value.pattern, return_inverse=True)
    score = np.bincount(inv, weights=loss-loss.mean())
    se = np.sqrt((score**2).sum() * len(score)/(len(score)-1)) / len(loss)
    return dict(fit_loss=model.loss(fit.x,fit.y).mean(), value_loss=loss.mean(), se=se,
                auc=roc_auc_score(value.y, logsumexp(z/TEMP, axis=1)),
                effective_winners=int((win >= .01).sum()), effective_rank=np.exp(-(proportions*np.log(proportions)).sum()),
                max_cosine=float(sim[np.triu_indices(len(win),1)].max()) if len(win)>1 else 0.)


def match_models(ref, other, x, y):
    left, right = item_weights(ref), item_weights(other)
    cosine = normalized(left).T @ normalized(right)
    a, b = linear_sum_assignment(-cosine)
    wins = other.logits(x[y]).argmax(1)
    wins_ref = ref.logits(x[y]).argmax(1)
    rows = []
    for first, second in zip(a,b):
        top = set(np.argsort(-left[:,first], kind="stable")[:10])
        top_other = set(np.argsort(-right[:,second], kind="stable")[:10])
        p, q = wins_ref==first, wins==second
        rows.append(dict(direction=int(first+1), matched=int(second+1), cosine=cosine[first,second],
                         top10_jaccard=len(top&top_other)/len(top|top_other),
                         winner_jaccard=(p&q).sum()/max(1,(p|q).sum())))
    return rows


def main():
    roles = data("fit","value")
    f, v = roles["fit"], roles["value"]
    rows, models, stable = [], {}, []
    for k in CAPACITIES:
        for lam in PENALTIES:
            m, it, converged = fit_surface(f.x,f.y,k,lam,SEED)
            models[k,lam] = m
            rows.append(dict(k=k, penalty=lam, iterations=it, converged=converged, **diagnostics(m,f,v)))
            print("structure", k, lam, round(rows[-1]["value_loss"],5), flush=True)
    best = min(rows, key=lambda r:r["value_loss"])
    allowed = [r for r in rows if r["value_loss"] <= best["value_loss"]+best["se"]]
    selected = min(allowed, key=lambda r:(r["k"], -r["penalty"]))
    for row in rows:
        row["one_se_eligible"] = row in allowed
        row["selected"] = row is selected
    save_table("structure_sweep", rows)
    chosen = models[selected["k"],selected["penalty"]]
    chosen.save(MODELS/"surface.npz")
    single = min((r for r in rows if r["k"]==1),key=lambda r:r["value_loss"])
    models[1,single["penalty"]].save(MODELS/"single.npz")
    groups, inverse = np.unique(f.pattern,return_inverse=True)
    for k in CAPACITIES:
        lam = selected["penalty"] if k==selected["k"] else min((r for r in rows if r["k"]==k),key=lambda r:r["value_loss"])["penalty"]
        for repeat in range(1,4):
            seed = SEED+repeat*101
            rng = np.random.default_rng(seed)
            idx = np.isin(inverse, rng.choice(len(groups), round(.8*len(groups)), replace=False))
            model, _, _ = fit_surface(f.x[idx], f.y[idx], k, lam, seed)
            for match in match_models(models[k,lam],model,v.x,v.y):
                stable.append(dict(k=k, penalty=lam, repeat=repeat, n_fit=int(idx.sum()),
                                   value_loss=model.loss(v.x,v.y).mean(), **match))
        print("stability", k, flush=True)
    save_table("stability", stable)
    write_json(RESULTS/"structure_choice.json", {"k":int(selected["k"]), "penalty":selected["penalty"],
               "minimum_loss_k":int(best["k"]), "one_se_cutoff":float(best["value_loss"]+best["se"])})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

