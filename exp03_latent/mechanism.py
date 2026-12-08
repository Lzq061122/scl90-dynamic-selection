"""Post-freeze structural mechanism probes; rule outcomes never enter pure estimation."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata
from common import CUT, MAIN_FACTORS, MAPPING, save_table
from structure import TEMP, item_weights, loss_from_scores


def correlation(a,b):
    if np.ptp(a)<1e-8 or np.ptp(b)<1e-8:
        return np.nan
    a,b = a-a.mean(),b-b.mean()
    return float(a@b / max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))


def interpret(model,rows):
    x,y = rows.x,rows.y
    z = model.logits(x)
    w = item_weights(model)
    raw = x.astype(float) @ MAPPING
    raw[:,1] = (x>0).sum(1)
    names = ["total","nonzero",*MAIN_FACTORS]
    controls = np.column_stack((np.ones(len(y)),rankdata(raw[:,0]),rankdata(raw[:,1])))
    def adjusted(v):
        r = rankdata(v)
        return r-controls@np.linalg.lstsq(controls,r,rcond=None)[0]
    label = np.array([next((n for n,m in zip(MAIN_FACTORS,MAPPING[i,2:]) if m),"additional") for i in range(90)])
    original_loss = loss_from_scores(z,y)
    main = TEMP*logsumexp(z/TEMP,axis=1)>=0
    winner = z.argmax(1)
    weights, directions, relations, contexts = [],[],[],[]
    for d in range(z.shape[1]):
        score = z[:,d]
        active = score>=0
        won = winner==d
        dropped = np.delete(z,d,axis=1)
        if dropped.shape[1]:
            new_loss = loss_from_scores(dropped,y)
            new_prediction = TEMP*logsumexp(dropped/TEMP,axis=1)>=0
            loss_delta = float((new_loss-original_loss).mean())
        else:
            new_prediction = np.zeros(len(y),bool)
            loss_delta = None
        ordered = np.argsort(-w[:,d],kind="stable")
        mass = w[:,d].sum()
        total = max(mass,1e-12)
        ordered = ordered[w[ordered,d]>1e-12]
        for j in range(90):
            weights.append(dict(direction=d+1,item=j+1,factor=label[j],score_weight=model.w[j,d],
                                nonzero_weight=model.w[j+90,d],first_step_weight=w[j,d],weight_share=w[j,d]/total))
        for j,n in enumerate(names):
            truth = rows.cond[:,j]
            union = (active|truth).sum()
            relations.append(dict(direction=d+1,condition=n,condition_n=int(truth.sum()),active_n=int(active.sum()),
                        both_n=int((active&truth).sum()),active_precision=(active&truth).sum()/max(1,active.sum()),
                        active_recall=(active&truth).sum()/max(1,truth.sum()),jaccard=(active&truth).sum()/max(1,union),
                        spearman=correlation(rankdata(score),rankdata(raw[:,j])),
                        partial_spearman=correlation(adjusted(score),adjusted(raw[:,j])) if j>=2 else np.nan))
        shares = {n:w[label==n,d].sum()/total for n in np.unique(label)}
        strongest = max(shares,key=shares.get) if mass>1e-12 else None
        directions.append(dict(direction=d+1,bias=model.b[d],active_n=int(active.sum()),winner_pos=int((won&y).sum()),
                      winner_near=int((won&rows.near).sum()), positive_n=int(y.sum()),winner_pos_share=(won&y).sum()/y.sum(),
                      ablation_lost_tp=int((main&~new_prediction&y).sum()),ablation_prevented_fp=int((main&~new_prediction&~y).sum()),
                      ablation_lost_near=int((main&~new_prediction&rows.near).sum()),ablation_logloss_delta=loss_delta,
                      nonzero_item_weights=len(ordered),top_factor=strongest,top_factor_mass=shares.get(strongest,np.nan),
                      top_items=" ".join(map(str,ordered[:10]+1))))
        for mask,name in [(~y,"R0_negative"),(y&~rows.near,"nonboundary_positive"),(rows.near,"boundary_positive"),
                          (raw[:,0]<35,"total_under_35"),((raw[:,0]>=35)&(raw[:,0]<70),"total_35_to_69"),
                          (raw[:,0]>=70,"total_at_least_70")]:
            contexts.append(dict(direction=d+1,stratum=name,n=int(mask.sum()),active_n=int((mask&active).sum()),
                                 win_n=int((mask&won).sum()),mean_logit=float(score[mask].mean()) if mask.any() else np.nan))
    save_table("direction_weights",weights)
    save_table("direction_summary",directions)
    save_table("condition_alignment",relations)
    save_table("activation_context",contexts)

