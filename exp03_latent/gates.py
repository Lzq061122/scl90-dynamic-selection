"""Finite gate search, risk constraints and paired policy replay."""
import numpy as np
import pandas as pd
from common import STEPS, TARGETS, METRICS, lower_lookup

LOWS = (.001,.003,.006,.01,.015,.02,.03,.04,.06,.08,.10,.14,.18)
HIGHS = (.52,.60,.68,.75,.80,.85,.88,.90,.92,.94,.96,.97,.98,.99)
START = (2,4,6,10)
END = (32,56,90)
JUDGES = (.25,.35,.50)


def replay(p,gate):
    first,cap = gate["first"],gate["cap"]
    valid = (STEPS>=first)&(STEPS<=cap)
    crossing = ((p<=gate["low"])|(p>=gate["high"]))&valid
    crossing[:,STEPS==cap] = True
    i = crossing.argmax(1)
    return p[np.arange(len(p)),i]>=gate["judge"], STEPS[i]


def search(arm,p,rows):
    positive,negative,near = rows.y, ~rows.y, rows.near
    den = np.array([positive.sum(),negative.sum(),near.sum()])
    lookup = [lower_lookup(n) for n in den]
    all_rows = []
    n, width = p.shape
    ids = np.arange(n)
    for start in START:
        valid = STEPS>=start
        downs,ups = {},{}
        for scores,levels,cache,negative_side in ((p,LOWS,downs,True),(p,HIGHS,ups,False)):
            for bound in levels:
                hit = ((scores<=bound) if negative_side else (scores>=bound)) & valid
                cache[bound] = np.where(hit.any(1),hit.argmax(1),width)
        for cap in END:
            end = STEPS.searchsorted(cap)
            for low, left in downs.items():
                for high,right in ups.items():
                    i = np.minimum(np.minimum(left,right),end)
                    terminal_scores = p[ids,i]
                    items = STEPS[i].mean()
                    for judge in JUDGES:
                        pred = terminal_scores>=judge
                        hits = np.array([(pred&positive).sum(),(~pred&negative).sum(),(pred&near).sum()])
                        all_rows.append((arm,start,cap,low,high,judge,items,*(hits/den),
                                        *(t[k] for t,k in zip(lookup,hits))))
    return pd.DataFrame(all_rows,columns=["arm","first","cap","low","high","judge","items",*METRICS,
                                         *["lower_"+s for s in METRICS]])


def pick(frame,target):
    goals = np.array(TARGETS[target])
    points = frame[list(METRICS)].to_numpy()
    lowers = frame[["lower_"+s for s in METRICS]].to_numpy()
    point_gap = np.maximum(goals-points,0).max(1)
    guarded = (lowers>=goals).all(1)
    status = np.where(guarded,0,np.where(point_gap==0,1,2))
    idx = np.lexsort((np.arange(len(frame)),frame["items"].to_numpy(),point_gap,status))[0]
    row = frame.iloc[idx]
    return dict(arm=row.arm, target=target, first=int(row["first"]),cap=int(row.cap),low=float(row.low),
                high=float(row.high),judge=float(row.judge),value_items=float(row["items"]), selection=["guarded","point_only","infeasible"][status[idx]],
                **{s:float(row[s]) for s in (*METRICS,*["lower_"+s for s in METRICS])})


def freeze_winner(gates,target):
    goals = np.array(TARGETS[target])
    options = [g for g in gates if g["target"]==target and not g["arm"].startswith("rule")]
    def key(g):
        gap = np.maximum(0, goals-[g[s] for s in METRICS]).max()
        return (["guarded","point_only","infeasible"].index(g["selection"]),gap,g["value_items"],g["arm"])
    return min(options,key=key)["arm"]

