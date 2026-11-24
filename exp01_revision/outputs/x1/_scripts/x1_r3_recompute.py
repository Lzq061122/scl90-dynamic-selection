"""X1 独立复核（第一批）· R3 部分：用标准 logistic 校准重算 alpha/beta 并对账。

独立实现要点
------------
1. 校准回归用 **sklearn.linear_model.LogisticRegression(penalty=None)** 拟合
   `logit P(Y=1) = a + b*logit(p)`（单特征 + 截距，纯 MLE），不使用 r_metrics_lib.calib_ab 的
   Newton-IRLS 代码路径。若两者结果一致，说明 lib 的实现没有偏离标准定义。
2. 概率由同参同种子的 `exp01_probe.fit_probe` 产生（不重训替代模型），否则无法逐位对账。
3. "校准器是否在评价数据上拟合"用**可执行证据**检验：
   (a) 读码确认 fit 用的索引（`nested_split(cl_tr, ...)` = train 内分区）；
   (b) 复现 platt/isotonic：用 train-calib 分区拟合 → 应用到 val → 在 val 上诊断 alpha/beta，
       与 r3_calibration.csv 的 platt/isotonic 行对账；
   (c) **反证**：把同一个校准器改在 val 上拟合，再在 val 上诊断 —— 若原产物是"在 val 上拟合"，
       则其诊断值必为 (0, 1)；实测远不是 (0,1)，且与 (b) 逐位相符 ⇒ 排除"在评价数据上拟合"。

运行：
    $env:PYTHONPATH = "exp01_intrinsic\\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp01_revision/outputs/x1/_scripts/x1_r3_recompute.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve()
X1 = HERE.parents[1]
REV = HERE.parents[3]
REPO = REV.parent
sys.path.insert(0, str(REPO / "exp01_intrinsic" / "src"))

import exp01_probe as pr                                    # noqa: E402
from exp01 import config, data                              # noqa: E402

SEED = 20261124
BUDGETS = tuple(config.DISTRACTOR_POOL)
ORDERS = ("random", "fixed_high_value", "static_greedy")
MODELS = ("logit", "hgb")
N_REPEATS = config.N_PROBE_REPEATS
N_NESTED = 3
FRAC_CALIB = 0.25
DETAIL = X1 / "_detail"
DETAIL.mkdir(parents=True, exist_ok=True)
R3 = REV / "outputs" / "r3"
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


# ------------------------------------------------------- 独立标准校准（sklearn MLE）
def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def calib_sklearn(p, y):
    """logit P(Y=1) = a + b*logit(p) 的纯 MLE（无惩罚）。返回 (a, b)。"""
    x = logit(p).reshape(-1, 1)
    yy = np.asarray(y).astype(int)
    if yy.min() == yy.max() or yy.size < 5:
        return np.nan, np.nan
    clf = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000, tol=1e-12)
    clf.fit(x, yy)
    return float(clf.intercept_[0]), float(clf.coef_[0, 0])


def apply_calib(p, a, b):
    return 1.0 / (1.0 + np.exp(-(a + b * logit(p))))


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def logloss(p, y, eps=1e-12):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(p, y):
    return pr.auc_fast(np.asarray(p, float), np.asarray(y, float))


def ols_slope(p, y):
    lp = logit(p)
    A = np.column_stack([np.ones_like(lp), lp])
    coef, *_ = np.linalg.lstsq(A, np.asarray(y, float), rcond=None)
    return float(coef[1])


def ols_ref_if_calibrated(p):
    """完全校准时 OLS 斜率的总体值 = Cov(p, logit p)/Var(logit p)。"""
    lp = logit(p)
    p = np.asarray(p, float)
    num = float(np.mean((p - p.mean()) * (lp - lp.mean())))
    den = float(np.mean((lp - lp.mean()) ** 2))
    return num / den if den > 0 else np.nan


def nested_split(keys, frac, seed):
    """与 lib.nested_split 同定义（按 pattern_hash 分组 25/75），此处独立重写。"""
    keys = np.asarray(keys)
    uniq = np.unique(keys)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_cal = max(1, int(round(frac * uniq.size)))
    calib_keys = set(perm[:n_cal].tolist())
    mask = np.array([k in calib_keys for k in keys])
    return np.where(~mask)[0], np.where(mask)[0]


def main():
    ds = data.get_dataset(config.SPLIT_SEED)
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    X_tr, y_tr = ds.X[tr], ds.y[tr]
    X_va, y_va = ds.X[va], ds.y[va].astype(float)
    cl_tr, cl_va = ds.pattern_hash[tr], ds.pattern_hash[va]
    n_va = len(va)

    # 题序（train-only）
    item_auc = np.array([pr.auc_fast(X_tr[:, j].astype(float), y_tr) for j in range(pr.N_ITEMS)])
    strength = np.where(np.isnan(item_auc), 0.5, np.maximum(item_auc, 1 - item_auc))
    hv = [int(j) for j in np.argsort(-strength, kind="stable")]
    sys.path.insert(0, str(config.P3C_SRC))
    from p3c.orders import greedy_order
    gre = [int(i - 1) for i in greedy_order(X_tr, y_tr, k_max=max(BUDGETS),
                                            seed=config.SPLIT_SEED)[0]]

    def keep_for(order, k, n, rep=0, salt=0):
        if order == "full":
            return np.ones((n, pr.N_ITEMS), dtype=bool)
        if order == "fixed_high_value":
            return pr.keep_prefix(hv, k, n)
        if order == "static_greedy":
            return pr.keep_prefix(gre, k, n)
        return pr.keep_random(k, n, np.random.default_rng(SEED + salt + 1000 * rep + k))

    cells = [(o, k) for o in ORDERS for k in BUDGETS] + [("full", 90)]

    # ---- 主探针 ----
    probes = {kind: pr.fit_probe(kind, X_tr, y_tr, SEED) for kind in MODELS}
    log("main probes fitted")
    p_main = {}
    for (o, k) in cells:
        reps = range(N_REPEATS) if o == "random" else range(1)
        for kind in MODELS:
            p_main[(o, k, kind)] = [
                probes[kind].predict(pr.build_state(X_va, keep_for(o, k, n_va, r), check=False))
                for r in reps]

    # ---- 自检：独立 MLE 与标准定义一致（合成数据） ----
    rng = np.random.default_rng(7)
    lp = rng.normal(-1.0, 1.2, 200_000)
    p_syn = 1 / (1 + np.exp(-lp))
    y_syn = (rng.random(lp.size) < 1 / (1 + np.exp(-(0.3 + 0.85 * lp)))).astype(float)
    a_syn, b_syn = calib_sklearn(p_syn, y_syn)
    selftest = dict(true=(0.3, 0.85), est=(a_syn, b_syn),
                    ols_slope=ols_slope(p_syn, y_syn),
                    ols_ref=ols_ref_if_calibrated(p_syn))

    # ---- 主口径（none_fulltrain）逐单元重算 ----
    rows = []
    for (o, k) in cells:
        for kind in MODELS:
            for p in p_main[(o, k, kind)]:
                a, b = calib_sklearn(p, y_va)
                rows.append(dict(order=o, budget=k, model=kind, source="single_rep",
                                 alpha=a, beta=b, brier=brier(p, y_va),
                                 logloss=logloss(p, y_va), auc=auc(p, y_va),
                                 mean_pred=float(np.mean(p)),
                                 ols_slope=ols_slope(p, y_va),
                                 ols_ref=ols_ref_if_calibrated(p)))
    df_single = pd.DataFrame(rows)
    # 逐次平均 → 对应 claimed 的 none_fulltrain（随机题序 5 次平均）
    agg = (df_single.groupby(["order", "budget", "model"], as_index=False)
           [["alpha", "beta", "brier", "logloss", "auc", "mean_pred", "ols_slope", "ols_ref"]]
           .mean())
    agg.to_csv(DETAIL / "x1_r3_main_recomputed.csv", index=False, encoding="utf-8")

    # ---- 嵌套重标定：platt / isotonic（校准器只在 train 内 calib 分区拟合） ----
    recal = {}
    nested_raw = {}
    for rep in range(N_NESTED):
        fit_idx, cal_idx = nested_split(cl_tr, FRAC_CALIB, SEED + 977 * rep)
        y_ca = y_tr[cal_idx]
        for kind in MODELS:
            probe = pr.fit_probe(kind, X_tr[fit_idx], y_tr[fit_idx], SEED + rep, draws=5)
            for (o, k) in cells:
                P_va = probe.predict(pr.build_state(X_va, keep_for(o, k, n_va), check=False))
                P_ca = probe.predict(pr.build_state(
                    X_tr[cal_idx], keep_for(o, k, len(cal_idx), salt=777 + rep * 13), check=False))
                nested_raw.setdefault((o, k, kind), []).append(P_va)
                a_, b_ = calib_sklearn(P_ca, y_ca)
                if np.isfinite(a_) and np.isfinite(b_):
                    recal.setdefault((o, k, kind, "platt"), []).append(apply_calib(P_va, a_, b_))
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(P_ca, y_ca)
                recal.setdefault((o, k, kind, "isotonic"), []).append(
                    np.clip(iso.predict(P_va), 1e-6, 1 - 1e-6))
        log(f"nested rep{rep}: fit={fit_idx.size} calib={cal_idx.size}")

    p_recal = {kk: np.mean(v, axis=0) for kk, v in recal.items()}
    p_nested = {kk: np.mean(v, axis=0) for kk, v in nested_raw.items()}

    rows2 = []
    for (o, k) in cells:
        for kind in MODELS:
            for src, p in (("none_nested", p_nested[(o, k, kind)]),
                           ("platt", p_recal.get((o, k, kind, "platt"))),
                           ("isotonic", p_recal.get((o, k, kind, "isotonic")))):
                if p is None:
                    continue
                a, b = calib_sklearn(p, y_va)
                rows2.append(dict(order=o, budget=k, model=kind, source=src,
                                  alpha=a, beta=b, brier=brier(p, y_va),
                                  logloss=logloss(p, y_va), auc=auc(p, y_va),
                                  mean_pred=float(np.mean(p))))
    df_nest = pd.DataFrame(rows2)
    df_nest.to_csv(DETAIL / "x1_r3_nested_recomputed.csv", index=False, encoding="utf-8")

    # ---- 反证：若把 platt 校准器改在 val 上拟合，val 诊断值必为 (0, 1) ----
    counter = []
    for (o, k) in cells[:6]:
        for kind in MODELS:
            p = p_main[(o, k, kind)][0]
            a_v, b_v = calib_sklearn(p, y_va)          # 在 val 上拟合
            p_fit_val = apply_calib(p, a_v, b_v)
            a_diag, b_diag = calib_sklearn(p_fit_val, y_va)   # 再在 val 上诊断
            p_n_ca = p_recal.get((o, k, kind, "platt"))
            a_legit, b_legit = (calib_sklearn(p_n_ca, y_va) if p_n_ca is not None
                                else (np.nan, np.nan))
            counter.append(dict(order=o, budget=k, model=kind,
                                fit_on_val_alpha=a_diag, fit_on_val_beta=b_diag,
                                legit_alpha=a_legit, legit_beta=b_legit))
    df_ctr = pd.DataFrame(counter)
    df_ctr.to_csv(DETAIL / "x1_r3_counterfactual.csv", index=False, encoding="utf-8")

    # ---- 对账 ----
    claimed = pd.read_csv(R3 / "r3_calibration.csv")
    rec = []
    # (1) none_fulltrain
    sub = claimed[claimed["calibrator"] == "none_fulltrain"]
    for _, c in sub.iterrows():
        m = agg[(agg["order"] == c["order"]) & (agg["budget"] == c["budget"])
                & (agg["model"] == c["model"])]
        if not len(m):
            continue
        m0 = m.iloc[0]
        for col in ("alpha", "beta", "brier", "logloss", "auc"):
            rec.append(dict(source="none_fulltrain", order=c["order"], budget=int(c["budget"]),
                            model=c["model"], metric=col, claimed=float(c[col]),
                            recomputed=float(m0[col]), diff=abs(float(c[col]) - float(m0[col]))))
        for col, mine in (("ols_slope_legacy", m0["ols_slope"]),
                          ("ols_slope_if_calibrated_ref", m0["ols_ref"]),
                          ("mean_pred", m0["mean_pred"])):
            rec.append(dict(source="none_fulltrain", order=c["order"], budget=int(c["budget"]),
                            model=c["model"], metric=col, claimed=float(c[col]),
                            recomputed=float(mine), diff=abs(float(c[col]) - float(mine))))
    # (2) nested sources
    for src in ("none_nested", "platt", "isotonic"):
        sub = claimed[claimed["calibrator"] == src]
        for _, c in sub.iterrows():
            m = df_nest[(df_nest["source"] == src) & (df_nest["order"] == c["order"])
                        & (df_nest["budget"] == c["budget"]) & (df_nest["model"] == c["model"])]
            if not len(m):
                rec.append(dict(source=src, order=c["order"], budget=int(c["budget"]),
                                model=c["model"], metric="__row__", claimed=np.nan,
                                recomputed=np.nan, diff=np.nan))
                continue
            m0 = m.iloc[0]
            for col in ("alpha", "beta", "brier", "logloss", "auc"):
                rec.append(dict(source=src, order=c["order"], budget=int(c["budget"]),
                                model=c["model"], metric=col, claimed=float(c[col]),
                                recomputed=float(m0[col]), diff=abs(float(c[col]) - float(m0[col]))))
    df_rec = pd.DataFrame(rec)
    df_rec.to_csv(DETAIL / "x1_r3_reconcile.csv", index=False, encoding="utf-8")

    summ = dict(
        selftest=selftest,
        n_reconcile_rows=int(df_rec["diff"].notna().sum()),
        reconcile_max_abs_diff=float(df_rec["diff"].max()),
        reconcile_max_by_source={s: float(g["diff"].max())
                                for s, g in df_rec.groupby("source") if g["diff"].notna().any()},
        n_cells_main=int(len(agg)),
        beta_range_main=[float(agg["beta"].min()), float(agg["beta"].max())],
        beta_lt1_fraction_main=float((agg["beta"] < 1).mean()),
        beta_lt1_count_main=int((agg["beta"] < 1).sum()),
        counterfactual_fit_on_val_alpha_max_abs=float(np.nanmax(np.abs(df_ctr["fit_on_val_alpha"]))),
        counterfactual_fit_on_val_beta_max_dev=float(np.nanmax(np.abs(df_ctr["fit_on_val_beta"] - 1))),
        legit_alpha_range=[float(np.nanmin(df_ctr["legit_alpha"])), float(np.nanmax(df_ctr["legit_alpha"]))],
        legit_beta_range=[float(np.nanmin(df_ctr["legit_beta"])), float(np.nanmax(df_ctr["legit_beta"]))],
        ols_vs_ref_max_abs_gap_main=float(np.nanmax(
            np.abs(agg["ols_slope"] - agg["ols_ref"]))),
        ols_ref_range=[float(agg["ols_ref"].min()), float(agg["ols_ref"].max())],
    )
    (DETAIL / "x1_r3_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=2))
    pd.set_option("display.width", 220)
    print("\n== 主口径 beta 逐单元（独立重算） ==")
    print(agg.pivot_table(index=["order", "budget"], columns="model", values="beta").to_string())
    print("\n== 反证表（fit_on_val 应逼近 0/1；legit 应远离 0/1） ==")
    print(df_ctr.to_string(index=False))


if __name__ == "__main__":
    main()
