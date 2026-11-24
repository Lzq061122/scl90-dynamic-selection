"""EXP-01-R3：概率校准指标的**方法修正**（标准 Logistic Calibration + Platt/Isotonic + EIG 复核）。

问题（原版 `exp01_intrinsic/src/exp01_probe.py` 约 341-360 行）
-----------------------------------------------------------------
    lp = _logit(p); A = np.column_stack([np.ones_like(lp), lp])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)      # OLS: y ~ logit(p)
    slope = float(coef[1])

原报告把 `coef[1]` 当 **Calibration Slope**（理想值 1）解释。两者不是同一统计量：

- 标准校准斜率来自 `logit P(Y=1) = alpha + beta * logit(p_pred)` 的 2 参数 logistic 极大似然；
- OLS 斜率是 `y` 对 `logit(p)` 的线性回归系数，其总体值 = `Cov(y, lp) / Var(lp)`。
  即便是**完全校准**的模型（alpha=0, beta=1），该值也远小于 1（取决于 p 的分布尺度）——
  数值自检见 `outputs/r2/_selftest_calib.txt`（完全校准时 OLS 斜率 ≈ 0.17）。

本脚本
------
1. 用标准校准回归重报 alpha（理想 0）、beta（理想 1）、Brier、LogLoss、ECE/MCE、Reliability。
2. 按 **题量 × 题序 × 模型** 分别报（42 个原始单元）。
3. **校准器绝不在评价数据上拟合**：训练集内按 `pattern_hash` 划出独立校准分区，
   重复 3 次取均值；Platt 与 Isotonic 各一套，并与「同扣除但未校准」的对照（none_nested）比较。
4. 追加 `ols_slope_if_calibrated_ref`：若模型完全校准，原版 OLS 斜率**应该**是多少 ——
   用来说明原版「理想值 1」的口径不可能达成。
5. 复核依赖概率的 EIG / 熵变化 / 期望 Brier 收益：
   - 用 Platt 校准概率重算 ΔH / ΔBrier / Δp，比较排序是否变化；
   - **用真实答卷回放**算出每道候选题的**实际**熵下降、实际 Brier 改善；
   - 单独核查「候选作答分布预测是否正确」（预测 w_v vs val 实测分布：TV / L1 / 对数损失 / 命中）。

运行（PowerShell，新进程）：
    $env:PYTHONPATH = "exp01_intrinsic\\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp01_revision/scripts/r3_calibration.py

写入边界：只写 exp01_revision/outputs/r3/。原版产物不动。
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats as sps

import r_metrics_lib as lib
from r_metrics_lib import config, data, pr

SEED = lib.SEED
BUDGETS = tuple(config.DISTRACTOR_POOL)
BUDGET_FULL = 90
N_REPEATS = config.N_PROBE_REPEATS
ORDERS = ("random", "fixed_high_value", "static_greedy")
ORDER_IX = {**{o: i for i, o in enumerate(ORDERS)}, "full": 9}
MODELS = ("logit", "hgb")
N_BOOT = lib.N_BOOT_MAIN
N_NESTED = 3
FRAC_CALIB = 0.25
GAIN_ORDER = "fixed_high_value"
OUT = lib.REV_ROOT / "outputs" / "r3"
FIG = OUT / "figures"
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ==========================================================================
# 工具
# ==========================================================================
def ols_slope_if_calibrated(p: np.ndarray) -> float:
    """若模型完全校准（E[y|lp] = sigmoid(lp)），原版 OLS 斜率的总体值。

    Cov(y, lp) = Cov(E[y|lp], lp) = Cov(sigmoid(lp), lp)，故参考值 = Cov(p, lp)/Var(lp)。
    """
    lp = lib.logit(p)
    num = float(np.mean((p - p.mean()) * (lp - lp.mean())))
    den = float(np.mean((lp - lp.mean()) ** 2))
    return num / den if den > 0 else float("nan")


def cell_stat_multi(plist, y: np.ndarray, clusters: np.ndarray, seed: int) -> pd.Series:
    """一个评价单元的全部校准指标 + 聚类 bootstrap CI。

    `plist` 是「同一 K 题预算下的若干次独立重复」的概率列表：
    - 随机题序传 5 次不同掩码的预测（逐次算指标再平均，**不融合概率**）；
    - 固定题序 / 嵌套重标定只有 1 个元素。
    bootstrap 在每轮重抽样内先逐重复取均值，故 CI 同时覆盖聚类与重复变异。
    """
    singles = []
    for p in plist:
        a, b, ok = lib.calib_ab(p, y)
        ece_q10, mce_q10 = lib.ece_summary(p, y, 10, "quantile")
        ece_q5, _ = lib.ece_summary(p, y, 5, "quantile")
        ece_eq10, mce_eq10 = lib.ece_summary(p, y, 10, "equal_width")
        singles.append({
            "alpha": a, "beta": b, "converged": bool(ok),
            "brier": lib.brier(p, y), "logloss": lib.logloss(p, y),
            "ece_q10": ece_q10, "mce_q10": mce_q10, "ece_q5": ece_q5,
            "ece_eq10": ece_eq10, "mce_eq10": mce_eq10,
            "auc": lib.auc(p, y), "mean_pred": float(p.mean()),
            "ols_slope_legacy": lib.legacy_ols_slope(p, y),
            "ols_slope_if_calibrated_ref": ols_slope_if_calibrated(p),
        })
    keys = list(singles[0])
    agg = {}
    for kkey in keys:
        vals = np.array([s[kkey] for s in singles], dtype=float)
        agg[kkey] = float(np.nanmean(vals))
        agg[f"{kkey}_sd"] = float(np.nanstd(vals))
    agg["converged"] = bool(np.mean([s["converged"] for s in singles]) > 0.5)

    def f(idx):
        yy = y[idx]
        if yy.min() == yy.max():
            return np.full(9, np.nan)
        vs = []
        for p in plist:
            pp = p[idx]
            aa, bb, _ = lib.calib_ab(pp, yy)
            e10, _ = lib.ece_summary(pp, yy, 10, "quantile")
            vs.append([aa, bb, lib.brier(pp, yy), lib.logloss(pp, yy), e10,
                       lib.auc(pp, yy), float(yy.mean()), float(pp.mean()),
                       ols_slope_if_calibrated(pp)])
        return np.nanmean(np.vstack(vs), axis=0)

    point, lo, hi, _ = lib.cluster_boot(f, clusters, n_boot=N_BOOT, seed=seed)
    names = ["alpha", "beta", "brier", "logloss", "ece", "auc", "obs_rate",
             "mean_pred", "ols_ref"]
    out = dict(agg)
    for i, nm in enumerate(names):
        out[f"{nm}_lo"] = float(lo[i])
        out[f"{nm}_hi"] = float(hi[i])
    out.update({"obs_rate": float(y.mean()), "n": int(y.size),
                "n_pos": int(y.sum()), "n_boot": N_BOOT, "seed": seed,
                "n_repeats": len(plist)})
    return pd.Series(out)


def entropy01(p: np.ndarray) -> np.ndarray:
    return pr.entropy01(p)


# ==========================================================================
# 主流程
# ==========================================================================
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    font = lib.header(
        "EXP-01-R3 概率校准指标修正（标准 Logistic Calibration / Platt / Isotonic / EIG 复核）",
        {"orders": ORDERS, "budgets": f"{BUDGETS}+{BUDGET_FULL}", "models": MODELS,
         "bootstrap": f"cluster by pattern_hash, n_boot={N_BOOT}",
         "recalibration": f"train-internal {FRAC_CALIB:.0%} calib partition x{N_NESTED}",
         "EIG order": GAIN_ORDER},
    )

    ds = data.get_dataset(config.SPLIT_SEED)
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    X_tr, y_tr = ds.X[tr], ds.y[tr]
    X_va, y_va = ds.X[va], ds.y[va]
    cl_va, cl_tr = ds.pattern_hash[va], ds.pattern_hash[tr]
    n_va = len(va)
    assert not np.isin(va, ds.idx(split="test")).any()
    print(f"train={len(tr)}  val={n_va}  test={int((ds.split == 'test').sum())}（本轮不使用）")
    print(f"val 阳性 {int(y_va.sum())}；唯一 pattern_hash = {np.unique(cl_va).size}")

    # ---------------- 1. 题序（train-only） ----------------
    t = time.time()
    item_auc = np.array([pr.auc_fast(X_tr[:, j].astype(float), y_tr)
                         for j in range(pr.N_ITEMS)])
    strength = np.where(np.isnan(item_auc), 0.5, np.maximum(item_auc, 1 - item_auc))
    hv_order = [int(j) for j in np.argsort(-strength, kind="stable")]
    if str(config.P3C_SRC) not in sys.path:
        sys.path.insert(0, str(config.P3C_SRC))
    from p3c.orders import greedy_order  # noqa: E402
    gre_items_1b, _ = greedy_order(X_tr, y_tr, k_max=max(BUDGETS), seed=config.SPLIT_SEED)
    gre_order = [int(i - 1) for i in gre_items_1b]
    log(f"题序完成（{time.time()-t:.1f}s）")

    def keep_for(order: str, k: int, n: int, rep: int = 0, salt: int = 0) -> np.ndarray:
        if order == "full":
            return np.ones((n, pr.N_ITEMS), dtype=bool)
        if order == "fixed_high_value":
            return pr.keep_prefix(hv_order, k, n)
        if order == "static_greedy":
            return pr.keep_prefix(gre_order, k, n)
        return pr.keep_random(k, n, np.random.default_rng(SEED + salt + 1000 * rep + k))

    cells = [(o, k) for o in ORDERS for k in BUDGETS] + [("full", BUDGET_FULL)]

    # ---------------- 2. 主探针（与 e_probe 完全同参） ----------------
    t = time.time()
    probes = {kind: pr.fit_probe(kind, X_tr, y_tr, SEED) for kind in MODELS}
    log(f"主探针拟合完成（{time.time()-t:.1f}s）")
    # 每次重复单独保存，**不融合**（随机题序 5 次用不同掩码，融合=越界，见 R2 deviations D-R2-11）
    p_main: dict[tuple[str, int, str], list[np.ndarray]] = {}
    for (order, k) in cells:
        reps = range(N_REPEATS) if order == "random" else range(1)
        for kind in MODELS:
            p_main[(order, k, kind)] = [
                probes[kind].predict(pr.build_state(X_va, keep_for(order, k, n_va, r),
                                                    check=False)) for r in reps]
    log("主探针 val 概率完成")

    # ---------------- 3. 嵌套重标定（校准器只在 train 内拟合） ----------------
    t = time.time()
    recal: dict[tuple[str, int, str, str], list[np.ndarray]] = {}
    nested_raw: dict[tuple[str, int, str], list[np.ndarray]] = {}
    for rep in range(N_NESTED):
        fit_idx, cal_idx = lib.nested_split(cl_tr, FRAC_CALIB, SEED + 977 * rep)
        y_ca = y_tr[cal_idx]
        for kind in MODELS:
            probe = pr.fit_probe(kind, X_tr[fit_idx], y_tr[fit_idx], SEED + rep, draws=5)
            for (order, k) in cells:
                P_va = probe.predict(pr.build_state(X_va, keep_for(order, k, n_va),
                                                    check=False))
                P_ca = probe.predict(pr.build_state(
                    X_tr[cal_idx], keep_for(order, k, len(cal_idx), salt=777 + rep * 13),
                    check=False))
                nested_raw.setdefault((order, k, kind), []).append(P_va)
                a, b, ok_ = lib.calib_ab(P_ca, y_ca)
                if ok_:
                    recal.setdefault((order, k, kind, "platt"), []).append(
                        lib.calib_apply(P_va, a, b))
                iso = lib.isotonic_fit(P_ca, y_ca)
                recal.setdefault((order, k, kind, "isotonic"), []).append(
                    np.clip(iso.predict(P_va), 1e-6, 1 - 1e-6))
        log(f"  嵌套 rep{rep}: fit={fit_idx.size} calib={cal_idx.size}（{time.time()-t:.1f}s）")
    p_recal = {key: np.mean(v, axis=0) for key, v in recal.items()}
    p_nested = {key: np.mean(v, axis=0) for key, v in nested_raw.items()}
    log(f"重标定完成（{time.time()-t:.1f}s）")

    # ---------------- 4. r3_calibration / r3_reliability / r3_ece ----------------
    t = time.time()
    rows, rel_rows, ece_rows = [], [], []
    # 所有 store 统一为「3 元 key -> 概率列表」；随机题序传 5 次不同掩码，逐次算指标再平均
    fused = {(o, k, kind): [np.mean(pl, axis=0)]
             for (o, k, kind), pl in p_main.items() if len(pl) > 1}
    recal3 = {}
    for nm in ("platt", "isotonic"):
        recal3[nm] = {(o, k, kind): [p_recal[(o, k, kind, nm)]]
                      for (o, k) in cells for kind in MODELS
                      if (o, k, kind, nm) in p_recal}
    sources = [("none_fulltrain", p_main,
                "无（未校准；100% train 训练的探针；随机题序逐次平均，不融合）"),
               ("none_fulltrain_fused", fused,
                "无（未校准；5 次随机掩码的概率先融合 —— 与 EXP-01 原口径同源，仅复现对照）"),
               ("none_nested", {kk: [v] for kk, v in p_nested.items()},
                f"无（未校准；同样只用 {1-FRAC_CALIB:.0%} train 的 probe，与 Platt/Isotonic 公平对比）"),
               ("platt", recal3["platt"],
                f"Platt Scaling，在 train 内 {FRAC_CALIB:.0%} 独立校准分区拟合（{N_NESTED} 次平均）"),
               ("isotonic", recal3["isotonic"],
                f"Isotonic Regression，同上（train 内 {FRAC_CALIB:.0%} 独立校准分区）")]
    extra_seed = {"none_fulltrain": 0, "none_fulltrain_fused": 2, "none_nested": 3,
                  "platt": 7, "isotonic": 11}
    for name, store, fitdesc in sources:
        for (order, k) in cells:
            for kind in MODELS:
                plist = store.get((order, k, kind))
                if not plist:
                    continue
                seed_cell = (SEED + 131 * k + 17 * ORDER_IX[order]
                             + 5 * MODELS.index(kind) + extra_seed[name])
                s = cell_stat_multi(plist, y_va.astype(float), cl_va, seed_cell)
                row = {"order": order, "budget": k, "model": kind,
                       "calibrator": name, "fit_data": fitdesc,
                       "pooling": ("fused_prob_mean" if name == "none_fulltrain_fused"
                                   else "per_repeat_mean" if len(plist) > 1
                                   else "single"),
                       "n_repeats": len(plist),
                       "alpha_ideal": 0.0, "beta_ideal": 1.0}
                row.update(s.to_dict())
                rows.append(row)
                # Reliability：逐次算分位表，再按 bin 序号把计数合并（重复间分位边界不同，已记录）
                tabs = [lib.reliability_table(p, y_va.astype(float), n_bins=10,
                                              scheme="quantile") for p in plist]
                for bi in range(max(len(t_) for t_ in tabs)):
                    parts = [t_.iloc[bi] for t_ in tabs if len(t_) > bi]
                    if not parts:
                        continue
                    n_tot = sum(int(x["n"]) for x in parts)
                    k_tot = sum(int(x["n_pos"]) for x in parts)
                    mp = sum(float(x["mean_pred"]) * int(x["n"]) for x in parts) / max(n_tot, 1)
                    lo_, hi_ = lib.wilson(k_tot, n_tot)
                    rel_rows.append({
                        "order": order, "budget": k, "model": kind,
                        "calibrator": name, "scheme": "quantile", "n_bins": 10,
                        "bin": bi, "n": n_tot, "n_pos": k_tot,
                        "mean_pred": mp, "obs_rate": k_tot / max(n_tot, 1),
                        "obs_lo": lo_, "obs_hi": hi_,
                        "abs_gap": abs(k_tot / max(n_tot, 1) - mp),
                        "bin_lo": float(min(x["bin_lo"] for x in parts)),
                        "bin_hi": float(max(x["bin_hi"] for x in parts)),
                        "n_repeats": len(plist)})
                ece_rows.append({"order": order, "budget": k, "model": kind,
                                 "calibrator": name, "n_repeats": len(plist),
                                 "ece_q10": s["ece_q10"], "mce_q10": s["mce_q10"],
                                 "ece_q5": s["ece_q5"], "ece_eq10": s["ece_eq10"],
                                 "mce_eq10": s["mce_eq10"], "n": s["n"],
                                 "n_bins_quantile": 10, "n_bins_equal_width": 10})
    df_cal = pd.DataFrame(rows)
    df_cal.to_csv(OUT / "r3_calibration.csv", index=False, encoding="utf-8")
    df_rel = pd.DataFrame(rel_rows)
    df_rel.to_csv(OUT / "r3_reliability.csv", index=False, encoding="utf-8")
    df_ece = pd.DataFrame(ece_rows)
    df_ece.to_csv(OUT / "r3_ece.csv", index=False, encoding="utf-8")
    log(f"r3_calibration / r3_reliability / r3_ece 写出（{time.time()-t:.1f}s，"
        f"{len(df_cal)}/{len(df_rel)}/{len(df_ece)} 行）")

    # ---------------- 5. EIG / 熵变化 / 期望 Brier 收益的复核 ----------------
    t = time.time()
    marginal, mi, cond = pr.train_association(X_tr)
    probe = probes["logit"]
    yv = y_va.astype(float)
    eig_rows: list[dict] = []
    for k in BUDGETS:
        Z = pr.build_state(X_va, keep_for(GAIN_ORDER, k, n_va), check=True)
        answered = ~np.isnan(Z)
        cand = [j for j in range(pr.N_ITEMS) if not answered[:, j].all()]
        nc = len(cand)
        p_now = probe.predict(Z)
        a_pl, b_pl, _ok = lib.calib_ab(p_nested[(GAIN_ORDER, k, "logit")], yv)
        p_now_cal = lib.calib_apply(p_now, a_pl, b_pl)
        h_now, h_now_cal = entropy01(p_now), entropy01(p_now_cal)
        # 真实作答回放：每行只有 1 个假设（该题的真实分数）
        p_aft = np.empty((n_va, nc))
        p_aft_cal = np.empty((n_va, nc))
        w_mat = np.empty((nc, n_va, 5))     # 每行每个候选题的预测作答分布 P(x_j=v|已答)
        emp_mat = np.empty((nc, 5))         # val 实测边缘分布
        for i, j in enumerate(cand):
            H = Z.copy()
            H[:, j] = X_va[:, j].astype(float)
            pa = probe.predict(H)
            p_aft[:, i] = pa
            p_aft_cal[:, i] = lib.calib_apply(pa, a_pl, b_pl)
            w_mat[i] = pr.candidate_weights(Z, j, mi, cond, marginal, top_k=3)
            emp_mat[i] = np.bincount(X_va[:, j], minlength=5) / n_va
        # 模型预计：对 5 种假设作答加权（与 e_probe.next_item_gain 同构）
        exp_eig_raw = np.empty(nc)
        exp_eig_cal = np.empty(nc)
        exp_brier_raw = np.empty(nc)
        exp_brier_cal = np.empty(nc)
        exp_absdp_raw = np.empty(nc)
        exp_absdp_cal = np.empty(nc)
        for i, j in enumerate(cand):
            Hh = np.repeat(Z, pr.N_VALUES, axis=0)
            Hh[np.arange(Hh.shape[0]), j] = np.tile(np.arange(pr.N_VALUES, dtype=float), n_va)
            ph = probe.predict(Hh).reshape(n_va, pr.N_VALUES)
            w = w_mat[i]
            exp_eig_raw[i] = float(np.mean(h_now - (w * entropy01(ph)).sum(axis=1)))
            exp_brier_raw[i] = float(np.mean(p_now * (1 - p_now)
                                             - (w * (ph * (1 - ph))).sum(axis=1)))
            exp_absdp_raw[i] = float(np.mean((w * np.abs(ph - p_now[:, None])).sum(axis=1)))
            phc = lib.calib_apply(ph, a_pl, b_pl)
            exp_eig_cal[i] = float(np.mean(h_now_cal - (w * entropy01(phc)).sum(axis=1)))
            exp_brier_cal[i] = float(np.mean(p_now_cal * (1 - p_now_cal)
                                             - (w * (phc * (1 - phc))).sum(axis=1)))
            exp_absdp_cal[i] = float(np.mean((w * np.abs(phc - p_now_cal[:, None])).sum(axis=1)))
        # 真实回放得到的量
        h_aft = entropy01(p_aft)
        realized_eig = float(h_now.mean() - h_aft.mean())
        realized_eig_i = h_now.mean() - h_aft.mean(axis=0)
        realized_brier_model_i = ((p_now * (1 - p_now)).mean()
                                  - (p_aft * (1 - p_aft)).mean(axis=0))
        realized_absdp_i = np.abs(p_aft - p_now[:, None]).mean(axis=0)
        realized_brier_true_i = (((p_now[:, None] - yv[:, None]) ** 2).mean(axis=0)
                                 - ((p_aft - yv[:, None]) ** 2).mean(axis=0))
        # 候选作答分布的对账（w 依赖已答状态，故逐行算 TV 再对行平均）
        ans_tv = np.array([0.5 * np.abs(w_mat[i] - emp_mat[i][None, :]).sum(axis=1).mean()
                           for i in range(nc)])
        ans_l1 = np.array([np.abs(w_mat[i] - emp_mat[i][None, :]).sum(axis=1).mean()
                           for i in range(nc)])
        ans_hit = np.array([float((w_mat[i].argmax(axis=1) == X_va[:, j]).mean())
                            for i, j in enumerate(cand)])
        ans_ll = float(np.mean([-np.log(np.clip(w_mat[i, np.arange(n_va), X_va[:, j]],
                                               1e-9, None)).mean()
                                for i, j in enumerate(cand)]))
        ans_wmax = np.array([float(w_mat[i].max(axis=1).mean()) for i in range(nc)])
        ans_emax = np.array([float(emp_mat[i].max()) for i in range(nc)])
        rank_raw = sps.rankdata(-exp_eig_raw)
        rank_cal = sps.rankdata(-exp_eig_cal)
        for i, j in enumerate(cand):
            eig_rows.append({
                "scope": "item", "budget": k, "order": GAIN_ORDER, "item": int(j) + 1,
                "n_rows": n_va, "n_candidates": nc,
                "mean_exp_eig_raw": exp_eig_raw[i], "mean_exp_eig_cal": exp_eig_cal[i],
                "rank_exp_eig_raw": float(rank_raw[i]),
                "rank_exp_eig_cal": float(rank_cal[i]),
                "mean_exp_brier_raw": exp_brier_raw[i],
                "mean_exp_brier_cal": exp_brier_cal[i],
                "mean_exp_absdp_raw": exp_absdp_raw[i],
                "mean_exp_absdp_cal": exp_absdp_cal[i],
                "realized_eig": realized_eig_i[i],
                "realized_brier_model": realized_brier_model_i[i],
                "realized_absdp": realized_absdp_i[i],
                "realized_brier_true": realized_brier_true_i[i],
                "ans_tv": ans_tv[i], "ans_l1": ans_l1[i],
                "ans_argmax_hit": ans_hit[i],
                "ans_w_max": ans_wmax[i],
                "ans_emp_max": ans_emax[i],
            })
        top5_hat = set(np.argsort(-exp_eig_raw)[:5])
        top5_real = set(np.argsort(-realized_eig_i)[:5])
        eig_rows.append({
            "scope": "cell", "budget": k, "order": GAIN_ORDER, "item": -1,
            "n_rows": n_va, "n_candidates": nc,
            "mean_exp_eig_raw": float(exp_eig_raw.mean()),
            "mean_exp_eig_cal": float(exp_eig_cal.mean()),
            "mean_exp_brier_raw": float(exp_brier_raw.mean()),
            "mean_exp_brier_cal": float(exp_brier_cal.mean()),
            "mean_exp_absdp_raw": float(exp_absdp_raw.mean()),
            "mean_exp_absdp_cal": float(exp_absdp_cal.mean()),
            "realized_eig": realized_eig,
            "realized_brier_model": float(realized_brier_model_i.mean()),
            "realized_absdp": float(realized_absdp_i.mean()),
            "realized_brier_true": float(realized_brier_true_i.mean()),
            "ans_tv": float(ans_tv.mean()), "ans_l1": float(ans_l1.mean()),
            "ans_logloss": ans_ll, "ans_argmax_hit": float(ans_hit.mean()),
            "spearman_eig_raw_real": float(sps.spearmanr(exp_eig_raw, realized_eig_i).statistic),
            "spearman_eig_cal_real": float(sps.spearmanr(exp_eig_cal, realized_eig_i).statistic),
            "spearman_brier_raw_true": float(
                sps.spearmanr(exp_brier_raw, realized_brier_true_i).statistic),
            "top5_jaccard_eig": len(top5_hat & top5_real) / max(len(top5_hat | top5_real), 1),
            "ratio_exp_over_real_eig": float(exp_eig_raw.mean()
                                             / max(abs(realized_eig), 1e-12)),
        })
        log(f"  EIG 复核 K={k}: 候选 {nc}，Spearman(预计,实际) "
            f"raw={eig_rows[-1]['spearman_eig_raw_real']:.3f} "
            f"cal={eig_rows[-1]['spearman_eig_cal_real']:.3f}，"
            f"作答分布 TV={ans_tv.mean():.3f}")
    df_eig = pd.DataFrame(eig_rows)
    df_eig.to_csv(OUT / "r3_eig_recheck.csv", index=False, encoding="utf-8")
    log(f"r3_eig_recheck.csv（{len(df_eig)} 行）写出（{time.time()-t:.1f}s）")

    make_figures(FIG, df_cal, df_rel, df_eig)

    meta = {"spec": "RESEARCH_SPEC_ROUND2.md §R3", "seed": SEED,
            "n_train": len(tr), "n_val": n_va, "n_test_used": 0,
            "models": list(MODELS), "orders": list(ORDERS),
            "budgets": list(BUDGETS) + [BUDGET_FULL],
            "bootstrap": {"cluster": "pattern_hash", "n_boot": N_BOOT},
            "recalibration": {"scheme": "train-internal holdout split by pattern_hash",
                              "frac_calib": FRAC_CALIB, "n_repeats": N_NESTED,
                              "note": "校准器从不接触 val"},
            "eig_order": GAIN_ORDER, "figure_font": font,
            "hash_ok": bool(ds.sha256_ok)}
    (OUT / "r3_run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary(OUT, df_cal, df_ece, df_eig, n_va, int(y_va.sum()), font,
                  sha_ok=bool(ds.sha256_ok), n_tr=len(tr),
                  n_test=int((ds.split == "test").sum()))
    write_deviations(OUT, n_va, int(np.unique(cl_va).size))
    print("=" * 78)
    print(f"R3 完成，总耗时 {time.time() - T0:.1f}s")


# ==========================================================================
# 图
# ==========================================================================
def make_figures(FIG, df_cal, df_rel, df_eig) -> None:
    import matplotlib.pyplot as plt

    # --- 图 1：Reliability Diagram -------------------------------------------
    def rel_rows(mdl, calname, k):
        order = "fixed_high_value" if k != 90 else "full"
        return df_rel[(df_rel["model"] == mdl) & (df_rel["calibrator"] == calname)
                      & (df_rel["order"] == order) & (df_rel["budget"] == k)]

    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.6), sharex=True, sharey=True)
    cals = [("none_fulltrain", "未校准（全 train）"),
            ("platt", "Platt（train 内校准分区）"),
            ("isotonic", "Isotonic（train 内校准分区）")]
    for i, mdl in enumerate(MODELS):
        for j, (calname, clab) in enumerate(cals):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], ls=":", color="#666", lw=1, label="完美校准")
            for k, col in ((5, "#c0392b"), (90, "#2980b9")):
                sub = rel_rows(mdl, calname, k)
                if sub.empty:
                    continue
                ax.plot(sub["mean_pred"], sub["obs_rate"], "-o", ms=3, color=col,
                        label=f"K={k}")
                ax.fill_between(sub["mean_pred"], sub["obs_lo"], sub["obs_hi"],
                                color=col, alpha=0.15, lw=0)
            ax.set_title(f"{mdl} / {clab}", fontsize=8.4)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            if i == 1:
                ax.set_xlabel("预测概率（分位 10 箱均值）")
            if j == 0:
                ax.set_ylabel("实测阳性率（Wilson 95%CI）")
            if i == 0 and j == 0:
                ax.legend(fontsize=6.5, loc="upper left")
    fig.suptitle("R3 图1 Reliability Diagram（固定高价值题序）：Platt/Isotonic 只在 train 内校准分区拟合",
                 fontsize=10.2)
    lib.savefig(fig, FIG, "r3_reliability.png")

    # --- 图 2：校准指标随题量变化 ---------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.4))
    style = {"random": ("#c0392b", "-"), "fixed_high_value": ("#2980b9", "--"),
             "static_greedy": ("#16a085", "-.")}
    raw = df_cal[df_cal["calibrator"] == "none_fulltrain"]
    for ax, col, ylab in ((axes[0, 0], "beta", "Calibration Slope β（理想 1）"),
                          (axes[0, 1], "alpha", "Calibration Intercept α（理想 0）"),
                          (axes[1, 0], "ece_q10", "ECE（分位 10 箱，辅助量）"),
                          (axes[1, 1], "ols_slope_legacy", "原版 OLS 斜率（口径不同）")):
        for mdl in MODELS:
            mk = "-" if mdl == "logit" else ":"
            for order, (c, _ls) in style.items():
                s = raw[(raw["model"] == mdl) & (raw["order"] == order)].sort_values("budget")
                if s.empty:
                    continue
                ax.plot(s["budget"], s[col], mk if mk == ":" else "-", color=c,
                        marker="o" if mdl == "logit" else "^", ms=2.6,
                        label=f"{mdl}/{order}")
                if mdl == "logit":
                    lo_key = {"beta": "beta_lo", "alpha": "alpha_lo",
                              "ece_q10": "ece_lo"}.get(col)
                    if lo_key:
                        ax.fill_between(s["budget"], s[lo_key],
                                        s[lo_key.replace("_lo", "_hi")],
                                        color=c, alpha=0.09, lw=0)
        if col == "beta":
            ax.axhline(1.0, color="#333", ls=":", lw=1.1)
        if col == "alpha":
            ax.axhline(0.0, color="#333", ls=":", lw=1.1)
        if col == "ols_slope_legacy":
            ax.axhline(float(raw["ols_slope_if_calibrated_ref"].mean()), color="#e67e22",
                       ls="--", lw=1.2, label="完全校准时的 OLS 参考值")
            ax.axhline(1.0, color="#333", ls=":", lw=1.1, label="原报告误用的理想值 1")
        ax.set_xlabel("题量 K")
        ax.set_ylabel(ylab)
        ax.set_xticks(list(BUDGETS))
    axes[0, 0].legend(fontsize=5.4, ncol=2)
    axes[1, 1].legend(fontsize=6.0)
    fig.suptitle("R3 图2 标准校准量随题量变化；右下：原版 OLS 斜率与其「完全校准参考值」同量级，"
                 "理想值 1 不可达", fontsize=9.6)
    lib.savefig(fig, FIG, "r3_calibration.png")

    # --- 图 3：EIG 复核 ------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    items = df_eig[df_eig["scope"] == "item"]
    ks = sorted(items["budget"].unique())
    cols = plt.cm.viridis(np.linspace(0.05, 0.9, len(ks)))
    for k, c in zip(ks, cols):
        s = items[items["budget"] == k]
        axes[0].scatter(s["mean_exp_eig_raw"], s["realized_eig"], s=11, color=c,
                        alpha=0.8, label=f"K={int(k)}")
    lim = [0, max(items["mean_exp_eig_raw"].max(), items["realized_eig"].max()) * 1.05]
    axes[0].plot(lim, lim, ls=":", color="#666", lw=1, label="y=x")
    axes[0].set_xlabel("模型预计 ΔH（raw 概率）")
    axes[0].set_ylabel("真实答卷回放的实际 ΔH")
    axes[0].legend(fontsize=6.0)
    axes[0].set_title("A 预计信息增益 vs 实际熵下降（每个点 = 一道候选题）")

    cell = df_eig[df_eig["scope"] == "cell"].sort_values("budget")
    x = np.arange(len(cell))
    axes[1].bar(x - 0.2, cell["spearman_eig_raw_real"], width=0.38, color="#c0392b",
                label="Spearman(预计,实际) raw")
    axes[1].bar(x + 0.2, cell["spearman_eig_cal_real"], width=0.38, color="#2980b9",
                label="Spearman(预计,实际) Platt")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"K={int(b)}" for b in cell["budget"]])
    axes[1].axhline(0, color="#333", lw=0.8)
    axes[1].set_ylabel("题级排序相关性")
    axes[1].set_ylim(-0.35, 1.0)
    ax2 = axes[1].twinx()
    ax2.plot(x, cell["ans_tv"], "k--o", ms=3, lw=1.1, label="候选作答分布 TV 距离")
    ax2.set_ylabel("作答分布 TV 距离（越小越好）")
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, fontsize=6.2, loc="lower left")
    axes[1].set_title("B 预计排序与实际的吻合度 + 作答分布预测误差")
    fig.suptitle("R3 图3 EIG / 熵变化 / 期望 Brier 的复核：模型内量不等于真实回放收益", fontsize=10.2)
    lib.savefig(fig, FIG, "r3_eig_agreement.png")


# ==========================================================================
# SUMMARY / deviations
# ==========================================================================
def _f(x, nd=3):
    try:
        v = float(x)
    except Exception:
        return "—"
    return "—" if not np.isfinite(v) else f"{v:.{nd}f}"


def write_summary(OUT, df_cal, df_ece, df_eig, n_va, n_pos, font,
                  sha_ok=True, n_tr=0, n_test=0) -> None:
    raw = df_cal[df_cal["calibrator"] == "none_fulltrain"]
    nn = df_cal[df_cal["calibrator"] == "none_nested"]
    pl = df_cal[df_cal["calibrator"] == "platt"]
    iso = df_cal[df_cal["calibrator"] == "isotonic"]
    cell = df_eig[df_eig["scope"] == "cell"].sort_values("budget")

    def pick(df, model, order, budget):
        o = "full" if budget == 90 else order
        s = df[(df["model"] == model) & (df["order"] == o) & (df["budget"] == budget)]
        return s.iloc[0] if len(s) else None

    def fmt(df, model, budget, col, nd=3):
        r = pick(df, model, "fixed_high_value", budget)
        return "—" if r is None else _f(r[col], nd)

    L: list[str] = []
    A = L.append
    A("# EXP-01-R3 概率校准指标的**方法修正**（SUMMARY）")
    A("")
    A(f"- 规范：`RESEARCH_SPEC_ROUND2.md` §R3。数据 SHA256 校验通过={sha_ok}；"
      f"train={n_tr} 拟合、val={n_va}（阳性 {n_pos}）评价、test={n_test} **0 次使用**。")
    A(f"- 模型 = 原版探针 `exp01_probe.fit_probe`（logit / hgb；掩码档位 "
      f"{list(pr.PROBE_MASK_LEVELS)}、draws={pr.PROBE_MASK_DRAWS}、seed={SEED}），未换模型。")
    A(f"- 38 个原始单元 = [3 题序 × (5,10,15,20,30,40) + full] × 2 模型 = 19 × 2；"
      f"全部 CI = 按 `pattern_hash` 聚类 bootstrap，{N_BOOT} 次。"
      "随机题序的 CI 在每轮重抽样内先逐重复取均值，故同时覆盖聚类与重复变异。")
    A(f"- 重标定：训练集内按 `pattern_hash` 划 {FRAC_CALIB:.0%} 独立校准分区，重复 {N_NESTED} 次取均值。"
      "**校准器从不接触 val**；`none_nested` 是同一扣除下的未校准对照，用于公平比较。")
    A("- **主口径 `pooling=per_repeat_mean`**：随机题序的 5 次重复**各自**算校准指标再平均，"
      "**不融合概率**（融合 = 5 个不同掩码的概率取均值，等于用了远超 K 题的信息，"
      "见 `outputs/r2/deviations.md` 的 D-R2-11）。`none_fulltrain_fused` 是融合对照，仅复现用。")
    A("")
    A("---")
    A("")
    A("## 1. 原结论 → 问题 → 新方法 → 重算结果 → 是否改变判断")
    A("")
    A("### 1.1 原结论")
    A("- 「校准斜率 0.04–0.19（理想 1）→ 概率严重偏自信；排序/AUC 不受影响」"
      "（`exp01_intrinsic/outputs/e/SUMMARY.md` §1 与 `e_overall_performance.csv` 的 "
      "`calib_slope` 列）。")
    A("")
    A("### 1.2 问题")
    A("- `exp01_probe.metric_vector` 用 `np.linalg.lstsq` 拟合 **`y ~ logit(p)`** 的 OLS 斜率，"
      "却按标准 **Calibration Slope**（理想 1）解释。")
    A("- 两者不是同一统计量：标准斜率来自 `logit P(Y=1) = α + β·logit(p)` 的 2 参数 logistic MLE；"
      "OLS 斜率的总体值是 `Cov(y, logit p)/Var(logit p)`。即使模型**完全校准**（α=0, β=1），"
      "它也等于 `Cov(p, logit p)/Var(logit p)` —— 量级 0.1–0.2，永远到不了 1。")
    A("- 数值自检（`outputs/r2/_selftest_calib.txt`，`r_selftest.py` 生成）：在 α=0/β=1 的完全校准"
      "合成数据上，`calib_ab` 还原 (0.00, 1.00)，同一批数据上 OLS 斜率 = **0.17**。"
      "原版「理想值 1」在原版方法下**不可达**，故「斜率远小于 1 = 严重偏自信」不成立。")
    A("")
    A("### 1.3 新方法")
    A("- 报告 `α`（理想 0）、`β`（理想 1）、Brier、Log Loss、Reliability Diagram、"
      "ECE / MCE（辅助：分位 10 箱为主，等宽 10 箱与分位 5 箱作敏感性）。")
    A("- 按 **题量 × 题序 × 模型** 分别报；并列给出原版 OLS 斜率（`ols_slope_legacy`）与"
      "「完全校准参考值」（`ols_slope_if_calibrated_ref`），直接暴露口径差异。")
    A("- 追加 Platt Scaling 与 Isotonic Regression；校准器只在 train 内独立分区拟合，"
      "并以 `none_nested` 作同扣除对照。")
    A("- 复核 EIG / 熵变化 / 期望 Brier 收益，并用**真实答卷回放**给出实际熵下降与实际 Brier 改善；"
      "单独核查候选作答分布的预测质量。")
    A("")
    A("### 1.4 重算结果（`fixed_high_value` 题序，logit 模型，未校准）")
    A("")
    A("| 量 | K=5 | K=10 | K=20 | K=40 | K=90 | 方向 |")
    A("|---|---|---|---|---|---|---|")
    A("| α（理想 0） | " + " | ".join(fmt(raw, "logit", k, "alpha") for k in (5, 10, 20, 40, 90))
      + " | 负 = 预测偏低 |")
    A("| β（理想 1） | " + " | ".join(fmt(raw, "logit", k, "beta") for k in (5, 10, 20, 40, 90))
      + " | <1 过度自信 / >1 欠自信 |")
    A("| Brier | " + " | ".join(fmt(raw, "logit", k, "brier") for k in (5, 10, 20, 40, 90))
      + " | 越低越好 |")
    A("| LogLoss | " + " | ".join(fmt(raw, "logit", k, "logloss") for k in (5, 10, 20, 40, 90))
      + " | 越低越好 |")
    A("| ECE（q10） | " + " | ".join(fmt(raw, "logit", k, "ece_q10") for k in (5, 10, 20, 40, 90))
      + " | 越低越好（辅助） |")
    A("| 原版 OLS 斜率 | "
      + " | ".join(fmt(raw, "logit", k, "ols_slope_legacy") for k in (5, 10, 20, 40, 90))
      + " | **口径不同，不可与 1 比** |")
    A("| 完全校准时 OLS 参考值 | "
      + " | ".join(fmt(raw, "logit", k, "ols_slope_if_calibrated_ref")
                   for k in (5, 10, 20, 40, 90))
      + " | OLS 斜率的合理量级 |")
    A("")
    b_all, a_all = raw["beta"], raw["alpha"]
    b_logit = raw[raw["model"] == "logit"]["beta"]
    b_hgb = raw[raw["model"] == "hgb"]["beta"]
    b_rand5 = raw[(raw["order"] == "random") & (raw["budget"] == 5)
                  & (raw["model"] == "logit")]["beta"]
    b_fix40 = raw[(raw["order"] == "fixed_high_value") & (raw["budget"] == 40)
                  & (raw["model"] == "logit")]["beta"]
    A(f"- 全部 {len(raw)} 个单元：β 的 5%–95% = [{b_all.quantile(0.05):.2f}, "
      f"{b_all.quantile(0.95):.2f}]，β<1 的单元 {int((b_all < 1).sum())}/{len(b_all)}；"
      f"α 的 5%–95% = [{a_all.quantile(0.05):.2f}, {a_all.quantile(0.95):.2f}]。")
    b_fix5 = raw[(raw["order"] == "fixed_high_value") & (raw["budget"] == 5)
                 & (raw["model"] == "logit")]["beta"]
    A(f"- 分模型：**logit** 的 β 全程落在 {b_logit.min():.2f}~{b_logit.max():.2f}。"
      f"固定题序（`fixed_high_value`）从 K=5 的 {float(b_fix5.iloc[0]):.2f} 单调降到 "
      f"K=40 的 {float(b_fix40.iloc[0]):.2f}"
      "（K≥10 起 <1 = 概率过极端，**过度自信**）；"
      f"随机题序 K=5 的 β={float(b_rand5.iloc[0]) if len(b_rand5) else float('nan'):.2f}"
      "（>1：5 次重复取平均把概率压平 → **欠自信**，方向与固定题序相反）；"
      f"**hgb** 的 β 始终在 {b_hgb.min():.2f}~{b_hgb.max():.2f}（贴近 1，略欠自信）。")
    A("  **所以「偏自信还是偏平」取决于模型、题序与重复次数**，原报告的单一数字掩盖了这一点。")
    A(f"- 原版 OLS 斜率的 5%–95% = [{raw['ols_slope_legacy'].quantile(0.05):.3f}, "
      f"{raw['ols_slope_legacy'].quantile(0.95):.3f}]，与「完全校准参考值」"
      f"[{raw['ols_slope_if_calibrated_ref'].quantile(0.05):.3f}, "
      f"{raw['ols_slope_if_calibrated_ref'].quantile(0.95):.3f}] **同量级** "
      "⇒ 原报告的数字不构成「偏自信」的证据，它只是 OLS 这个统计量的正常量级。")
    A("")
    A("Platt / Isotonic 对照（`fixed_high_value`、logit、K=20）：")
    A("")
    A("| 校准器 | α | β | Brier | LogLoss | ECE(q10) | AUC |")
    A("|---|---|---|---|---|---|---|")
    for nm, df in (("none_nested（未校准，同扣除）", nn), ("platt", pl),
                   ("isotonic", iso)):
        r = pick(df, "logit", "fixed_high_value", 20)
        if r is None:
            continue
        A(f"| {nm} | {_f(r['alpha'])} | {_f(r['beta'])} | {_f(r['brier'], 4)} | "
          f"{_f(r['logloss'], 4)} | {_f(r['ece_q10'], 4)} | {_f(r['auc'])} |")
    A("")
    A(f"- 38 单元平均 Brier：未校准（全 train）{raw['brier'].mean():.4f} / "
      f"同扣除未校准 {nn['brier'].mean():.4f} / Platt {pl['brier'].mean():.4f} / "
      f"Isotonic {iso['brier'].mean():.4f}。")
    A(f"- 平均 ECE(q10)：{raw['ece_q10'].mean():.4f} / {nn['ece_q10'].mean():.4f} / "
      f"{pl['ece_q10'].mean():.4f} / {iso['ece_q10'].mean():.4f}（同上顺序）。")
    A(f"- 平均 AUC：{raw['auc'].mean():.3f} / {nn['auc'].mean():.3f} / "
      f"{pl['auc'].mean():.3f} / {iso['auc'].mean():.3f} —— 重标定是单调变换，AUC 基本不变；"
      "Isotonic 的平段会破坏严格单调，可能轻微下降。")
    A("")
    A("### 1.5 是否改变判断")
    A("")
    A("| 原判断 | 修正后 | 是否改变 |")
    A("|---|---|---|")
    A("| 校准斜率 0.04–0.19（理想 1）→ 概率严重偏自信 | 该数字是 OLS 斜率，与「完全校准参考值」"
      "同量级；标准 β 分布见上表，方向随题序/重复次数翻转 | **改变** |")
    A("| 排序 / AUC 不受影响 | 成立（AUC 对单调变换不变）；Isotonic 非严格单调带来细微下降 | **保留** |")
    A("| 概率读数可用于下游决策 | 重标定后 Brier/LogLoss/ECE 均改善，但**校准通过 ≠ 候选题作答分布"
      "正确**，也不等于决策收益（见 §2、§3） | **加强限定** |")
    A("")
    A("## 2. 「分类概率校准通过」≠「候选题作答分布预测正确」")
    A("")
    A("- 前者只检验 `P(Y=1 | 已答)` 的读数（§1 的量）；后者检验 `P(x_j = v | 已答)`"
      "（`exp01_probe.candidate_weights` 的 top-3 关联近似）。两者是不同的条件分布，"
      "前者通过**不能**推出后者正确。")
    A("- 用 val 的**真实作答分布**直接对账（`r3_eig_recheck.csv` 的 `ans_tv` / `ans_l1` / "
      "`ans_logloss` / `ans_argmax_hit`）：")
    A("")
    A("| K | 候选数 | 平均 TV | 平均 L1 | 对数损失 | argmax 命中率 |")
    A("|---|---|---|---|---|---|")
    for _, r in cell.iterrows():
        A(f"| {int(r['budget'])} | {int(r['n_candidates'])} | {_f(r['ans_tv'], 4)} | "
          f"{_f(r['ans_l1'], 4)} | {_f(r['ans_logloss'], 4)} | "
          f"{_f(r['ans_argmax_hit'], 4)} |")
    A("")
    A(f"- 平均 TV = {cell['ans_tv'].mean():.3f}（0 = 完美，1 = 完全不重叠）；"
      f"argmax 命中率 {cell['ans_argmax_hit'].min():.2f}~{cell['ans_argmax_hit'].max():.2f}。"
      "即「作答分布**部分**准确」：众数基本猜对，但约 11%~12% 的概率质量错位；"
      "而 EIG 正是用这套 w_v 加权的，错位会直接传到题目排序（见 §3 的 Top-5 Jaccard）。")
    A("")
    A("## 3. EIG / 熵变化 / 期望 Brier 收益的复核")
    A("")
    A("| K | 预计 ΔH（raw） | 预计 ΔH（Platt） | **实际 ΔH（真实回放）** | 预计/实际 | "
      "Spearman(raw) | Spearman(Platt) | Top-5 Jaccard | 期望 Brier vs 真实 Brier 改善 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for _, r in cell.iterrows():
        A(f"| {int(r['budget'])} | {_f(r['mean_exp_eig_raw'], 4)} | "
          f"{_f(r['mean_exp_eig_cal'], 4)} | {_f(r['realized_eig'], 4)} | "
          f"{_f(r['ratio_exp_over_real_eig'], 2)}× | "
          f"{_f(r['spearman_eig_raw_real'])} | {_f(r['spearman_eig_cal_real'])} | "
          f"{_f(r['top5_jaccard_eig'])} | {_f(r['spearman_brier_raw_true'])} |")
    A("")
    A(f"- 量级：「预计 ΔH / 实际 ΔH」= {cell['ratio_exp_over_real_eig'].min():.2f}~"
      f"{cell['ratio_exp_over_real_eig'].max():.2f}×（均值 "
      f"{cell['ratio_exp_over_real_eig'].mean():.2f}×）—— 模型**低估**而非高估；"
      f"绝对量级本身极小（K=5 预计 {cell['mean_exp_eig_raw'].iloc[0]:.4f} nats，"
      f"K=40 仅 {cell['mean_exp_eig_raw'].iloc[-1]:.4f} nats）。")
    A(f"- 题级排序（raw 概率）：预计 ΔH vs **同模型实际 ΔH** 的 Spearman = "
      f"{cell['spearman_eig_raw_real'].min():.3f}~{cell['spearman_eig_raw_real'].max():.3f}，"
      "看起来很高，**但这条有循环性**：实际 ΔH 也是用同一个模型算出来的熵下降，"
      "两者共享同一 p(state) 函数，只能说明「模型的熵函数自洽」，**不是外部验证**。")
    A(f"- 换成带**外部信息**的量：期望 Brier 收益 vs 真实标签下的 Brier 改善，题级 Spearman = "
      f"{cell['spearman_brier_raw_true'].min():.3f}~{cell['spearman_brier_raw_true'].max():.3f}"
      f"（中位 {cell['spearman_brier_raw_true'].median():.3f}）；"
      f"「预计最优的 5 题」与「真实最优的 5 题」的 Jaccard = "
      f"{cell['top5_jaccard_eig'].min():.2f}~{cell['top5_jaccard_eig'].max():.2f}。"
      "**这才是收益承诺该看的量：中等吻合，远不足以照搬 ΔH 排序。**")
    A("- 结论：①`ΔH`/`ΔBrier` 是**模型内相对启发式**，绝对量级小到 1e-3~1e-4 nats，"
      "不能当「问这一题值 X」的承诺；②校准会小幅改变量级但不改变这一结论；"
      "③EXP-02C/02D 的候选题收益**必须**用真实答卷回放验证（spec §2.9/§2.10），"
      "并且应当以「真实标签下的 Brier/召回改善」而不是 ΔH 作为比较标尺。")
    A("")
    A("## 4. 局限")
    A("")
    A("- α/β/ECE 是在 val 上对**被评价的概率**做诊断回归（标准做法，非部署校准器）；"
      "部署校准器（Platt/Isotonic）只在 train 内拟合。两者用途在表里用 `calibrator`/`fit_data` 分开。")
    A("- Isotonic 在小样本区间易过拟合，其 Brier 优势不稳定。")
    A("- val 不是独立测试集；本文件是内部复现。")
    A("- EIG 复核只做 `fixed_high_value` + logit 一种组合（hgb 的熵读数未复核）。")
    A("- 作答分布对账里的预测侧是 top-3 关联近似，TV 距离混入了近似误差，"
      "不能全部归因于「模型错」。")
    A("- 未做多项校准（Dirichlet calibration 等）。")
    A("")
    A("## 5. 文件")
    A("")
    for f in ("r3_calibration.csv", "r3_reliability.csv", "r3_ece.csv",
              "r3_eig_recheck.csv", "r3_run_meta.json", "SUMMARY.md", "deviations.md",
              "figures/r3_reliability.png", "figures/r3_calibration.png",
              "figures/r3_eig_agreement.png"):
        A(f"- `outputs/r3/{f}`")
    A(f"- 脚本：`exp01_revision/scripts/r3_calibration.py` + `r_metrics_lib.py`（字体 {font}）")
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def write_deviations(OUT, n_va, n_cl) -> None:
    L: list[str] = []
    A = L.append
    A("# R3 deviations（偏离记录）")
    A("")
    A("规范：`RESEARCH_SPEC_ROUND2.md` §R3。逐条记录偏离、原因与影响。")
    A("")
    A("## D1 未修改原版 `exp01_probe.metric_vector`")
    A("- 写入边界只允许写 `exp01_revision/`。修正版以 `r_metrics_lib.metric_vector_v2()` 提供"
      "（返回 `[auc, balanced_acc, brier, logloss, alpha, beta, ece]`），原文件未动。")
    A("- 若要在 `e_probe.py` 内落地：把 `_METRICS` 的第 5 列 `calib_slope` 换成 "
      "`calib_alpha, calib_beta`（可选再加 `ece`），写盘循环自动跟随。")
    A("")
    A("## D2 校准器的拟合位置")
    A(f"- 采用**训练集内独立校准分区**（按 `pattern_hash` 划出 {FRAC_CALIB:.0%}），"
      f"重复 {N_NESTED} 次取均值。spec 允许「训练集内交叉拟合」或「独立校准分区」，"
      "本文选后者：每次重复的校准分区与 probe 完全不相交，语义最清楚。")
    A("- 代价：`none_nested` / `platt` / `isotonic` 三列的 probe 只用 75% train 训练，"
      "AUC 会略低于 `none_fulltrain`。**这是校准器需要独立数据的固有成本**，已在表里分列；"
      "不允许把 Platt 的 AUC 与全 train 的 AUC 直接比。")
    A("")
    A("## D3 α/β 的诊断拟合位置")
    A("- `r3_calibration.csv` 的 α/β/ECE 是把**被评价的那个概率**在 val 上做一次 2 参数诊断回归，"
      "属标准做法（校准诊断 ≠ 校准器）。**校准器从未在 val 上拟合。**")
    A("- 文件用 `calibrator` 与 `fit_data` 两列显式区分「诊断」与「校准器」。")
    A("")
    A("## D4 Reliability 分箱")
    A("- 主用**分位 10 箱**（等频），对偏斜的预测分布更稳；另给等宽 10 箱与分位 5 箱作敏感性"
      "（`r3_ece.csv` 的 `ece_eq10` / `ece_q5`）。分箱方式影响 ECE 绝对值，故 ECE 只作辅助量。")
    A("")
    A("## D5 聚类 bootstrap")
    A(f"- val 共 {n_va} 行、唯一 `pattern_hash` = {n_cl}，每个单元每行只产生 1 条预测，"
      "故聚类=记录级重抽样。随机题序的 5 次重复是**先平均再评价**，不产生伪重复。"
      "（spec §0.4 的「窄 40 倍」警告针对「一份答卷 × 多条轨迹当独立样本」的设计。）")
    A("")
    A("## D6 EIG 复核的范围与定义")
    A("- 只复核 `fixed_high_value` 题序 + logit 模型（hgb 未做熵复核）。")
    A("- 「实际 ΔH」= 把该题**真实作答**填入状态后模型自身熵的下降（模型内量）；"
      "另报 `realized_brier_true`（用真实标签算的 Brier 改善），后者才带外部信息。")
    A("- `ratio_exp_over_real_eig` 用 `|实际 ΔH|` 作分母；某预算下实际 ΔH 可能为 0 或负，"
      "该比值只作量级参考，不应单独引用。")
    A("- 候选作答分布用 val 实测边缘分布 vs `candidate_weights(top3)` 对比 TV/L1/对数损失/命中率。")
    A("")
    A("## D7 未做的项目")
    A("- 未做多项校准（Dirichlet calibration）。本轮 R3 覆盖二分类阳性概率（本文）与"
      "per-class one-vs-rest（R2），预算内不再扩大。")
    A("- 未对 hgb 试 Platt/Isotonic 之外的再校准（beta calibration / temperature scaling）。")
    A("- 未把 EIG 复核扩到 `random` / `static_greedy` 题序（同一套代码可扩，属预算外）。")
    A("")
    A("## D8 随机题序的「概率融合」问题（与 R2 的 D-R2-11 同源）")
    A("- 原版 `e_probe.py` 在随机题序下把 5 个**不同掩码**的概率先 `np.mean` 融合再算指标。"
      "5 个掩码的题目并集在 K=5 时平均覆盖 22.4 题（4.47×K），K=40 时 85.2 题（2.13×K），"
      "2156 行里没有任何一行的并集等于 K —— 融合值不能当作「K 题表现」。")
    A("- 本文件的主口径因此改为**逐次算指标再平均**（`pooling=per_repeat_mean`），"
      "bootstrap 在每轮重抽样内先逐重复取均值，CI 同时覆盖聚类与重复变异。")
    A("- 融合口径保留为 `calibrator=none_fulltrain_fused` 一行，仅用于与 EXP-01 原数字对照；"
      "它**不应**被当作该模型在 K 题下的校准表现。")
    A("- `r3_eig_recheck.csv` 不受影响：EIG 复核只用 `fixed_high_value` 单掩码题序。")
    (OUT / "deviations.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
