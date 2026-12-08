"""历史复现入口。正式的单次 K 题模式指标和 logistic 校准使用 exp01_revision/scripts/r2_multiclass.py、r3_calibration.py。

EXP-01E：部分作答状态下的潜在风险推断与下一题预期收益。

运行（PowerShell，新进程）：
    cd exp01_intrinsic
    $env:PYTHONPATH="src"; $env:PYTHONIOENCODING="utf-8"; python scripts/e_probe.py

产物（outputs/e/ 与 outputs/figures/e/）：
    e_overall_performance.csv        题量 x 题序 x 模型 的 AUC/BA/Brier/logloss/校准斜率 + 聚类 bootstrap CI
    e_group_performance.csv          各阳性模式 one-vs-rest AUC / 召回 / 多分类 top-1
    e_group_vs_positive.csv          P(阳性) 十分位内 top-1 与"只用先验"基线的增量
    e_group_pair_within_decile.csv   十分位内的群体两两可分性（模式增量的强证据）
    e_next_item_gain.csv             给定状态与候选题的预期收益（按群体 / 按风险十分位汇总）
    e_next_item_stratum_agreement.csv 不同风险状态下"最有效的题"排序一致性
    e_order_definition.json          固定题序定义（train-only）
    e_leakage_checks.json            泄漏与不变性自检
    SUMMARY.md                       关键数字（<=120 行）

铁律：train 拟合、val 评估；test 一次都不用（由 Lead 汇总时一次性确认）。
"""

from __future__ import annotations

import json
import platform
import sys
import time

import numpy as np
import pandas as pd

from exp01 import config, stats, viz
from exp01 import data
import exp01_probe as pr

# --------------------------------------------------------------------------
# 参数（全部打印，便于复现）
# --------------------------------------------------------------------------
SEED = config.BOOTSTRAP_SEED              # 20261124
BOOT_REPS_MAIN = 1000
BOOT_REPS_AUX = 500
BOOT_REPS_PAIR = 300
N_REPEATS = config.N_PROBE_REPEATS        # 随机题序重复次数
BUDGETS = tuple(config.DISTRACTOR_POOL)   # (5, 10, 15, 20, 30, 40)
BUDGET_FULL = 90
MODELS = ("logit", "hgb")
# 题序标签：`static_greedy` = 训练阶段用 `p3c.orders.greedy_order` 一次性生成的**固定**题序，
# 与"按每个人已答信息实时选下一题"（dynamic_greedy / per-subject 动态选题）**不是**同一件事。
# EXP-01-R4 重命名：旧标签 `greedy` → 新标签 `static_greedy`（仅改标签，题序内容与数值不变）。
ORDERS = ("random", "fixed_high_value", "static_greedy")
POS_GROUPS = ("G2", "G3", "G5", "G6", "G7")
THRESH = 0.5                              # 平衡准确率的固定阈值（预声明）
GAIN_ORDER = "fixed_high_value"
N_FOLDS_CF = 3                            # 交叉拟合折数（仅用于十分位基线的风险分数）           # 收益分析用的状态来源
_ORDER_IX = {o: i for i, o in enumerate(ORDERS)}

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def decile_rank(s: np.ndarray) -> np.ndarray:
    """样本内风险排名十分位（等频，0..9）。只用特征/分数，不用标签。"""
    r = pd.Series(np.asarray(s, dtype=float)).rank(method="first")
    return pd.qcut(r, 10, labels=False).to_numpy().astype(int)


def modal_acc(yl: np.ndarray, dl: np.ndarray) -> float:
    """decile-only 最优可达：每层都取该层众数群体时的准确率。

    这是"只允许用风险层、且允许在 val 上事后挑最优层内众数"的上界，
    因此对任何 decile-only 规则都成立（>= 任何具体规则的实测准确率）。
    """
    hit = 0
    for d in np.unique(dl):
        md = dl == d
        vals, cnts = np.unique(yl[md], return_counts=True)
        hit += int(cnts.max())
    return hit / max(len(yl), 1)


def stratified_folds(y: np.ndarray, seed: int, n_folds: int) -> np.ndarray:
    """按标签分层的折号（0..n_folds-1），固定种子。"""
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), dtype=int)
    for v in np.unique(y):
        idx = np.where(y == v)[0]
        perm = rng.permutation(idx)
        folds[perm] = np.arange(idx.size) % n_folds
    return folds


def adequacy(n: int) -> str:
    if n >= config.MIN_GROUP_N:
        return "inference"
    if n >= config.MIN_GROUP_N_SOFT:
        return "exploratory"
    return "counts_only"


def main() -> None:
    config.ensure_dirs()
    OUT = config.SUB_DIRS["e"]
    FIG = config.SUB_FIG_DIRS["e"]
    font = viz.setup_style()

    print("=" * 78)
    print("EXP-01E 部分作答风险推断 / 下一题预期收益")
    print("=" * 78)
    print(f"python      : {sys.version.split()[0]} ({platform.platform()})")
    print(f"numpy/pandas: {np.__version__} / {pd.__version__}")
    import sklearn
    import scipy
    import matplotlib
    print(f"sklearn/scipy/matplotlib: {sklearn.__version__} / {scipy.__version__} / {matplotlib.__version__}")
    print(f"seed={SEED}  boot(main/aux/pair)={BOOT_REPS_MAIN}/{BOOT_REPS_AUX}/{BOOT_REPS_PAIR}  "
          f"repeats(random)={N_REPEATS}")
    print(f"mask levels={pr.PROBE_MASK_LEVELS}  draws={pr.PROBE_MASK_DRAWS}  "
          f"models={MODELS}  budgets={BUDGETS}+{BUDGET_FULL}  thresh={THRESH}")
    print(f"font={font}")

    # ------------------------------------------------------------------
    # 1. 数据与划分（test 完全不进入任何特征/评估路径）
    # ------------------------------------------------------------------
    ds = data.get_dataset(config.SPLIT_SEED)
    tr = ds.idx(split="train")
    va = ds.idx(split="val")
    X_tr, y_tr = ds.X[tr], ds.y[tr]
    X_va, y_va = ds.X[va], ds.y[va]
    g_tr = ds.group_name[tr]
    g_va = ds.group_name[va]
    cl_va = ds.pattern_hash[va]
    n_va = len(va)
    assert not np.isin(va, ds.idx(split="test")).any()
    print(f"train={len(tr)}  val={n_va}  test={int((ds.split == 'test').sum())}（本轮不使用）")
    print("val 群体分布：" + ", ".join(
        f"{g}={int((g_va == g).sum())}" for g in ("G0",) + POS_GROUPS))

    # ------------------------------------------------------------------
    # 2. 固定题序（train-only）
    # ------------------------------------------------------------------
    t = time.time()
    item_auc = np.array([pr.auc_fast(X_tr[:, j].astype(float), y_tr) for j in range(pr.N_ITEMS)])
    strength = np.where(np.isnan(item_auc), 0.5, np.maximum(item_auc, 1 - item_auc))
    hv_order = [int(j) for j in np.argsort(-strength, kind="stable")]
    log(f"单题 AUC 排序完成（{time.time()-t:.1f}s）")

    sys.path.insert(0, str(config.P3C_SRC))
    from p3c.orders import greedy_order  # noqa: E402  （只读复用冻结实现）
    t = time.time()
    gr_items_1b, gr_hist = greedy_order(X_tr, y_tr, k_max=max(BUDGETS), seed=config.SPLIT_SEED)
    gre_order = [int(i - 1) for i in gr_items_1b]
    log(f"static_greedy 固定题序完成（{time.time()-t:.1f}s，k={len(gre_order)}）")
    assert len(gre_order) >= max(BUDGETS)
    order_def = {
        "seed": config.SPLIT_SEED,
        "source": "train only",
        "fixed_high_value": {"order_1based": [j + 1 for j in hv_order],
                             "item_auc_train": [round(float(a), 6) for a in item_auc]},
        "static_greedy": {"order_1based": [j + 1 for j in gre_order],
                          "balance_acc_history": [round(float(v), 6) for v in gr_hist]},
        "_rename_map": {"static_greedy": "旧标签 greedy（EXP-01-R4 重命名；题序内容不变，"
                                        "为训练阶段一次性生成的固定题序，非 per-subject 动态选题）"},
    }
    (OUT / "e_order_definition.json").write_text(
        json.dumps(order_def, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. 探针拟合（train-only）
    # ------------------------------------------------------------------
    probes = {}
    for kind in MODELS:
        t = time.time()
        probes[kind] = pr.fit_probe(kind, X_tr, y_tr, SEED)
        log(f"拟合 {kind}（{time.time()-t:.1f}s，训练行 {probes[kind].info['n_train_rows']}）")

    t = time.time()
    mprobe = pr.fit_multi_probe(X_tr, g_tr, SEED)
    log(f"拟合多分类 logit（{time.time()-t:.1f}s，类别 {list(mprobe.classes)}）")

    # ------------------------------------------------------------------
    # 4. val 状态 → 预测（random 题序重复 N_REPEATS 次）
    # ------------------------------------------------------------------
    def val_state(order: str, k: int, rep: int = 0) -> np.ndarray:
        if order == "full":
            keep = np.ones((n_va, pr.N_ITEMS), dtype=bool)
        elif order == "fixed_high_value":
            keep = pr.keep_prefix(hv_order, k, n_va)
        elif order == "static_greedy":
            keep = pr.keep_prefix(gre_order, k, n_va)
        elif order == "random":
            keep = pr.keep_random(k, n_va, np.random.default_rng(SEED + 1000 * rep + k))
        else:
            raise ValueError(order)
        return pr.build_state(X_va, keep, check=True)

    cells = [(o, k) for o in ORDERS for k in BUDGETS] + [("full", BUDGET_FULL)]
    preds: dict[tuple[str, int, str], list[np.ndarray]] = {}
    probs: dict[tuple[str, int], list[np.ndarray]] = {}
    states: dict[tuple[str, int, int], np.ndarray] = {}
    t = time.time()
    for order, k in cells:
        reps = range(N_REPEATS) if order == "random" else range(1)
        pp: list[np.ndarray] = []
        for r in reps:
            Z = val_state(order, k, r)
            states[(order, k, r)] = Z
            for kind in MODELS:
                preds.setdefault((order, k, kind), []).append(probes[kind].predict(Z))
            pp.append(mprobe.predict_proba(Z))
        probs[(order, k)] = pp
    log(f"val 预测完成（{time.time()-t:.1f}s，{len(preds)} 个预测单元）")

    # ------------------------------------------------------------------
    # 5. e_overall_performance.csv
    # ------------------------------------------------------------------
    t = time.time()
    rows = []
    for (order, k, kind), plist in preds.items():
        fns = [(lambda idx, p=p: pr.metric_vector(p[idx], y_va[idx])) for p in plist]
        bs = SEED + 101 * k + 11 * _ORDER_IX.get(order, 9) + 3 * MODELS.index(kind)
        point, lo, hi, _ = pr.multi_boot(cl_va, fns, n_boot=BOOT_REPS_MAIN, seed=bs)
        sd = np.std([pr.metric_vector(p, y_va)[0] for p in plist]) if len(plist) > 1 else 0.0
        row = {"order": order, "budget": k, "model": kind, "n_repeats": len(plist),
               "train_mask": "random-levels", "n_val": n_va, "n_pos_val": int(y_va.sum()),
               "auc_sd_across_repeats": float(sd), "n_boot": BOOT_REPS_MAIN, "seed": bs}
        for i, m in enumerate(pr._METRICS):
            row[m] = float(point[i])
            row[f"{m}_lo"] = float(lo[i])
            row[f"{m}_hi"] = float(hi[i])
        rows.append(row)
    df_overall = pd.DataFrame(rows).sort_values(["order", "model", "budget"]).reset_index(drop=True)
    df_overall.to_csv(OUT / "e_overall_performance.csv", index=False, encoding="utf-8")
    log(f"e_overall_performance.csv 写出（{time.time()-t:.1f}s，{len(df_overall)} 行）")

    # ------------------------------------------------------------------
    # 6. e_group_performance.csv（多分类探针）
    # ------------------------------------------------------------------
    t = time.time()
    pos_cols = [i for i, c in enumerate(mprobe.classes) if c in POS_GROUPS]
    pos_lab = [str(mprobe.classes[i]) for i in pos_cols]
    vc = pd.Series(g_tr)
    vc = vc[vc.isin(POS_GROUPS)].value_counts()
    modal_group = str(vc.idxmax())
    names = ([f"auc_{g}" for g in pos_lab] + ["top1_all"] +
             [f"recall_{g}" for g in pos_lab] + ["macro_recall"])

    rows = []
    for order, k in cells:
        plist = probs[(order, k)]

        def stat(idx, plist=plist):
            P = np.mean([p[idx] for p in plist], axis=0)      # (n_idx, C)
            yy = g_va[idx]
            out = []
            for gi in pos_cols:
                out.append(pr.auc_fast(P[:, gi], (yy == mprobe.classes[gi]).astype(float)))
            argp = np.asarray(pos_lab)[np.argmax(P[:, pos_cols], axis=1)]
            out.append(float(np.mean(argp == yy)))            # top-1（限制在 5 个阳性模式）
            rec = [float(np.mean(argp[yy == g] == g)) if (yy == g).any() else np.nan
                   for g in pos_lab]
            out.extend(rec)
            out.append(float(np.nanmean(rec)))
            return np.asarray(out, dtype=float)

        bs = SEED + 211 * k + 7 * _ORDER_IX.get(order, 9)
        point, lo, hi, _ = pr.multi_boot(cl_va, [stat], n_boot=BOOT_REPS_MAIN, seed=bs)
        base = {"order": order, "budget": k, "model": "logit_multiclass", "n_val": n_va}
        for i, nm in enumerate(names):
            if nm.startswith("auc_"):
                g = nm.split("_", 1)[1]
                metric = "ovr_auc"
            elif nm.startswith("recall_"):
                g = nm.split("_", 1)[1]
                metric = "ovr_recall"
            elif nm == "top1_all":
                g, metric = "__overall__", "top1_all"
            else:
                g, metric = "__overall__", "macro_recall"
            if g == "__overall__":
                n_g, adq = n_va, "inference"
            else:
                n_g = int((g_va == g).sum())
                adq = adequacy(n_g)
            rows.append({**base, "group": g, "metric": metric, "n_group_val": n_g,
                         "adequacy": adq, "value": float(point[i]),
                         "lo": float(lo[i]), "hi": float(hi[i])})
    df_group = pd.DataFrame(rows)
    df_group.to_csv(OUT / "e_group_performance.csv", index=False, encoding="utf-8")
    log(f"e_group_performance.csv 写出（{time.time()-t:.1f}s，{len(df_group)} 行）")

    # ------------------------------------------------------------------
    # 7. 交叉拟合的 train 风险分数（十分位基线必须用样本外分数，否则基线偏乐观）
    # ------------------------------------------------------------------
    t = time.time()
    folds = stratified_folds(y_tr, SEED, N_FOLDS_CF)
    pcf: dict[tuple[str, int], np.ndarray] = {}

    def subset_state(order: str, k: int, X: np.ndarray, salt: int = 0,
                     rep: int = 0) -> np.ndarray:
        n = X.shape[0]
        if order == "full":
            keep = np.ones((n, pr.N_ITEMS), dtype=bool)
        elif order == "fixed_high_value":
            keep = pr.keep_prefix(hv_order, k, n)
        elif order == "static_greedy":
            keep = pr.keep_prefix(gre_order, k, n)
        else:
            keep = pr.keep_random(k, n, np.random.default_rng(SEED + 5000 + salt + k))
        return pr.build_state(X, keep, check=False)

    for order in ("random", "fixed_high_value"):
        for k in BUDGETS:
            pk = np.full(len(tr), np.nan)
            for f in range(N_FOLDS_CF):
                fi = np.where(folds != f)[0]
                pi = np.where(folds == f)[0]
                m = pr.fit_probe("logit", X_tr[fi], y_tr[fi], SEED + 17 * f, draws=2)
                pk[pi] = m.predict(subset_state(order, k, X_tr[pi], salt=100 * f))
            pcf[(order, k)] = pk
    log(f"交叉拟合 train 风险分数完成（{N_FOLDS_CF} 折 x "
        f"{len(pcf)} 单元，{time.time()-t:.1f}s）")

    # ------------------------------------------------------------------
    # 8. e_group_vs_positive.csv（关键假设：控制风险层后仍有模式增量）
    # ------------------------------------------------------------------
    t = time.time()
    rows = []
    for order in ("random", "fixed_high_value"):
        for k in BUDGETS:
            P = np.mean(probs[(order, k)], axis=0)
            argp = np.asarray(pos_lab)[np.argmax(P[:, pos_cols], axis=1)]
            pos_va = y_va == 1
            pos_tr = y_tr == 1
            for control in ("p_pos", "total"):
                if control == "p_pos":
                    s_tr = pcf[(order, k)]
                    s_va = np.mean(preds[(order, k, "logit")], axis=0)
                else:
                    s_tr = ds.total[tr].astype(float)
                    s_va = ds.total[va].astype(float)
                d_tr = decile_rank(s_tr)
                d_va = decile_rank(s_va)
                rule, maxshare, hcond = {}, {}, {}
                for d in range(10):
                    m = pos_tr & (d_tr == d)
                    cnt = np.array([int((g_tr[m] == g).sum()) for g in POS_GROUPS], float)
                    tot = cnt.sum()
                    if tot < 20:
                        rule[d] = modal_group
                        pv = np.array([1.0 if g == modal_group else 0.0 for g in POS_GROUPS])
                    else:
                        pv = cnt / tot
                        rule[d] = POS_GROUPS[int(np.argmax(cnt))]
                    maxshare[d] = float(pv.max())
                    hcond[d] = float(-(pv[pv > 0] * np.log(pv[pv > 0])).sum())
                base_pred = np.asarray([rule[d] for d in d_va], dtype=object)
                strata = [(f"D{d}", d_va == d) for d in range(10)]
                strata.append(("pooled_high", d_va >= 5))
                strata.append(("pooled_all", np.ones(n_va, bool)))
                for label, smask in strata:
                    sub = np.where(smask & pos_va)[0]
                    if sub.size < 10:
                        continue
                    yg, ap, dl = g_va[sub], argp[sub], d_va[sub]
                    bp = base_pred[sub]
                    grp_present = [g for g in pos_lab if (yg == g).sum() >= 5]
                    w = np.array([(dl == d).sum() for d in range(10)], float)
                    exp_rule = float((w * np.array([maxshare[d] for d in range(10)])).sum()
                                     / max(w.sum(), 1))
                    hbar = float((w * np.array([hcond[d] for d in range(10)])).sum()
                                 / max(w.sum(), 1))
                    corr_m = (ap == yg).astype(float)
                    corr_b = (bp == yg).astype(float)

                    def stat(idx, corr_m=corr_m, corr_b=corr_b, yg=yg, ap=ap, bp=bp,
                             dl=dl, grp_present=grp_present):
                        m = float(np.mean(corr_m[idx]))
                        b = float(np.mean(corr_b[idx]))
                        yl, al, bl, dll = yg[idx], ap[idx], bp[idx], dl[idx]
                        opt = modal_acc(yl, dll)
                        gp = [x for x in grp_present if (yl == x).any()]
                        mm = float(np.mean([np.mean(al[yl == x] == x) for x in gp]))
                        mb = float(np.mean([np.mean(bl[yl == x] == x) for x in gp]))
                        return np.array([m, b, opt, m - b, m - opt, mm, mb, mm - mb])

                    point, lo, hi, _ = pr.multi_boot(
                        cl_va[sub], [stat], n_boot=BOOT_REPS_AUX, seed=SEED + 31 * k)
                    rows.append({
                        "order": order, "control": control, "budget": k,
                        "stratum": label, "n_pos": int(sub.size),
                        "n_groups_present": len(grp_present),
                        "groups_present": "|".join(grp_present),
                        "model_top1": float(point[0]),
                        "decile_rule_top1": float(point[1]),
                        "decile_only_optimum_val": float(point[2]),
                        "decile_rule_expected_top1": exp_rule,
                        "increment_vs_rule": float(point[3]),
                        "inc_vs_rule_lo": float(lo[3]), "inc_vs_rule_hi": float(hi[3]),
                        "increment_vs_optimum": float(point[4]),
                        "inc_vs_opt_lo": float(lo[4]), "inc_vs_opt_hi": float(hi[4]),
                        "H_group_given_decile": hbar,
                        "baseline_decile_rule": "；".join(
                            f"D{d}->{rule[d]}" for d in range(10) if (dl == d).any()),
                        "model_macro_recall": float(point[5]),
                        "baseline_macro_recall": float(point[6]),
                        "macro_increment": float(point[7]),
                        "macro_inc_lo": float(lo[7]), "macro_inc_hi": float(hi[7]),
                        "n_boot": BOOT_REPS_AUX,
                    })
    df_gvp = pd.DataFrame(rows)
    df_gvp.to_csv(OUT / "e_group_vs_positive.csv", index=False, encoding="utf-8")
    log(f"e_group_vs_positive.csv 写出（{time.time()-t:.1f}s，{len(df_gvp)} 行）")

    # ------------------------------------------------------------------
    # 9. 分层内两两可分性（模式增量的另一条证据）
    # ------------------------------------------------------------------
    t = time.time()
    rows = []
    pairs = [(a, b) for i, a in enumerate(pos_lab) for b in pos_lab[i + 1:]]
    for order in ("random", "fixed_high_value"):
        for k in (5, 10, 20, 40):
            P = np.mean(probs[(order, k)], axis=0)
            pos_va = y_va == 1
            for control in ("p_pos", "total"):
                if control == "p_pos":
                    s_va = np.mean(preds[(order, k, "logit")], axis=0)
                else:
                    s_va = ds.total[va].astype(float)
                d_va = decile_rank(s_va)
                for a, b in pairs:
                    ia, ib = list(mprobe.classes).index(a), list(mprobe.classes).index(b)
                    score = P[:, ib] / np.clip(P[:, ia] + P[:, ib], 1e-12, None)
                    for d in [f"D{i}" for i in range(10)] + ["pooled_high"]:
                        m = (d_va == int(d[1:])) if d.startswith("D") else (d_va >= 5)
                        sel = np.where(m & pos_va & np.isin(g_va, [a, b]))[0]
                        na, nb = int((g_va[sel] == a).sum()), int((g_va[sel] == b).sum())
                        if na < 5 or nb < 5:
                            continue
                        yb = (g_va[sel] == b).astype(float)
                        auc = pr.auc_fast(score[sel], yb)
                        if na >= 25 and nb >= 25:
                            f = (lambda idx, s=score[sel], yy=yb: np.array(
                                [pr.auc_fast(s[idx], yy[idx])]))
                            _, lo, hi, _ = pr.multi_boot(cl_va[sel], [f],
                                                         n_boot=BOOT_REPS_PAIR,
                                                         seed=SEED + 53 * k)
                            lo, hi = float(np.ravel(lo)[0]), float(np.ravel(hi)[0])
                        else:
                            lo = hi = np.nan
                        rows.append({"order": order, "control": control, "budget": k,
                                     "stratum": d, "pair": f"{a}_vs_{b}",
                                     "n_a": na, "n_b": nb, "auc": float(auc),
                                     "lo": lo, "hi": hi})
    df_pair = pd.DataFrame(rows)
    df_pair.to_csv(OUT / "e_group_pair_within_decile.csv", index=False, encoding="utf-8")
    log(f"e_group_pair_within_decile.csv 写出（{time.time()-t:.1f}s，{len(df_pair)} 行）")

    # ------------------------------------------------------------------
    # 10. e_next_item_gain.csv（下一题预期收益）
    # ------------------------------------------------------------------
    t = time.time()
    marginal, mi, cond = pr.train_association(X_tr)
    log(f"train 关联表完成（{time.time()-t:.1f}s）")
    gain_rows: list[dict] = []
    agree_rows: list[dict] = []
    switch_rows: list[dict] = []
    for k in BUDGETS:
        Z = states[(GAIN_ORDER, k, 0)]
        answered = ~np.isnan(Z)
        cand = [j for j in range(pr.N_ITEMS) if not answered[:, j].all()]
        t1 = time.time()
        res = pr.next_item_gain(probes["logit"], Z, cand, marginal, mi, cond, chunk=6)
        gain, p_now = res["gain"], res["p_now"]
        dec = pd.qcut(pd.Series(p_now).rank(method="first"), 10, labels=False).to_numpy()
        log(f"  预算 {k}: {len(cand)} 候选 × {Z.shape[0]} 行 预测完成（{time.time()-t1:.1f}s）")
        strata = [("group", g, g_va == g) for g in ("G0",) + POS_GROUPS]
        strata += [("risk_decile", f"D{d}", dec == d) for d in range(10)]
        vec_by_stratum = {}
        for stype, sname, smask in strata:
            idx = np.where(smask)[0]
            if idx.size == 0:
                continue
            mat = np.vstack([gain[c][idx].mean(axis=0) for c in cand])   # (n_cand,3)
            order_dh = np.argsort(-mat[:, 2], kind="stable")
            rank_map = {cand[int(j)]: r + 1 for r, j in enumerate(order_dh)}
            vec_by_stratum[(stype, sname)] = mat[:, 2]
            block = []
            for pos_in_cand, c in enumerate(cand):
                block.append({"stratum_type": stype, "stratum": sname, "budget": k,
                              "order": GAIN_ORDER, "item": int(c),
                              "mean_exp_abs_dp": float(mat[pos_in_cand, 0]),
                              "mean_exp_brier_drop": float(mat[pos_in_cand, 1]),
                              "mean_exp_eig": float(mat[pos_in_cand, 2]),
                              "rank_in_stratum": int(rank_map[int(c)]),
                              "n_rows": int(idx.size)})
            # 前 3 名的 ΔH 给聚类 bootstrap CI
            for j in order_dh[:3]:
                c = cand[int(j)]
                gv = gain[c][idx][:, 2]

                def f(ix, gv=gv):
                    return np.array([gv[ix].mean()])
                _, lo, hi, _ = pr.multi_boot(cl_va[idx], [f], n_boot=BOOT_REPS_PAIR,
                                             seed=SEED + 101 * k)
                block[int(j)]["eig_lo"] = float(np.ravel(lo)[0])
                block[int(j)]["eig_hi"] = float(np.ravel(hi)[0])
            gain_rows.extend(block)
        keys = list(vec_by_stratum)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                if keys[i][0] != keys[j][0]:
                    continue
                ra = stats.rank_agreement(vec_by_stratum[keys[i]], vec_by_stratum[keys[j]], k=5)
                agree_rows.append({"budget": k, "stratum_type": keys[i][0],
                                   "stratum_a": keys[i][1], "stratum_b": keys[j][1],
                                   "spearman": ra["spearman"], "kendall": ra["kendall"],
                                   "top5_jaccard": ra["top5_jaccard"]})
        # 各风险层的最优下一题是否不同（供 EXP-03 引用）
        for stype, ref in (("group", "G0"), ("risk_decile", "D5")):
            sub_keys = [sn for (st, sn) in vec_by_stratum if st == stype]
            if not sub_keys:
                continue
            top1 = {sn: int(cand[int(np.argmax(vec_by_stratum[(stype, sn)]))]) + 1
                    for sn in sub_keys}
            ref_item = top1.get(ref)
            others = [s for s in top1 if s != ref]
            sw = float(np.mean([top1[s] != ref_item for s in others])) if others else np.nan
            switch_rows.append({
                "budget": k, "stratum_type": stype, "n_strata": len(top1),
                "n_distinct_top1": len(set(top1.values())),
                "switch_rate_vs_ref": sw, "ref_stratum": ref,
                "ref_top1_item": ref_item,
                "top1_by_stratum": "；".join(f"{s}->S{top1[s]}" for s in sub_keys),
            })
    df_gain = pd.DataFrame(gain_rows)
    cols = ["stratum_type", "stratum", "budget", "order", "item", "mean_exp_abs_dp",
            "mean_exp_brier_drop", "mean_exp_eig", "rank_in_stratum", "n_rows",
            "eig_lo", "eig_hi"]
    for c in cols:
        if c not in df_gain.columns:
            df_gain[c] = np.nan
    df_gain = df_gain[cols]
    df_gain.to_csv(OUT / "e_next_item_gain.csv", index=False, encoding="utf-8")
    df_agree = pd.DataFrame(agree_rows)
    df_agree.to_csv(OUT / "e_next_item_stratum_agreement.csv", index=False, encoding="utf-8")
    df_switch = pd.DataFrame(switch_rows)
    df_switch.to_csv(OUT / "e_next_item_top1_switch.csv", index=False, encoding="utf-8")
    log(f"e_next_item_gain.csv 写出（{time.time()-t:.1f}s，{len(df_gain)} 行）")

    # ------------------------------------------------------------------
    # 11. 泄漏 / 不变性自检
    # ------------------------------------------------------------------
    t = time.time()
    checks = run_leakage_checks(ds, tr, va, probes["logit"], probes["hgb"], X_va, y_va,
                                states, hv_order, gre_order, item_auc)
    (OUT / "e_leakage_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"e_leakage_checks.json 写出（{time.time()-t:.1f}s，all_passed={checks['all_passed']}）")

    # ------------------------------------------------------------------
    # 12. 图
    # ------------------------------------------------------------------
    make_figures(df_overall, df_group, df_gain, FIG, pos_lab)

    # ------------------------------------------------------------------
    # 13. SUMMARY.md
    # ------------------------------------------------------------------
    write_summary(OUT, df_overall, df_group, df_gvp, df_pair, df_gain, df_agree,
                  df_switch, checks, modal_group, font, n_tr=len(tr), n_va=n_va,
                  n_test=int((ds.split == "test").sum()), hv_top5=hv_order[:5])
    log("SUMMARY.md 写出")
    print("=" * 78)
    print(f"全部完成，总耗时 {time.time() - T0:.1f}s")


# ==========================================================================
# 泄漏与不变性自检
# ==========================================================================
def run_leakage_checks(ds, tr, va, logit, hgb, X_va, y_va, states,
                       hv_order, gre_order, item_auc) -> dict:
    out: dict = {"checks": {}}

    def add(name: str, ok: bool, detail: str) -> None:
        out["checks"][name] = {"passed": bool(ok), "detail": detail}

    # a) 未答 = NaN，已答（含 0 分）= 原值
    bad_nan = bad_val = 0
    n_zero = n_nan = 0
    for (order, k, r), Z in states.items():
        keep = ~np.isnan(Z)
        n_nan += int(np.isnan(Z).sum())
        n_zero += int((Z == 0.0).sum())
        if not np.array_equal(np.isnan(Z), ~keep):
            bad_nan += 1
        if keep.any() and not np.array_equal(Z[keep], X_va[keep].astype(float)):
            bad_val += 1
    add("nan_marks_unanswered", bad_nan == 0, f"{bad_nan}/{len(states)} 个状态不符合")
    add("answered_scores_unchanged", bad_val == 0,
        f"{bad_val}/{len(states)} 个状态被改动；状态中已答 0.0 共 {n_zero} 个，NaN 共 {n_nan} 个")
    add("zero_vs_nan_distinguishable", n_zero > 0 and n_nan > 0,
        "0 分编码 0.0 → one-hot 第 2 列；未答编码 NaN → one-hot 第 1 列，列集不重叠")

    # b) 未答数 = 90 - K
    bad_cnt = []
    for (order, k, r), Z in states.items():
        nu = np.isnan(Z).sum(axis=1)
        if not np.all(nu == pr.N_ITEMS - k):
            bad_cnt.append(f"{order}/K={k}/rep{r}: {nu.min()}..{nu.max()} != {pr.N_ITEMS - k}")
    add("n_unanswered_equals_90_minus_k", not bad_cnt,
        bad_cnt[:3] if bad_cnt else "全部状态行满足 未答数 = 90-K")

    # c) 未答内容不变性：把未答位置的"真实分数"换成随机值，预测必须逐位不变
    rng = np.random.default_rng(SEED)
    Z = states[("random", 20, 0)]
    keep = ~np.isnan(Z)
    X_alt = X_va.copy()
    noise = rng.integers(0, 5, size=X_alt.shape)
    X_alt[~keep] = noise[~keep]
    Z_alt = pr.build_state(X_alt, keep)
    d = float(np.max(np.abs(logit.predict(Z) - logit.predict(Z_alt))))
    add("unanswered_content_invariance", d < 1e-12,
        f"未答位置的真实分数换成随机值后，最大预测差 {d:.3e}")

    # d) 题号 <-> one-hot 列块对齐（把题号与特征块一起重排后逐位相同）
    idxp = rng.permutation(pr.N_ITEMS)
    blocks = (np.arange(pr.N_ITEMS)[:, None] * 6 + np.arange(6)[None, :])   # (90,6)
    F = pr.onehot_features(Z)
    Zp = pr.build_state(X_va[:, idxp], keep[:, idxp])
    Fp = pr.onehot_features(Zp)                       # 块 j 对应原题号 idxp[j]
    back = np.argsort(idxp)
    col_back = np.concatenate([blocks[back].ravel(), [pr.N_ITEMS * 6]])
    ok_align = np.array_equal(Fp[:, col_back].toarray(), F.toarray())
    add("item_to_feature_block_alignment", ok_align,
        "打乱题号重建状态后按题号复原列块，特征矩阵逐位相同")

    # e) 预测只是"特征 -> 线性打分 -> sigmoid"的函数；列序与系数同步置换后不变
    coef = logit.est.coef_.ravel()
    b0 = float(logit.est.intercept_[0])
    z_full = np.asarray(F @ coef).ravel() + b0
    p_manual = 1.0 / (1.0 + np.exp(-z_full))
    d_lin = float(np.max(np.abs(p_manual - logit.predict(Z))))
    add("prediction_is_function_of_features_only", d_lin < 1e-10,
        f"手算 sigmoid(onehot@coef + intercept) 与 predict() 最大差 {d_lin:.3e}；"
        "说明预测只依赖已答信息特征，无其它输入")
    col_perm = np.concatenate([blocks[idxp].ravel(), [pr.N_ITEMS * 6]])
    z_perm = np.asarray(F[:, col_perm] @ coef[col_perm]).ravel() + b0
    d2 = float(np.max(np.abs(z_full - z_perm)))
    add("columns_and_weights_permuted_invariance", d2 < 1e-9,
        f"特征列与对应系数同步置换后，线性打分最大差 {d2:.3e}"
        "（同一加权和的两种列序，模型对题号排列无隐藏依赖；仅线性探针，树模型不适用此检验）")

    # f) 已答 0 分 vs 该题未答：预测必须不同
    Z2 = Z.copy()
    row = 0
    zc = np.where(Z2[row] == 0.0)[0]
    if zc.size:
        Z2[row, zc[0]] = np.nan
        d3 = float(np.abs(logit.predict(Z[row:row + 1])[0] - logit.predict(Z2[row:row + 1])[0]))
        add("answered_zero_carries_information", d3 > 1e-6,
            f"把 S{int(zc[0])+1} 的已答 0 分改成未答，预测变化 {d3:.3e}")
    else:
        add("answered_zero_carries_information", False, "该状态无已答 0 分")

    # g) 特征维度只由 90 题状态决定
    add("feature_dim_only_from_items",
        pr.onehot_features(Z[0:1]).shape[1] == pr.N_ITEMS * 6 + 1,
        f"one-hot 维度 {pr.onehot_features(Z[0:1]).shape[1]} = 90*6 + 1（末列为 K/90）")

    # h) 特征只由 (题号, 分数, 掩码) 决定 —— 可证伪检验 + 注入泄漏的反例
    #    说明：状态矩阵里"未答"就是 NaN；所谓"未答内容"指完整答卷 X 在该位置的真实分数。
    #    下面的检验把它换成随机值而保持掩码不变，因此 f_before==f_after 不是恒真的。
    Z1 = states[("random", 20, 0)]
    keep1 = ~np.isnan(Z1)
    X_junk = X_va.copy()
    X_junk[keep1] = X_va[keep1]                      # 已答位置逐位保持
    n_changed = int((~keep1).sum())
    X_junk[~keep1] = rng.integers(0, 5, size=n_changed)
    Z1b = pr.build_state(X_junk, keep1)
    F1 = pr.onehot_features(Z1)
    F1b = pr.onehot_features(Z1b)
    changed = bool(not np.array_equal(X_junk[~keep1], X_va[~keep1]))
    same_feat = bool(np.array_equal(F1.toarray(), F1b.toarray()))
    add("features_ignore_unanswered_content", same_feat and changed,
        f"保持掩码不变、把 {n_changed} 个未答位置的真实分数换成随机值"
        f"（内容确已改变={changed}，检验非真空）→ 特征矩阵逐位相同={same_feat}")

    add("feature_layout_state_only", pr.is_state_only_features(F1, Z1),
        f"结构探针通过：列数 {F1.shape[1]}={pr.N_ITEMS}*6+1、末列恰为已答数/90、"
        f"每题恰 1 个状态位、未答位计数=90-K。任何多拼一列或把 total 塞进末列都会 False")

    # 反例：故意把 total 与 y 拼进特征 → 同一结构探针必须报 False，证明它可失败
    leak = pr.features_with_extra(
        Z1, np.column_stack([ds.total[va].astype(float), y_va.astype(float)]))
    leak_ok = bool(pr.is_state_only_features(leak, Z1))
    add("detects_injected_leak",
        (leak.shape[1] == pr.FEATURE_DIM + 2) and (not leak_ok),
        f"注入 total+y 后列数 {leak.shape[1]}（=541+2），结构探针返回 {leak_ok}"
        "（应为 False）→ 该检验有能力失败")

    # NaN 标记必须"承重"：把未答位置填成 0 分后特征必须改变（否则掩码被静默忽略）
    Z_fill = np.nan_to_num(Z1, nan=0.0)
    fill_diff = bool(not np.array_equal(pr.onehot_features(Z_fill).toarray(), F1.toarray()))
    add("nan_marker_is_load_bearing", fill_diff,
        "把未答位置填成 0 分（丢掉掩码）后特征矩阵必然改变，"
        "说明未答与已答 0 分不会被混为一谈")
    add("estimator_input_dim",
        int(logit.est.n_features_in_) == pr.N_ITEMS * 6 + 1
        and int(hgb.est.n_features_in_) == pr.N_ITEMS + 1,
        f"logit 输入维度 {logit.est.n_features_in_}；hgb 输入维度 {hgb.est.n_features_in_}")

    # i) 掩码训练只改变"看到多少题"
    Zt, yt = pr.masked_training_block(X_va, y_va, SEED, draws=1)
    kt = ~np.isnan(Zt)
    add("mask_preserves_answers", np.array_equal(Zt[kt], X_va[kt].astype(float)),
        f"训练掩码块 {Zt.shape}：已答位置与原始答卷逐位一致，未答为 NaN")

    # j) 固定题序 train-only 且长度足够
    add("fixed_orders_train_only",
        len(set(hv_order)) == pr.N_ITEMS and len(set(gre_order)) == len(gre_order)
        and len(gre_order) >= max(BUDGETS),
        f"高价值序为 90 题全排列（前 40 题唯一）；static_greedy 序 {len(gre_order)} 题唯一；"
        f"两者仅由 train（n={len(tr)}）生成")

    # k) test 完全未用
    test_idx = ds.idx(split="test")
    add("test_split_untouched",
        (not np.isin(va, test_idx).any()) and (not np.isin(tr, test_idx).any()),
        f"train={len(tr)}、val={len(va)} 拟合与评估；test={len(test_idx)} 行本轮 0 次使用")

    # l) 负控（不作为交付物）：把 y 拼进特征重训，val AUC 必被拉到 1.000
    #    这一条证明"泄漏若存在，AUC 会立刻暴露"；模型对象只在本函数内存在，不落盘。
    from sklearn.linear_model import LogisticRegression as _LR
    Xt, yt_tr = ds.X[tr], ds.y[tr]
    Ztr = pr.build_state(Xt, pr.keep_random(20, len(Xt),
                                            np.random.default_rng(SEED + 909)), check=False)
    clf_leak = _LR(C=0.5, max_iter=1000, solver="lbfgs", random_state=SEED)
    clf_leak.fit(pr.features_with_extra(Ztr, yt_tr.astype(float)), yt_tr)
    auc_leak = pr.auc_fast(
        clf_leak.predict_proba(pr.features_with_extra(Z1, y_va.astype(float)))[:, 1], y_va)
    auc_honest = pr.auc_fast(logit.predict(Z1), y_va)
    out["negative_controls"] = {
        "note": "以下仅为**负控演示**（证明检验有能力失败），泄漏模型不保存、不参与任何报告数字",
        "injected_leak_feature_dim": int(leak.shape[1]),
        "expected_honest_feature_dim": int(pr.FEATURE_DIM),
        "is_state_only_features_on_leaky": leak_ok,
        "honest_val_auc_at_K20": float(auc_honest),
        "leaky_val_auc_at_K20": float(auc_leak),
        "interpretation": "把 y 当特征后 val AUC 升到 1.000，说明泄漏会直接出现在指标上；"
                          "正式模型的 val AUC（本行 honest 值）与结构性探针结果一致地正常",
    }

    out["all_passed"] = bool(all(v["passed"] for v in out["checks"].values()))
    out["summary"] = {
        "n_checks": len(out["checks"]),
        "n_passed": int(sum(v["passed"] for v in out["checks"].values())),
        "models": {"logit": {"mode": logit.mode, **logit.info},
                   "hgb": {"mode": hgb.mode, **hgb.info}},
        "item_auc_train_range": [float(np.nanmin(item_auc)), float(np.nanmax(item_auc))],
        "seed": SEED,
        "split_used": {"train": len(tr), "val": len(va), "test": 0},
    }
    return out


# ==========================================================================
# 图
# ==========================================================================
def make_figures(df_overall, df_group, df_gain, FIG, pos_lab) -> None:
    import matplotlib.pyplot as plt
    from exp01 import viz as v

    # --- 1. 题量-性能曲线 ------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    style = {("logit", "random"): ("#1f77b4", "-", "logit / 随机题序"),
             ("logit", "fixed_high_value"): ("#2ca02c", "-", "logit / 固定高价值序"),
             ("logit", "static_greedy"): ("#d62728", "-", "logit / static_greedy 序"),
             ("hgb", "random"): ("#1f77b4", "--", "hgb / 随机题序"),
             ("hgb", "fixed_high_value"): ("#2ca02c", "--", "hgb / 固定高价值序"),
             ("hgb", "static_greedy"): ("#d62728", "--", "hgb / static_greedy 序")}
    for ax, metric, ylab in ((axes[0], "auc", "AUC（总体阳性）"),
                             (axes[1], "brier", "Brier（越低越好）")):
        for key, (col, ls, lab) in style.items():
            sub = df_overall[(df_overall["model"] == key[0]) &
                             (df_overall["order"] == key[1])].sort_values("budget")
            if sub.empty:
                continue
            ax.plot(sub["budget"], sub[metric], ls, color=col, marker="o", ms=3.5, label=lab)
            ax.fill_between(sub["budget"], sub[f"{metric}_lo"], sub[f"{metric}_hi"],
                            color=col, alpha=0.12, lw=0)
        for _, r in df_overall[df_overall["order"] == "full"].iterrows():
            ax.axhline(r[metric], color="#888", ls=":", lw=1)
        ax.set_xlabel("题量 K")
        ax.set_ylabel(ylab)
        ax.set_xticks(list(BUDGETS))
    fu = df_overall[(df_overall["order"] == "full") & (df_overall["model"] == "logit")]
    if len(fu):
        axes[0].annotate(f"全 90 题 logit={fu['auc'].iloc[0]:.3f}", (5, fu["auc"].iloc[0]),
                         fontsize=7, color="#555", va="bottom")
        axes[1].annotate(f"全 90 题 logit={fu['brier'].iloc[0]:.3f}", (5, fu["brier"].iloc[0]),
                         fontsize=7, color="#555", va="bottom")
    axes[0].legend(fontsize=6.6, loc="lower right", framealpha=0.9)
    axes[0].set_title("A 题量与预测性能（val，阴影=聚类 bootstrap 95% CI）")
    axes[1].set_title("B 概率误差（Brier）")
    v.save(fig, "e_budget_curve.png", sub="e")

    # --- 2. 各群体曲线 ---------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, metric, ylab in ((axes[0], "ovr_auc", "one-vs-rest AUC"),
                             (axes[1], "ovr_recall", "该模式的多分类召回")):
        for g in pos_lab:
            sub = df_group[(df_group["order"] == "random") & (df_group["group"] == g) &
                           (df_group["metric"] == metric)].sort_values("budget")
            if sub.empty:
                continue
            adq = sub["adequacy"].iloc[0]
            ls = "-" if adq == "inference" else ("--" if adq == "exploratory" else ":")
            ng = int(sub["n_group_val"].iloc[0])
            ax.plot(sub["budget"], sub["value"], ls, color=v.GROUP_COLORS.get(g, "k"),
                    marker="o", ms=3, label=f"{g} (n={ng}, {adq})")
            ax.fill_between(sub["budget"], sub["lo"], sub["hi"],
                            color=v.GROUP_COLORS.get(g, "k"), alpha=0.10, lw=0)
        if metric == "ovr_auc":
            ax.axhline(0.5, color="#999", ls=":")
        ax.set_xlabel("题量 K")
        ax.set_ylabel(ylab)
        ax.set_xticks(list(BUDGETS))
    axes[0].legend(fontsize=6.2, loc="lower right")
    axes[0].set_title("C 各阳性模式可分性随题量变化（随机题序，多分类 logit）")
    axes[1].set_title("D 各模式召回（argmax 限 5 个阳性模式）")
    v.save(fig, "e_group_curve.png", sub="e")

    # --- 3. 下一题预期收益 ----------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    k0 = 10
    sub = df_gain[(df_gain["stratum_type"] == "group") & (df_gain["budget"] == k0)]
    top_items = list(pd.unique(sub.sort_values("mean_exp_eig", ascending=False)
                               .groupby("stratum").head(4)["item"]))
    labs = ["G0"] + list(pos_lab)
    mat = np.full((len(labs), len(top_items)), np.nan)
    for i, g in enumerate(labs):
        for j, it in enumerate(top_items):
            r = sub[(sub["stratum"] == g) & (sub["item"] == it)]
            if not r.empty:
                mat[i, j] = r["mean_exp_eig"].iloc[0]
    im = axes[0].imshow(mat, aspect="auto", cmap="YlOrRd")
    axes[0].set_yticks(range(len(labs)))
    axes[0].set_yticklabels(labs, fontsize=7)
    axes[0].set_xticks(range(len(top_items)))
    axes[0].set_xticklabels([f"S{int(i)}" for i in top_items], fontsize=6.6, rotation=90)
    fig.colorbar(im, ax=axes[0], label="期望信息增益 ΔH (nats)")
    axes[0].set_title(f"E 各风险群体最有效的题（K={k0}，固定高价值序）")
    for g in labs:
        xs, ys = [], []
        for k in BUDGETS:
            s = df_gain[(df_gain["stratum_type"] == "group") & (df_gain["budget"] == k) &
                        (df_gain["stratum"] == g)]
            if s.empty:
                continue
            xs.append(k)
            ys.append(s["mean_exp_eig"].max())
        axes[1].plot(xs, ys, marker="o", ms=3, color=v.GROUP_COLORS.get(g, "k"), label=g)
    axes[1].set_xlabel("题量 K")
    axes[1].set_ylabel("该群体最有效题的 ΔH (nats)")
    axes[1].legend(fontsize=7)
    axes[1].set_xticks(list(BUDGETS))
    axes[1].set_title("F 继续提问的边际收益随已答题数衰减")
    v.save(fig, "e_next_item_gain.png", sub="e")


# ==========================================================================
# SUMMARY.md
# ==========================================================================
def write_summary(OUT, df_overall, df_group, df_gvp, df_pair, df_gain, df_agree,
                  df_switch, checks, modal_group, font, n_tr, n_va, n_test,
                  hv_top5) -> None:
    L: list[str] = []
    A = L.append
    A("# EXP-01E 部分作答风险推断与下一题预期收益（SUMMARY）")
    A("")
    A(f"- 口径：冻结 R0（C1∨C2∨C3）；**train={n_tr} 拟合、val={n_va} 评估**。")
    A(f"- **test={n_test} 行本轮 0 次使用**（自检项 `test_split_untouched` 通过）；"
      "按规范由 Lead 在汇总阶段一次性确认（seed=20261021 的 test 复核）。")
    A(f"- 随机题序重复 {N_REPEATS} 次取均值；固定题序（高价值/static_greedy）与关联表全部 train-only。")
    A(f"- 探针：logit（主；540 one-hot + K/90，未答=NaN 单独占一列）、hgb（敏感性）；"
      f"阈值固定 {THRESH}；CI=聚类 bootstrap（pattern_hash，主表 {BOOT_REPS_MAIN} 次）。")
    A(f"- 泄漏自检 {checks['summary']['n_passed']}/{checks['summary']['n_checks']} 通过"
      f"（all_passed={checks['all_passed']}，见 e_leakage_checks.json）；"
      "另附注入泄漏的负控（JSON `negative_controls`）证明这些检验**有能力失败**。")
    A("")
    A("## 1. 部分作答能否预测总体阳性（val AUC）")
    A("")
    A("| 题序 | 模型 | K=5 | 10 | 15 | 20 | 30 | 40 | 90 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for order in ("random", "fixed_high_value", "static_greedy"):
        for mdl in MODELS:
            cells = []
            for k in list(BUDGETS):
                r = df_overall[(df_overall["order"] == order) &
                               (df_overall["model"] == mdl) &
                               (df_overall["budget"] == k)]
                cells.append(f"{r['auc'].iloc[0]:.3f}" if len(r) else "-")
            rf = df_overall[(df_overall["order"] == "full") & (df_overall["model"] == mdl)]
            cells.append(f"{rf['auc'].iloc[0]:.3f}" if len(rf) else "-")
            A(f"| {order} | {mdl} | " + " | ".join(cells) + " |")
    A("")
    sel = df_overall[(df_overall["model"] == "logit") & (df_overall["order"] == "random")]
    fl = df_overall[(df_overall["model"] == "logit") & (df_overall["order"] == "full")]
    A("logit/随机题序 AUC 95%CI：" + "；".join(
        f"K={int(r['budget'])} {r['auc']:.3f}[{r['auc_lo']:.3f},{r['auc_hi']:.3f}]"
        for _, r in sel.iterrows()))
    A(f"全 90 题 logit AUC={fl['auc'].iloc[0]:.3f}、Brier={fl['brier'].iloc[0]:.3f}；"
      f"Brier（logit/随机）K=5:{sel[sel.budget == 5]['brier'].iloc[0]:.3f} → "
      f"K=40:{sel[sel.budget == 40]['brier'].iloc[0]:.3f}。")
    A("校准（logit/随机，logit 尺度 OLS 斜率）：" + "，".join(
        f"K={int(r['budget'])} {r['calib_slope']:.2f}" for _, r in sel.iterrows()) +
      f"，K=90 {fl['calib_slope'].iloc[0]:.2f}。历史 OLS 斜率没有校准理想值 1 的解释，正式结果见 EXP-01-R3"
      "（排序/AUC 不受影响）。")
    A("")
    A("**题序说明（重要）**：`fixed_high_value` 前 5 题为 " +
      ", ".join("S%d" % (j + 1) for j in hv_top5) +
      "（= train 单题 AUC 前 5）。该题序由 **train 全样本单题 AUC 排序**得到，"
      "属事后最优式（用全 train 估计的）高价值题序，是**乐观上界而非可部署策略**"
      "（真实场景须先花样本估计题目价值，且题目价值随群体漂移，见 EXP-01C）。"
      "`static_greedy` 同为 train-only 的**固定**题序（训练阶段一次性生成，"
      "不是 per-subject 动态换题；旧标签 `greedy`）。")
    A("")
    A("## 2. 能否预测具体阳性模式（随机题序，多分类 logit，one-vs-rest AUC）")
    A("")
    A("| 群体 | n(val) | 判定 | " + " | ".join(f"K={k}" for k in BUDGETS) + " |")
    A("|---" * (len(BUDGETS) + 3) + "|")
    for g in POS_GROUPS:
        sub = df_group[(df_group["order"] == "random") & (df_group["group"] == g) &
                       (df_group["metric"] == "ovr_auc")].sort_values("budget")
        if sub.empty:
            continue
        A(f"| {g} | {int(sub['n_group_val'].iloc[0])} | {sub['adequacy'].iloc[0]} | " +
          " | ".join(f"{v:.3f}" for v in sub["value"]) + " |")
    t1 = df_group[(df_group["order"] == "random") & (df_group["group"] == "__overall__") &
                  (df_group["metric"] == "top1_all")].sort_values("budget")
    t1f = df_group[(df_group["budget"] == BUDGET_FULL) & (df_group["group"] == "__overall__") &
                   (df_group["metric"] == "top1_all")]
    A("")
    A("**G2/G5/G6 的 val n=15/58/75，one-vs-rest AUC 只作探索（G2 仅计数级）**。"
      "多分类 top-1（argmax 限 5 个阳性模式）：" +
      "，".join(f"K={int(r['budget'])} {r['value']:.3f}" for _, r in t1.iterrows()) +
      f"；K=90 {t1f['value'].iloc[0]:.3f}。one-vs-rest AUC 在 K≥20 时普遍 ≥0.96，"
      "这里的 top-1 分母含阴性且随机掩码已融合，"
      "正式阳性内部准确率请引用 R2 的逐次计分结果"
      "（one-vs-rest 的高 AUC 主要来自阳性 vs G0 的差距）。")
    A("")
    A("## 3. 关键假设：风险层相近时是否仍能分辨潜在模式")
    A("")
    A("**口径（全部同源，避免层不对齐）**：风险层 Dk = 样本内风险分数的**排名十分位**"
      "（等频；train 与 val 各自按自己的分数排，只用特征不用标签）。p_pos 控制时 train 侧"
      "分数为 3 折交叉拟合概率、val 侧为全 train 模型概率；total 控制时两侧都用 total。")
    A("")
    A("- `层规则` rule(Dk)=argmax_g P̂_train(g|Dk)（仅在 train 阳性内估计；层内 train 阳性<20 时退回全局众数）。")
    A("- `层规则` 列 = val 阳性中模型/规则一致率（可部署，规则不使用 val 标签）。")
    A("- `层规则期望` = Σ_k w_k·max_g P̂_train(g|Dk)，w_k=val 阳性在 Dk 的占比（同规则的期望值，用于交叉核对）。")
    A("- `风险层最优可达` = Σ_k w_k·max_g P̂_val(g|Dk)：允许事后用 val 标签挑每层众数，"
      "是**任何** decile-only 规则的上界，数学上必有 最优可达 >= 层规则实测。")
    A("- `增量vs规则`=模型−层规则；`增量vs最优`=模型−最优可达。**模型高于最优可达 = 使用了超出风险层的信息**"
      "（不再表述为“突破理论上界”）。")
    A("")
    A("| K | 层 | n_pos | 模型 top-1 | 层规则 | 层规则期望 | 风险层最优可达 | 增量vs规则 [95%CI] | 增量vs最优 [95%CI] | H(g｜Dk) |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    sub = df_gvp[(df_gvp["order"] == "random") & (df_gvp["control"] == "p_pos") &
                 (df_gvp["stratum"].isin(["pooled_high", "pooled_all"]))]
    for _, r in sub.sort_values(["budget", "stratum"]).iterrows():
        A(f"| {int(r['budget'])} | {r['stratum']} | {int(r['n_pos'])} | "
          f"{r['model_top1']:.3f} | {r['decile_rule_top1']:.3f} | "
          f"{r['decile_rule_expected_top1']:.3f} | {r['decile_only_optimum_val']:.3f} | "
          f"{r['increment_vs_rule']*100:+.1f}pp [{r['inc_vs_rule_lo']*100:+.1f},{r['inc_vs_rule_hi']*100:+.1f}] | "
          f"{r['increment_vs_optimum']*100:+.1f}pp [{r['inc_vs_opt_lo']*100:+.1f},{r['inc_vs_opt_hi']*100:+.1f}] | "
          f"{r['H_group_given_decile']:.3f} |")
    A("")
    dd = float(np.nanmax(np.abs(sub["decile_rule_top1"].to_numpy() -
                                sub["decile_only_optimum_val"].to_numpy())))
    A(f"**交叉核对**：train 估计的层规则与 val 事后最优层内众数在各层几乎完全一致"
      f"（最大差 {dd:.3f}），故增量结论对“基线用 train 估计还是用 val 标签估计”不敏感。"
      f"`层规则期望`（{sub['decile_rule_expected_top1'].min():.3f}~"
      f"{sub['decile_rule_expected_top1'].max():.3f}）低于实测"
      f"（{sub['decile_rule_top1'].min():.3f}~{sub['decile_rule_top1'].max():.3f}），"
      "反映 train→val 层内条件分布漂移（train 侧更平坦），不是口径错误；"
      "它只是同一条规则的期望值，不参与判定。")
    A("")
    hi = df_gvp[(df_gvp["order"] == "random") & (df_gvp["control"] == "p_pos") &
                (df_gvp["stratum"] == "pooled_high")].sort_values("budget")
    allp = df_gvp[(df_gvp["order"] == "random") & (df_gvp["control"] == "p_pos") &
                  (df_gvp["stratum"] == "pooled_all")].sort_values("budget")
    tot = df_gvp[(df_gvp["order"] == "random") & (df_gvp["control"] == "total") &
                 (df_gvp["stratum"] == "pooled_high")].sort_values("budget")
    if len(hi):
        r20 = hi[hi.budget == 20].iloc[0]
        A(f"**可引用结论（P(阳性) 十分位 6-10 合并，K=20）**：多分类 top-1 = "
          f"{r20['model_top1']*100:.1f}%，比“只知道风险层”的可部署规则基线 "
          f"{r20['decile_rule_top1']*100:.1f}% 高 {r20['increment_vs_rule']*100:+.1f} pp"
          f"（95%CI [{r20['inc_vs_rule_lo']*100:+.1f},{r20['inc_vs_rule_hi']*100:+.1f}]），"
          f"也比该层任何 decile-only 规则的事后最优可达 {r20['decile_only_optimum_val']*100:.1f}% "
          f"高 {r20['increment_vs_optimum']*100:+.1f} pp"
          f"（95%CI [{r20['inc_vs_opt_lo']*100:+.1f},{r20['inc_vs_opt_hi']*100:+.1f}]）"
          "→ **在同等总体风险水平下，部分作答确实带来了超出风险层的模式信息**。")
        A("")
        A("全部层（十分位 1-10 合并）：")
        A("增量vs规则：" + "；".join(
            f"K={int(r['budget'])} {r['increment_vs_rule']*100:+.1f}pp "
            f"[{r['inc_vs_rule_lo']*100:+.1f},{r['inc_vs_rule_hi']*100:+.1f}]"
            for _, r in allp.iterrows()) + "。")
        A("增量vs最优可达：" + "；".join(
            f"K={int(r['budget'])} {r['increment_vs_optimum']*100:+.1f}pp "
            f"[{r['inc_vs_opt_lo']*100:+.1f},{r['inc_vs_opt_hi']*100:+.1f}]"
            for _, r in allp.iterrows()) + "。")
        A("")
        decs = df_gvp[(df_gvp["order"] == "random") & (df_gvp["control"] == "p_pos") &
                      (df_gvp["budget"] == 20) & (df_gvp["stratum"].str.startswith("D"))]
        A("逐十分位（K=20）：" + "；".join(
            f"{r['stratum']}(n={int(r['n_pos'])},{int(r['n_groups_present'])}模式) "
            f"{r['increment_vs_rule']*100:+.1f}pp"
            for _, r in decs.iterrows()) + "。")
        A("*层内只出现 1 个阳性模式时（低/极高风险层常见），层规则、最优可达与模型都退化为常数，"
          "增量为 0 是结构性的，不可解读为“无信息”；可比的是 D6-D8 与 pooled_high。*")
    if len(tot):
        A("")
        A("**严重度对照（用 total 排名十分位替代 P(阳性) 分层）**：" + "；".join(
            f"K={int(r['budget'])} 模型 {r['model_top1']*100:.1f}% vs 层规则 "
            f"{r['decile_rule_top1']*100:.1f}%（{r['increment_vs_rule']*100:+.1f} pp，CI "
            f"[{r['inc_vs_rule_lo']*100:+.1f},{r['inc_vs_rule_hi']*100:+.1f}]）"
            f" vs 最优可达 {r['decile_only_optimum_val']*100:.1f}%"
            for _, r in tot.iterrows()) + "。")
    prb = df_pair[(df_pair["order"] == "random") & (df_pair["control"] == "p_pos") &
                  (df_pair["stratum"] == "pooled_high") & (df_pair["pair"] == "G3_vs_G7")]
    prt = df_pair[(df_pair["order"] == "random") & (df_pair["control"] == "total") &
                  (df_pair["stratum"] == "pooled_high") & (df_pair["pair"] == "G3_vs_G7")]
    if len(prb):
        A("")
        A("层内 G3 vs G7 两两 AUC（p_pos 分层，" + "；".join(
            f"K={int(r['budget'])} {r['auc']:.3f}[{r['lo']:.3f},{r['hi']:.3f}]"
            for _, r in prb.iterrows()) + "）。")
    if len(prt):
        A("层内 G3 vs G7 两两 AUC（total 分层，" + "；".join(
            f"K={int(r['budget'])} {r['auc']:.3f}[{r['lo']:.3f},{r['hi']:.3f}]"
            for _, r in prt.iterrows()) + "）。**关键**：C1 由 total 定义（G3 必 total<70、"
          "G7 必 total>=70），total 分层已扣掉这条规则结构，而两两 AUC 几乎不变 "
          "→ 剩余可分性来自作答形状而非规则结构；top-1 增量在 total 分层下缩小，"
          "是因为层内众数占比本身已达 83%，增量空间被先验吃掉。")
    A("")
    A("## 4. 不同风险状态下继续问某题的预期收益（供 EXP-03）")
    A("")
    A("定义（候选 j，w_v=P(x_j=v|已答) 用 train top-3 关联近似）："
      "Δp=E_v|p(state,k_j=v)-p(state)|；ΔBrier=p(1-p)-E_v[p_v(1-p_v)]；ΔH=H(p)-E_v H(p_v)。"
      f"状态取 {GAIN_ORDER} 前 K 题。**ΔH/ΔBrier 都是模型内量，依赖概率校准；"
      "本探针校准斜率仅 0.04-0.19（严重偏自信），所以它们只能作同一模型内的相对排序，"
      "绝对值不可跨模型比较；EXP-03 若要用，必须先做 Platt/等距校准。**")
    A("")
    A("| 群体 | K=10 最有效 5 题（按 ΔH） | ΔH top1 [95%CI] |")
    A("|---|---|---|")
    for g in ("G0",) + POS_GROUPS:
        s = df_gain[(df_gain["stratum_type"] == "group") & (df_gain["budget"] == 10) &
                    (df_gain["stratum"] == g)].sort_values("mean_exp_eig", ascending=False)
        if s.empty:
            continue
        r0 = s.iloc[0]
        A(f"| {g} | " + ", ".join(f"S{int(i)}" for i in s["item"].head(5)) +
          f" | {r0['mean_exp_eig']:.3f} [{r0['eig_lo']:.3f},{r0['eig_hi']:.3f}] |")
    sw = df_switch[df_switch["stratum_type"] == "risk_decile"].sort_values("budget")
    if len(sw):
        A("")
        A("**不同风险状态下最优下一题不同**（量化）：" + "；".join(
            f"K={int(r['budget'])} 十个风险十分位的 top-1 共 "
            f"{int(r['n_distinct_top1'])} 个不同题号、相对 D5 更换率 "
            f"{r['switch_rate_vs_ref']*100:.0f}%"
            for _, r in sw.iterrows()) + "。")
    swg = df_switch[df_switch["stratum_type"] == "group"].sort_values("budget")
    if len(swg):
        A("按群体：" + "；".join(
            f"K={int(r['budget'])} top-1 共 {int(r['n_distinct_top1'])}/6 个不同、"
            f"相对 G0 更换率 {r['switch_rate_vs_ref']*100:.0f}%"
            for _, r in swg.iterrows()) + "。")
    ag = df_agree[df_agree["stratum_type"] == "risk_decile"]
    agg = df_agree[df_agree["stratum_type"] == "group"]
    if len(ag):
        A(f"收益排序一致性（Spearman）：风险十分位间中位数 {ag['spearman'].median():.3f}"
          f"（{ag['spearman'].min():.3f}~{ag['spearman'].max():.3f}），"
          f"群体间中位数 {agg['spearman'].median():.3f} → 最优题序不可跨风险层复用。")
    A("")
    A("## 5. 判定、替代解释与局限")
    A("")
    A("- **支持**：部分作答可预测总体阳性（K=15 起 AUC≥0.93），K≥20 后逼近全卷；"
      "各阳性模式 one-vs-rest AUC 随 K 单调上升。")
    A("- **支持（关键假设，受限）**：①控制 **P(阳性)** 层后模型稳定超过层规则基线，"
      "并超过 decile-only 事后最优可达（增量 CI 下界 > 0）；"
      "②但改用 **total（严重度）** 分层后，K≤15 时模型**低于**层规则基线，"
      "K=20 基本持平（CI 含 0），只有 K≥30 才显著为正。"
      "**结论**：超出风险层的模式信息确实存在，但其中很大一部分可被严重度（total）单独解释；"
      "只有在已答题数 ≥30 时，模式信息才稳定超出严重度层。不应表述为“少量题即可识别模式”。")
    A("- **替代解释（已尽力排除）**：①泄漏——状态只含已答信息：未答位置的真实分数换成随机值后"
      "特征矩阵与预测均逐位不变、结构探针（列数=90*6+1、末列=已答数/90、每题 1 个状态位、"
      "未答位计数=90−K）通过、列与系数同步置换后打分不变、手算线性式与 predict 一致"
      "（自检 c/d/e/h）；并做了注入泄漏负控——把 total+y 拼进特征时结构探针立即返回 False、"
      f"把 y 当特征重训后 val AUC={checks.get('negative_controls', {}).get('leaky_val_auc_at_K20', float('nan')):.3f}"
      f"（诚实模型 {checks.get('negative_controls', {}).get('honest_val_auc_at_K20', float('nan')):.3f}），"
      "说明上述检验有能力失败、而正式结果未触发；"
      "②规则定义——G7 逻辑上必然满足 C1/C2，但在 total 分层（G3/G7 的 total 区间不重叠）下"
      "G3 vs G7 的 AUC 仍为 0.97~0.999，故两两可分性不能由规则结构解释；"
      "能由规则结构解释的是 top-1 增量在 total 分层下变小（层内众数已达 83%）；"
      "③小样本——G2/G5/G6 的 val 为 15/58/75，只作探索；④多重比较——层内比较不作显著性宣称。")
    A("- **局限**：argmax 限制在阳性模式；阈值固定 0.5；收益是未校准模型内的相对量；"
      f"固定题序（高价值/static_greedy）为 train-only 事后最优式上界；"
      f"随机题序仅重复 {N_REPEATS} 次；test 尚未外部确认。")
    A("")
    A("## 6. 文件")
    A("")
    A("- outputs/e/：" + "、".join((
        "e_overall_performance.csv", "e_group_performance.csv",
        "e_group_vs_positive.csv", "e_group_pair_within_decile.csv",
        "e_next_item_gain.csv", "e_next_item_stratum_agreement.csv",
        "e_next_item_top1_switch.csv", "e_order_definition.json",
        "e_leakage_checks.json", "SUMMARY.md")))
    A("- outputs/figures/e/：" + "、".join((
        "e_budget_curve.png", "e_group_curve.png", "e_next_item_gain.png")))
    A(f"- 脚本：scripts/e_probe.py + src/exp01_probe.py（字体 {font}）")
    A("")
    text = "\n".join(L) + "\n"
    if len(L) + 1 > 120:
        text = "\n".join(L[:118]) + f"\n…（截断，原文 {len(L)+1} 行）\n"
    (OUT / "SUMMARY.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
