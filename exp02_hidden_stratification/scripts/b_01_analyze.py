r"""EXP-02B 第二步：提前停止的影响（8 格网格 / 停止分布 / 反事实挽回 / 组件归因）。

规范 2.8 + `OUTPUT_CONVENTIONS.md` v1。

反事实回放的做法（规范 2.8 要求"从同一 State 继续"）
----------------------------------------------------
早停只影响**记录**，不影响环境：`run_batch` 里被停止的受测者在后台继续被同一策略提问，
概率轨迹逐题记录到 `k_max=40`。因此"继续作答"的反事实不是重跑，而是**读同一条轨迹上
stop_step 之后的那些步**——同一起始状态、同一策略、同一分类器、逐题相同。脚本另外
对齐了两件事：(1) 已写入 `_traces/` 的 `p_cal_trace` 与重算前缀逐位相等；
(2) 前 k 题的题号/分数与轨迹一致。

必答项 → 产物
-------------
| 必答 | 产物 |
|---|---|
| 早停是否抬高某些群体漏报 | `b_group_earlystop.csv` |
| 谁最容易被提前判阴 | `b_who_stopped_early.csv` |
| 继续能挽回多少 | `b_counterfactual_recovery.csv` |
| 问题在哪一环（选题/分类/停止） | `b_component_attribution.csv`（受控替换 + 配对检验） |
| 少量追加即可挽回的漏报占比 | `b_counterfactual_recovery.csv` 的 `recovered_within_*` |
| 8 格结果 | `b_grid_results.csv`（`historical_rl` 两格 = not_comparable） |

运行
----
    python exp02_hidden_stratification\scripts\b_00_run.py
    python exp02_hidden_stratification\scripts\b_01_analyze.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import ab_common as AB  # noqa: E402
from exp02 import config as C  # noqa: E402
from exp02 import evaluate as V  # noqa: E402
from exp02 import viz  # noqa: E402

OUT = C.SUB_DIRS["b"]
SCOPE = V.INFO_SCOPE_ANSWERED_K
PRIMARY_SPEC = AB.PRIMARY_SPEC
PRIMARY_TAU = 0.15
TAUS = (0.10, 0.15, 0.25)
FIXED_KS = (10, 20, 40)
PRIMARY_K = 20
POLICIES = (C.FIXED_HIGH_VALUE, C.STATIC_GREEDY, C.DYNAMIC_GREEDY)
CLFS = ("logit", "hgb")
HORIZON = AB.K_MAX
GROUP_ORDER = ("G2", "G3", "G5", "G6", "G7")
STRATA_COLS = ("group", "flip_bin", "severity_quintile", "hard_tier")


def _levels(series) -> np.ndarray:
    def conv(v):
        if v is None or v is pd.NA:
            return "NA"
        if isinstance(v, float) and np.isnan(v):
            return "NA"
        return str(v)
    return pd.Series(series).map(conv).to_numpy(dtype=object)


# ==========================================================================
# 装配
# ==========================================================================
def cell_stop_tag(policy, tau, clf):
    return AB.run_tag(policy, "val", C.SPLIT_SEED, AB.K_MAX, f"stop{tau}__clf-{clf}")


def cell_fixed_tag(policy, clf):
    if clf == "logit":
        return AB.run_tag(policy, "val", C.SPLIT_SEED, AB.K_MAX)
    return AB.run_tag(policy, "val", C.SPLIT_SEED, AB.K_MAX, f"clf-{clf}")


def build(ctx):
    """返回 {(mode, policy, clf, k_or_tau): dict(p, p_cal, pred, stop_step, thr)}。"""
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    y = st["y"].to_numpy(int)
    # 校准器：每个 (policy, clf) 一个（跨步长池化，calib 上拟合）
    probes = {"logit": None}
    if ctx.hgb is not None:
        probes["hgb"] = AB.HGBAdapter(ctx.hgb)
    calib = {}
    for clf, probe in probes.items():
        for policy in POLICIES:
            cachef = AB.CACHE_SUB / f"b_calib__{policy}__{clf}.npz"
            raw = np.load(cachef, allow_pickle=False)["p"] if cachef.exists() else None
            if raw is None:
                run, _ = AB.run_cell(ctx, "calib", policy, k_max=AB.K_MAX, probe=probe)
                raw = run.p
                np.savez_compressed(C.assert_private_path(cachef), p=raw,
                                    y=ctx.strata.iloc[ctx.ids["calib"]]["y"].to_numpy(int))
            cal = AB.fit_platt_global(ctx.strata.iloc[ctx.ids["calib"]]["y"].to_numpy(int), raw)
            pc = AB.apply_platt(cal, raw)
            pooled = pc[:, 1:].ravel()
            yb = np.repeat(ctx.strata.iloc[ctx.ids["calib"]]["y"].to_numpy(int),
                           pc.shape[1] - 1)
            ok = np.isfinite(pooled)
            calib[(policy, clf)] = dict(
                cal=cal,
                thr=float(AB.threshold_spec(yb[ok], pooled[ok], PRIMARY_SPEC)["threshold"]),
            )
    cells = {}
    for clf in probes:
        for policy in POLICIES:
            run = AB.load_run(cell_fixed_tag(policy, clf))
            cells[("fixed", policy, clf, None)] = _pack(run, calib[(policy, clf)])
            for tau in TAUS:
                try:
                    r = AB.load_run(cell_stop_tag(policy, tau, clf))
                except FileNotFoundError:
                    continue
                cells[("stop", policy, clf, tau)] = _pack(r, calib[(policy, clf)])
    return st, y, cells, calib


def _pack(run, calinfo):
    pc = AB.apply_platt(calinfo["cal"], run.p)
    rows = np.arange(run.n)
    k = run.stop_step.astype(int)
    p_stop = pc[rows, k]
    return {
        "pc": pc, "p_raw": run.p, "stop_step": k, "thr": calinfo["thr"],
        "pred": (p_stop >= calinfo["thr"]).astype(int),
        "p_stop": p_stop,
        "items": run.items, "answers": run.answers, "n_asked": run.n_asked,
        "stop_reason": run.stop_reason,
    }


# ==========================================================================
# 8 格网格
# ==========================================================================
def grid_results(st, y, cells, boot, M):
    pos = y == 1
    neg = ~pos
    group = st["group"].to_numpy(dtype=object)
    hard = st["hard_positive"].to_numpy(bool)
    rows = []
    keys = []
    for (mode, policy, clf, tau), d in cells.items():
        if clf != "logit":
            continue
        if mode == "fixed":
            for k in FIXED_KS:
                keys.append((mode, policy, clf, None, k, "fixed", d))
        else:
            keys.append((mode, policy, clf, tau, None, "early_stop", d))
    # 同一 (policy,clf) 内的 bootstrap：慢慢算即可（人数 2156，行数少）
    for mode, policy, clf, tau, k, label, d in keys:
        if mode == "fixed":
            pred = (d["pc"][:, k] >= d["thr"]).astype(np.int8)
            score = d["pc"][:, k]
            n_items = np.full(y.size, k)
            stop = np.full(y.size, k)
        else:
            pred = d["pred"]
            score = d["p_stop"]
            n_items = d["stop_step"]
            stop = d["stop_step"]
        rec = []
        spec = []
        g3 = []
        for ix in boot:
            p_ = pos[ix]
            n_ = neg[ix]
            if p_.any():
                rec.append(pred[ix][p_].mean())
            if n_.any():
                spec.append(1 - pred[ix][n_].mean())
            m3 = (group[ix] == "G3") & (y[ix] == 1)
            if m3.any():
                g3.append(pred[ix][m3].mean())
        bm = V.binary_metrics(y, pred=pred, score=score, info_scope=SCOPE)
        gm = V.group_metrics(y, pred, group, score=score, info_scope=SCOPE)
        wg = AB.worst_group_recall_checked(gm, groups=C.PRIMARY_GROUPS, min_n=C.MIN_N_INFER)
        lo, hi = AB.ci_percentile(rec)
        rows.append({
            "info_scope": SCOPE, "cell": f"{policy}__{label}"
            f"{'' if k is None else k}{'' if tau is None else f'_tau{tau}'}",
            "policy": policy, "classifier": clf, "mode": label,
            "K": k, "tau": tau, "subset": "val",
            "N": int(y.size), "positives": int(pos.sum()),
            "recall": float(bm["recall"]), "specificity": float(1 - pred[neg].mean()),
            "recall_ci_low": lo, "recall_ci_high": hi,
            "auc": float(roc_auc_score(y, score)),
            "pr_auc": float(average_precision_score(y, score)),
            "gate_recall": bm.get("gate_recall"),
            "fn": int(bm["fn"]), "fp": int(bm["fp"]),
            "miss_rate": float(1 - bm["recall"]),
            "mean_items": float(n_items.mean()),
            "median_items": float(np.median(n_items)),
            "p90_items": float(np.percentile(n_items, 90)),
            "share_stopped_early": float((stop < HORIZON).mean()),
            "hard_positive_recall": float(pred[hard].mean()),
            "G3_recall": float(pred[(group == "G3") & pos].mean()),
            "worst_group_recall": wg["worst_recall"], "worst_group": wg["worst_group"],
            "n_groups_used": wg["n_groups_used"],
            "threshold_from_calib": float(d["thr"]),
            "spec_target": PRIMARY_SPEC, "degenerate": False,
        })
    df = pd.DataFrame(rows)
    # historical_rl：不可比较（两格都标）
    for m in ("fixed", "early_stop"):
        df = pd.concat([df, pd.DataFrame([{
            **AB.P.not_comparable_row(), "info_scope": SCOPE,
            "cell": f"historical_rl__{m}", "policy": C.HISTORICAL_RL,
            "classifier": "n/a", "mode": m, "K": PRIMARY_K if m == "fixed" else None,
            "tau": None if m == "fixed" else PRIMARY_TAU, "subset": "val",
            "N": int(y.size), "positives": int(pos.sum()),
        }])], ignore_index=True)
    return df


# ==========================================================================
# 停止点分布
# ==========================================================================
def stop_point_dist(st, y, cells):
    rows = []
    buckets = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 39), (40, 40)]
    for (mode, policy, clf, tau), d in cells.items():
        if mode != "stop":
            continue
        k = d["stop_step"]
        pred = d["pred"]
        for subset, m in (("all", np.ones(y.size, bool)),
                          ("true_positive", y == 1),
                          ("true_negative", y == 0),
                          ("stopped_negative_tp", (y == 1) & (pred == 0)),
                          ("stopped_negative_tn", (y == 0) & (pred == 0)),
                          ("stopped_positive", pred == 1)):
            n = int(m.sum())
            for lo, hi in buckets:
                c = int(((k >= lo) & (k <= hi) & m).sum())
                rows.append({
                    "info_scope": SCOPE, "policy": policy, "classifier": clf, "tau": tau,
                    "subset": subset, "bucket": f"{lo}-{hi}", "n": c,
                    "N_subset": n, "share": float(c / n) if n else np.nan,
                    "gate_recall": AB.gate(n),
                })
    return pd.DataFrame(rows)


# ==========================================================================
# 反事实挽回
# ==========================================================================
def counterfactual(st, y, cells, verbose=True):
    group = st["group"].to_numpy(dtype=object)
    hard = st["hard_positive"].to_numpy(bool)
    near = st["hard_near_boundary"].to_numpy(bool)
    c1 = ctx_c1c2c3["c1"]; c2 = ctx_c1c2c3["c2"]; c3 = ctx_c1c2c3["c3"]
    rows, per_person = [], []
    for (mode, policy, clf, tau), d in cells.items():
        if mode != "stop":
            continue
        pc = d["pc"]
        thr = d["thr"]
        k = d["stop_step"]
        pred = d["pred"]
        n = y.size
        later = np.full(n, np.inf)          # 首次恢复的题量
        for i in range(n):
            tail = pc[i, k[i] + 1: HORIZON + 1]
            hit = np.where(tail >= thr)[0]
            if hit.size:
                later[i] = k[i] + 1 + int(hit[0])
        recovered = np.isfinite(later)
        added = np.where(recovered, later - k, np.nan)
        final_p = pc[:, HORIZON]
        final_pred = (final_p >= thr).astype(int)
        re_rev = recovered & (final_p < thr)
        # 触发翻转的题号（恢复那一步问的题）
        col = np.zeros(n, dtype=int)
        if recovered.any():
            col[recovered] = np.clip(
                later[recovered].astype(int) - 1, 0, d["items"].shape[1] - 1)
        change_item = np.where(recovered, d["items"][np.arange(n), col], -1)
        masks = {
            "stopped_negative_true_positive": (y == 1) & (pred == 0),
            "stopped_negative_true_negative": (y == 0) & (pred == 0),
            "stopped_positive_all": pred == 1,
            "all_true_positive": y == 1,
        }
        for subset, m in masks.items():
            idx = np.where(m)[0]
            if idx.size == 0:
                continue
            a = added[idx]
            a = a[np.isfinite(a)]
            rows.append({
                "info_scope": SCOPE, "policy": policy, "classifier": clf, "tau": tau,
                "subset": subset, "n": int(idx.size),
                "share_of_that_subset": float(idx.size / max(1, int(m.sum()))),
                "recovered_n": int(np.isfinite(added[idx]).sum()),
                "recovered_rate": float(np.isfinite(added[idx]).mean()),
                "median_added_items": float(np.median(a)) if a.size else np.nan,
                "p25_added_items": float(np.percentile(a, 25)) if a.size else np.nan,
                "p75_added_items": float(np.percentile(a, 75)) if a.size else np.nan,
                "recovered_within_5": int((a <= 5).sum()),
                "recovered_within_10": int((a <= 10).sum()),
                "recovered_within_15": int((a <= 15).sum()),
                "recovered_within_20": int((a <= 20).sum()),
                "re_reversed_n": int(re_rev[idx].sum()),
                "final_positive_at_horizon": int(final_pred[idx].sum()),
                "horizon": int(HORIZON),
                "gate_recall": AB.gate(int(idx.size)),
                "note": "recovered_* 指在 40 题视界内、沿用同一策略继续提问后重新越过判定阈值",
            })
            for i in idx:
                per_person.append({
                    "policy": policy, "classifier": clf, "tau": tau, "subset": subset,
                    "row": int(i), "stop_step": int(k[i]),
                    "p_stop": float(pc[i, k[i]]), "pred": int(pred[i]),
                    "y_true": int(y[i]), "group_true": str(group[i]),
                    "hard_positive": bool(hard[i]), "hard_near_boundary": bool(near[i]),
                    "recovered": bool(recovered[i]),
                    "first_recovery_step": int(later[i]) if recovered[i] else None,
                    "added_items": float(added[i]) if recovered[i] else None,
                    "change_item": int(change_item[i]) if recovered[i] else None,
                    "re_reversed": bool(re_rev[i]),
                    "p_at_horizon": float(final_p[i]),
                    "final_pred_at_horizon": int(final_pred[i]),
                    "full90_c1": int(c1[i]), "full90_c2": int(c2[i]), "full90_c3": int(c3[i]),
                })
    if verbose:
        print(f"[counterfactual] 逐人记录 {len(per_person)} 条 -> outputs/_traces/")
    AB.write_private_jsonl(per_person, C.TRACE_DIR / "b_counterfactual" / "per_person.jsonl")
    # 变化最大的追加题（哪些题最常把判阴翻回阳性）
    item_rows = []
    df_pp = pd.DataFrame(per_person)
    if len(df_pp):
        sub = df_pp[df_pp["subset"] == "stopped_negative_true_positive"]
        sub = sub[sub["recovered"] & sub["change_item"].notna()]
        for (policy, tau), part in sub.groupby(["policy", "tau"]):
            vc = part["change_item"].astype(int).value_counts().head(10)
            for item, cnt in vc.items():
                item_rows.append({
                    "info_scope": SCOPE, "policy": policy, "tau": tau,
                    "item": int(item), "n_flips": int(cnt),
                    "share_of_recovered": float(cnt / len(part)),
                })
    return pd.DataFrame(rows), pd.DataFrame(item_rows)


ctx_c1c2c3 = {}


# ==========================================================================
# 组件归因（受控替换）
# ==========================================================================
def component_attribution(st, y, cells, boot):
    pos = y == 1
    neg = ~pos
    group = st["group"].to_numpy(dtype=object)
    hard = st["hard_positive"].to_numpy(bool)
    masks = {"all_positive": pos, "hard_positive": hard,
             "G3": (group == "G3") & pos, "G7": (group == "G7") & pos}
    rows = []

    def _pred(key, k=None):
        mode, policy, clf, tau = key
        d = cells[(mode, policy, clf, tau)]
        if mode == "fixed":
            kk = 20 if k is None else int(k)
            return ((d["pc"][:, kk] >= d["thr"]).astype(np.int8),
                    np.full(d["stop_step"].size, kk, dtype=float))
        return d["pred"], d["stop_step"].astype(float)

    def _compare(swap, a_key, b_key, controlled, note, a_k=None, b_k=None):
        preda, na = _pred(a_key, a_k)
        predb, nb = _pred(b_key, b_k)
        for subset, m in masks.items():
            dd = []
            for ix in boot:
                mm = m[ix]
                if mm.any():
                    dd.append(preda[ix][mm].mean() - predb[ix][mm].mean())
            lo, hi = AB.ci_percentile(dd)
            mc = V.mcnemar_exact(y[m], preda[m], predb[m])
            rows.append({
                "info_scope": SCOPE, "swap": swap, "controlled_for": controlled,
                "method_a": f"{a_key[1]}__{a_key[2]}__{a_key[0]}"
                            f"{'' if a_key[3] is None else f'_{a_key[3]}'}"
                            f"{'' if a_k is None else f'_K{a_k}'}",
                "method_b": f"{b_key[1]}__{b_key[2]}__{b_key[0]}"
                            f"{'' if b_key[3] is None else f'_{b_key[3]}'}"
                            f"{'' if b_k is None else f'_K{b_k}'}",
                "policy_a": a_key[1], "policy_b": b_key[1],
                "classifier_a": a_key[2], "classifier_b": b_key[2],
                "subset": subset, "metric": "recall",
                "N": int(m.sum()), "positives": int(m.sum()),
                "recall_a": float(preda[m].mean()), "recall_b": float(predb[m].mean()),
                "point": float(preda[m].mean() - predb[m].mean()),
                "lo": lo, "hi": hi,
                "p_value_recommended": mc["p_value"], "test": "mcnemar_exact",
                "mcnemar_b": mc["b"], "mcnemar_c": mc["c"],
                "p_boot_descriptive": AB.p_from_boot(dd),
                "mean_items_a": float(na.mean()), "mean_items_b": float(nb.mean()),
                "delta_items": float(na.mean() - nb.mean()),
                "spec_a": float(1 - preda[neg].mean()), "spec_b": float(1 - predb[neg].mean()),
                "spec_gap": float(predb[neg].mean() - preda[neg].mean()),
                "gate_recall": AB.gate(int(m.sum())),
                "delta_equivalence": V.delta_equivalence(
                    float(preda[m].mean() - predb[m].mean()), lo, hi),
                "note": note,
            })

    # A. 只换停止规则（同选题、同分类器）—— 固定 vs 早停、以及两种 τ 之间
    for policy in POLICIES:
        if ("stop", policy, "logit", PRIMARY_TAU) not in cells:
            continue
        _compare("stop_rule", ("fixed", policy, "logit", None),
                 ("stop", policy, "logit", PRIMARY_TAU), "policy+classifier",
                 "固定 40 题 vs 早停 τ=0.15", a_k=40)
        _compare("stop_rule", ("fixed", policy, "logit", None),
                 ("stop", policy, "logit", PRIMARY_TAU), "policy+classifier",
                 "固定 20 题 vs 早停 τ=0.15", a_k=20)
        _compare("stop_rule", ("stop", policy, "logit", 0.10),
                 ("stop", policy, "logit", 0.25), "policy+classifier",
                 "停止规则松紧：τ=0.10 vs τ=0.25（同一选题、同一分类器）")
    # B. 只换选题（同分类器、同停止规则 / 同题量）
    for policy in POLICIES:
        if policy == C.STATIC_GREEDY:
            continue
        if ("stop", policy, "logit", PRIMARY_TAU) in cells:
            _compare("item_selection", ("stop", policy, "logit", PRIMARY_TAU),
                     ("stop", C.STATIC_GREEDY, "logit", PRIMARY_TAU),
                     "classifier+stop_rule",
                     "同一早停规则下换选题（对照 static_greedy）")
            _compare("item_selection", ("fixed", policy, "logit", None),
                     ("fixed", C.STATIC_GREEDY, "logit", None), "classifier+budget",
                     "同一固定题量 K=20 下换选题（对照 static_greedy）", a_k=20, b_k=20)
    # C. 只换分类器（同选题、同停止规则 / 同题量）
    for policy in (C.FIXED_HIGH_VALUE, C.STATIC_GREEDY):
        if ("stop", policy, "hgb", PRIMARY_TAU) not in cells:
            continue
        _compare("classifier", ("stop", policy, "hgb", PRIMARY_TAU),
                 ("stop", policy, "logit", PRIMARY_TAU), "policy+stop_rule",
                 "同一早停规则下换分类器（logit vs HGB）")
        _compare("classifier", ("fixed", policy, "hgb", None),
                 ("fixed", policy, "logit", None), "policy+budget",
                 "同一固定题量 K=20 下换分类器", a_k=20, b_k=20)
    df = pd.DataFrame(rows)
    if len(df):
        df = AB.add_fdr(df, p_col="p_value_recommended", q_col="q_bh")
    return df


# ==========================================================================
# 分组影响 / 谁被提前判阴
# ==========================================================================
def group_earlystop(st, y, cells, boot):
    pos = y == 1
    group = st["group"].to_numpy(dtype=object)
    rows = []
    groups = {g: (group == g) & pos for g in GROUP_ORDER}
    groups["hard_positive"] = st["hard_positive"].to_numpy(bool)
    groups["hard_near_boundary"] = st["hard_near_boundary"].to_numpy(bool)
    for policy in POLICIES:
        if ("stop", policy, "logit", PRIMARY_TAU) not in cells:
            continue
        d = cells[("stop", policy, "logit", PRIMARY_TAU)]
        preds = d["pred"]
        n_items = d["stop_step"]
        f = cells[("fixed", policy, "logit", None)]
        predf40 = (f["pc"][:, 40] >= f["thr"]).astype(np.int8)
        predf20 = (f["pc"][:, 20] >= f["thr"]).astype(np.int8)
        for g, m in groups.items():
            if not m.any():
                continue
            for name, base in (("fixed40", predf40), ("fixed20", predf20)):
                dd = []
                for ix in boot:
                    mm = m[ix]
                    if mm.any():
                        dd.append(preds[ix][mm].mean() - base[ix][mm].mean())
                lo, hi = AB.ci_percentile(dd)
                mc = V.mcnemar_exact(y[m], preds[m], base[m])
                rows.append({
                    "info_scope": SCOPE, "policy": policy, "classifier": "logit",
                    "tau": PRIMARY_TAU, "group": g,
                    "kind": ("primary" if g in C.PRIMARY_GROUPS
                             else "exploratory" if g in C.EXPLORATORY_GROUPS
                             else "aggregate"),
                    "compared_to": name, "N": int(m.sum()), "positives": int(m.sum()),
                    "recall": float(preds[m].mean()),
                    "recall_earlystop": float(preds[m].mean()),
                    "recall_fixed": float(base[m].mean()),
                    "point": float(preds[m].mean() - base[m].mean()),
                    "lo": lo, "hi": hi,
                    "p_value_recommended": mc["p_value"], "test": "mcnemar_exact",
                    "mcnemar_b": mc["b"], "mcnemar_c": mc["c"],
                    "fn_earlystop": int((preds[m] == 0).sum()),
                    "fn_fixed": int((base[m] == 0).sum()),
                    "mean_items_earlystop": float(n_items[m].mean()),
                    "mean_items_fixed": 40.0 if name == "fixed40" else 20.0,
                    "gate_recall": AB.gate(int(m.sum())),
                    "delta_equivalence": V.delta_equivalence(
                        float(preds[m].mean() - base[m].mean()), lo, hi),
                })
    df = pd.DataFrame(rows)
    return AB.add_fdr(df, p_col="p_value_recommended", q_col="q_bh") if len(df) else df


def who_stopped_early(st, y, cells):
    st = st.copy()
    st["hard_tier"] = np.where(st["hard_near_boundary"], "near_boundary",
                               np.where(st["hard_positive"], "hard_rest", "other"))
    rows = []
    for policy in POLICIES:
        key = ("stop", policy, "logit", PRIMARY_TAU)
        if key not in cells:
            continue
        d = cells[key]
        pred = d["pred"]
        neg_stop = pred == 0
        n_neg_stop = int(neg_stop.sum())
        for dim in STRATA_COLS:
            lv = _levels(st[dim])
            for level in sorted(pd.unique(lv)):
                m = neg_stop & (lv == level)
                n = int(m.sum())
                if n == 0:
                    continue
                rows.append({
                    "info_scope": SCOPE, "policy": policy, "tau": PRIMARY_TAU,
                    "dim": dim, "level": level,
                    "n_stopped_negative": n,
                    "share_of_stopped_negative": float(n / max(1, n_neg_stop)),
                    "n_positive_in_level": int(((y == 1) & (lv == level)).sum()),
                    "miss_rate_in_level": float(
                        ((y == 1) & (lv == level) & neg_stop).sum()
                        / max(1, ((y == 1) & (lv == level)).sum())),
                    "mean_stop_step": float(d["stop_step"][m].mean()),
                    "gate_recall": AB.gate(int(((y == 1) & (lv == level)).sum())),
                })
    return pd.DataFrame(rows)


# ==========================================================================
# 图
# ==========================================================================
def figures(st, y, cells, grid, cf):
    import matplotlib.pyplot as plt
    viz.setup_style()
    made = []
    pos = y == 1
    group = st["group"].to_numpy(dtype=object)

    # 图 4：固定题量 vs 早停的分组性能对照
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    labels, wrong = [], []
    for policy in POLICIES:
        d = cells[("stop", policy, "logit", PRIMARY_TAU)]
        f = cells[("fixed", policy, "logit", None)]
        preds = d["pred"]
        predf = (f["pc"][:, 20] >= f["thr"]).astype(np.int8)
        gs = [g for g in GROUP_ORDER if ((group == g) & pos).any()]
        x = np.arange(len(gs))
        w = 0.38
        axes[0].bar(x - w / 2, [predf[(group == g) & pos].mean() for g in gs], w,
                    label=f"固定 K=20 · {policy}", alpha=0.55)
        axes[0].bar(x + w / 2, [preds[(group == g) & pos].mean() for g in gs], w,
                    label=f"早停 τ={PRIMARY_TAU} · {policy}", alpha=0.9)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(gs)
        axes[0].set_ylabel("分组召回")
        axes[0].set_title("固定题量 vs 早停：分组召回", fontsize=8)
        axes[0].legend(fontsize=5, frameon=False, ncol=2)
        # 题量
        labels.append(policy)
        wrong.append([20, d["stop_step"].mean()])
    axes[1].bar(np.arange(len(labels)) - 0.2, [20] * len(labels), 0.4,
                label="固定 K=20", alpha=0.55)
    axes[1].bar(np.arange(len(labels)) + 0.2,
                [cells[("stop", p, "logit", PRIMARY_TAU)]["stop_step"].mean()
                 for p in labels], 0.4, label=f"早停 τ={PRIMARY_TAU}（平均题量）")
    axes[1].set_xticks(np.arange(len(labels)))
    axes[1].set_xticklabels(labels, fontsize=7)
    axes[1].set_ylabel("平均题量")
    axes[1].set_title("平均题量", fontsize=8)
    axes[1].legend(fontsize=6, frameon=False)
    fig.suptitle(f"图4 固定题量 vs 早停（val，同分类器同阈值，τ={PRIMARY_TAU}，info_scope=answered_k）", fontsize=9)
    made.append(viz.save(fig, "b_fig4_fixed_vs_earlystop.png", sub="b"))

    # 图 5：提前判阴后继续作答的风险变化曲线
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6))
    for policy in POLICIES:
        d = cells[("stop", policy, "logit", PRIMARY_TAU)]
        pc, k, pred = d["pc"], d["stop_step"], d["pred"]
        horizon = 20
        xs = np.arange(horizon + 1)
        for lab, m in (("被提前判阴的真实阳性", (y == 1) & (pred == 0)),
                       ("被提前判阴的真实阴性", (y == 0) & (pred == 0))):
            idx = np.where(m)[0]
            if idx.size < 5:
                continue
            curve = []
            for j in xs:
                steps = np.clip(k[idx] + j, 0, pc.shape[1] - 1)
                curve.append(float(np.nanmean(pc[idx, steps])))
            axes[0].plot(xs, curve, marker="o", ms=2.4,
                         label=f"{policy} · {lab}", lw=1.1)
            mix = [float((pc[idx, np.clip(k[idx] + j, 0, pc.shape[1] - 1)]
                          >= d["thr"]).mean()) for j in xs]
            axes[1].plot(xs, mix, marker="o", ms=2.4,
                         label=f"{policy} · {lab}", lw=1.1)
    axes[0].set_xlabel("停止后再追加的题数")
    axes[0].set_ylabel("平均校准阳性概率")
    axes[0].set_title("继续作答后的阳性概率", fontsize=8)
    axes[0].legend(fontsize=5, frameon=False)
    axes[0].axhline(0.5, color="#888", ls="--", lw=0.8)
    axes[1].set_xlabel("停止后再追加的题数")
    axes[1].set_ylabel("判为阳性的比例")
    axes[1].set_title("追加后判阳比例（阈值来自 calib）", fontsize=8)
    axes[1].legend(fontsize=5, frameon=False)
    fig.suptitle(f"图5 提前判阴后继续作答的风险变化（val，τ={PRIMARY_TAU}，同一策略，info_scope=answered_k）", fontsize=9)
    made.append(viz.save(fig, "b_fig5_risk_after_stop.png", sub="b"))

    # 图 6：停止点分布 + 挽回累积曲线
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6))
    for policy in POLICIES:
        d = cells[("stop", policy, "logit", PRIMARY_TAU)]
        k = d["stop_step"]
        axes[0].hist(k, bins=np.arange(0.5, HORIZON + 1.5), histtype="step", lw=1.4,
                     label=policy, density=True)
    axes[0].set_xlabel("停止时的已答题数")
    axes[0].set_ylabel("密度")
    axes[0].set_title("停止点分布", fontsize=8)
    axes[0].legend(fontsize=6, frameon=False)
    sub = cf[(cf["subset"] == "stopped_negative_true_positive")]
    for policy in POLICIES:
        part = sub[sub["policy"] == policy]
        if part.empty:
            continue
        n = int(part["n"].iloc[0])
        ys = [part[f"recovered_within_{x}"].iloc[0] / max(1, n) for x in (5, 10, 15, 20)]
        axes[1].plot([5, 10, 15, 20], ys, marker="o", ms=3, label=f"{policy} (n={n})")
    axes[1].set_xlabel("追加题数上限")
    axes[1].set_ylabel("被提前判阴的真实阳性中挽回的比例")
    axes[1].set_title("少量追加可挽回的比例", fontsize=8)
    axes[1].legend(fontsize=6, frameon=False)
    fig.suptitle(f"图6 停止点分布与反事实挽回（val，τ={PRIMARY_TAU}，40 题视界，info_scope=answered_k）", fontsize=9)
    made.append(viz.save(fig, "b_fig6_stop_and_recovery.png", sub="b"))
    return made


# ==========================================================================
def check_table(df, kind, path):
    need = {"metric": ["info_scope", "recall"],
            "subgroup": ["group", "N", "positives", "recall"],
            "paired": ["point", "lo", "hi", "p_value_recommended", "info_scope"],
            "other": ["info_scope"]}[kind]
    miss = [c for c in need if c not in df.columns]
    if miss and kind != "other":
        # not_comparable 行没有指标列是设计使然；整列为空才报错
        hard = [c for c in miss if c not in ("recall",)]
        assert not hard, f"{path}: 缺列 {hard}"
    assert "p_two_sided" not in df.columns, f"{path}: 用了已删除的 p_two_sided"
    assert not ({"record_id", "pattern_hash"} & set(df.columns)), f"{path}: 含逐人字段"
    assert "gate" not in df.columns, f"{path}: 请改 gate_recall / gate_records"
    V.require_scope_column(df)
    print(f"[lint ok] {path}: {len(df)} 行")


def main() -> int:
    global ctx_c1c2c3
    t0 = time.time()
    ctx = AB.build_ctx(with_hgb=True, n_draws=2)
    st, y, cells, calib = build(ctx)
    ctx_c1c2c3 = {
        "c1": ctx.ds.c1[ctx.ids["val"]].astype(int),
        "c2": ctx.ds.c2[ctx.ids["val"]].astype(int),
        "c3": ctx.ds.c3[ctx.ids["val"]].astype(int),
    }
    clusters = np.asarray(ctx.ds.pattern_hash[ctx.ids["val"]], dtype=object)
    assert clusters.size == y.size
    boot = AB.boot_indices(clusters, reps=AB.REPS, seed=AB.BOOT_SEED)
    print(f"[boot] {len(boot)} 轮 / {len(pd.unique(clusters))} 簇；"
          f"{len(cells)} 个已跑格子")

    grid = grid_results(st, y, cells, boot, None)
    print(f"[1/6] 8 格网格 {time.time() - t0:.1f}s")
    spd = stop_point_dist(st, y, cells)
    print(f"[2/6] 停止点分布 {time.time() - t0:.1f}s")
    cf, cf_items = counterfactual(st, y, cells)
    print(f"[3/6] 反事实挽回 {time.time() - t0:.1f}s")
    comp = component_attribution(st, y, cells, boot)
    print(f"[4/6] 组件归因 {time.time() - t0:.1f}s")
    grp = group_earlystop(st, y, cells, boot)
    who = who_stopped_early(st, y, cells)
    print(f"[5/6] 分组 + 谁被提前判阴 {time.time() - t0:.1f}s")
    figs = figures(st, y, cells, grid, cf)
    print(f"[6/6] 图 {time.time() - t0:.1f}s")

    files = [
        ("b_grid_results.csv", grid, "metric"),
        ("b_stop_point_dist.csv", spd, "other"),
        ("b_counterfactual_recovery.csv", cf, "other"),
        ("b_counterfactual_items.csv", cf_items, "other"),
        ("b_component_attribution.csv", comp, "paired"),
        ("b_group_earlystop.csv", grp, "subgroup"),
        ("b_who_stopped_early.csv", who, "other"),
    ]
    for name, df, kind in files:
        check_table(df, kind, f"outputs/b/{name}")
        AB.write_csv(df, OUT / name)
    AB.write_json({
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "primary": {"tau": PRIMARY_TAU, "fixed_K": PRIMARY_K, "spec": PRIMARY_SPEC,
                    "horizon_items": HORIZON},
        "bootstrap": {"reps": AB.REPS, "seed": AB.BOOT_SEED,
                      "n_clusters": int(len(pd.unique(clusters))), "unit": "pattern_hash"},
        "cells_run": sorted({f"{k[0]}|{k[1]}|{k[2]}|{k[3]}" for k in cells}),
        "historical_rl": AB.P.historical_rl_status()["status"],
        "figures": [str(p.name) for p in figs],
        "counterfactual": {
            "method": "同一 run 的同一 State 继续（早停只切记录，不切环境）",
            "horizon_items": HORIZON,
            "per_person_file": "outputs/_traces/b_counterfactual/per_person.jsonl（不入库）",
        },
        "rows": {n: int(len(d)) for n, d, _ in files},
        "seconds": round(time.time() - t0, 1),
    }, OUT / "b_analysis_manifest.json")
    print(f"完成 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
