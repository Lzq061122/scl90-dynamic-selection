"""EXP-01-R2 逐次口径的**第三条独立复算**（r-seq）。

目的
----
用本文件自己的实现（**不 import r_metrics_lib / exp01_probe 的任何函数**）复算：
1. 多分类探针的 `acc_within_positive`（阳性内部模式 top-1），**逐次**口径（每次随机掩码单独算，5 次取均值）；
2. 「仅用已答 K 题的严重度分箱」基线（`info_scope=answered_k`），同样逐次；
3. 模型 − 基线的**配对差**与按 `pattern_hash` 聚类的 bootstrap CI（同一重抽样内先对 5 次重复取均值）；
4. 同时给出"融合概率"口径（把 5 次概率先平均再 argmax），用于对照 r-metrics 的 fused 数值。

与 r-metrics 的关系
-------------------
- **特征定义对齐公开规范**（e/SUMMARY："540 one-hot + K/90，未答=NaN 单独占一列"），
  但特征矩阵、掩码抽取、分箱、bootstrap 全部在本文件内独立实现（见 §"实现说明"）。
- 训练掩码使用**本文件自己的 RNG 流**（`MASK_SEED`），因此结果不会与 r-metrics 逐位相同，
  这是刻意的：两路实现的差异只有在这种条件下才有信息量。
- 验证掩码沿用公开的重复种子约定 `20261021 + 1000*rep + K`，让两路的"第 r 次重复"可比。

运行
----
    cd scl90-dynamic-selection
    $env:PYTHONPATH="exp01_intrinsic/src"
    $env:PYTHONIOENCODING="utf-8"
    python exp01_revision/scripts/r2_indep_multiclass.py

产物
----
- `exp01_revision/outputs/r2_indep/r2_indep_metrics.csv`
- `exp01_revision/outputs/r2_indep/r2_indep_baseline_contrast.csv`
- `exp01_revision/outputs/r2_indep/_run_meta.json`
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from exp01 import config
from exp01 import data as D

# --------------------------------------------------------------------------
# 参数
# --------------------------------------------------------------------------
K_LIST = (5, 10, 20, 40)
N_REPEATS = int(config.N_PROBE_REPEATS)     # 5
MASK_LEVELS = (2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 60, 90)
MASK_DRAWS = 5                              # 训练期遮蔽遍数（公开规范 PROBE_MASK_DRAWS）
LOGIT_C = 0.5
MAIN_SEED = int(config.SPLIT_SEED)           # 20261021（冻结划分主种子）
MASK_SEED = int(config.BOOTSTRAP_SEED) + 17  # 本文件独立的训练掩码 RNG 流
BOOT_REPS = int(config.BOOTSTRAP_REPS)       # 1000
BOOT_SEED = int(config.BOOTSTRAP_SEED)
N_BINS = 10                                  # 严重度分箱数
MIN_BIN_N = 20                               # 箱内最小训练阳性数，否则退回全局众数

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "exp01_revision" / "outputs" / "r2_indep"
N_ITEMS = 90
N_VALUES = 5


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------
# 1. 特征：每题 6 状态 one-hot（未答 / 0..4 分）+ 已答比例
# --------------------------------------------------------------------------
def onehot_state(Z: np.ndarray) -> sp.csr_matrix:
    """Z: (n, 90) 已答为 0..4，未答为 NaN → (n, 90*6+1) 的 CSR。"""
    Z = np.asarray(Z, dtype=np.float64)
    n = Z.shape[0]
    answered = ~np.isnan(Z)
    code = np.where(answered, Z + 1, 0).astype(np.int64)     # 0=未答，1..5=0..4 分
    rows = np.repeat(np.arange(n), N_ITEMS)
    cols = (np.arange(N_ITEMS)[None, :] * 6 + code).ravel()
    data = np.ones(n * N_ITEMS, dtype=np.float64)
    F = sp.csr_matrix((data, (rows, cols)), shape=(n, N_ITEMS * 6 + 1))
    frac = answered.sum(axis=1) / float(N_ITEMS)
    F[:, N_ITEMS * 6] = frac.reshape(-1, 1)
    return F


def draw_masks(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """每行独立随机 k 题（返回 (n, 90) bool）。

    采用公开规范里的均匀 k 子集约定（随机置换取前 k），这样与 r-metrics 的验证掩码
    在**同一 seed 下逐位相同**，两路差异只来自探针实现与基线实现，而不是掩码 RNG。
    """
    keep = np.zeros((n, N_ITEMS), dtype=bool)
    if k <= 0:
        return keep
    order = np.argsort(rng.random((n, N_ITEMS)), axis=1)
    rows = np.arange(n)[:, None]
    keep[rows, order] = np.arange(N_ITEMS)[None, :] < k
    return keep


def masked(X: np.ndarray, keep: np.ndarray) -> np.ndarray:
    Z = np.asarray(X, dtype=np.float64).copy()
    Z[~keep] = np.nan
    return Z


def training_block(X_tr: np.ndarray, ycode: np.ndarray, seed: int,
                   draws: int = MASK_DRAWS, levels=MASK_LEVELS):
    """训练期随机遮蔽：每遍给每行抽一个档位，再抽具体题号（本文件自己的 RNG 流）。"""
    rng = np.random.default_rng(seed)
    lv = np.asarray(levels, dtype=int)
    Zs, ys = [], []
    for _ in range(draws):
        lvl = rng.choice(lv, size=len(X_tr))
        keep = np.zeros((len(X_tr), N_ITEMS), dtype=bool)
        rows = np.arange(len(X_tr))[:, None]
        order = np.argsort(rng.random((len(X_tr), N_ITEMS)), axis=1)
        keep[rows, order] = np.arange(N_ITEMS)[None, :] < lvl[:, None]
        Zs.append(masked(X_tr, keep))
        ys.append(ycode)
    return np.vstack(Zs), np.concatenate(ys)


# --------------------------------------------------------------------------
# 2. 严重度分箱基线（只用已答 K 题的总分）
# --------------------------------------------------------------------------
def quantile_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    qs = np.linspace(0, 100, n_bins + 1)[1:-1]
    return np.unique(np.percentile(values, qs))


def bin_index(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, values, side="right")


def bin_rule(train_labels: np.ndarray, train_bins: np.ndarray, query_bins: np.ndarray,
             n_bins: int, min_n: int, fallback: str) -> np.ndarray:
    """每个箱子取训练集里最常见的阳性模式；箱内样本不足时退回全局众数。"""
    table = {}
    for b in range(n_bins):
        m = train_bins == b
        if m.any() and int(m.sum()) >= min_n:
            vals, cnts = np.unique(train_labels[m], return_counts=True)
            table[b] = str(vals[int(np.argmax(cnts))])
        else:
            table[b] = fallback
    return np.asarray([table.get(int(b), fallback) for b in query_bins], dtype=object)


def modal_label(labels: np.ndarray) -> str:
    vals, cnts = np.unique(labels, return_counts=True)
    return str(vals[int(np.argmax(cnts))])


# --------------------------------------------------------------------------
# 3. 聚类 bootstrap
# --------------------------------------------------------------------------
def cluster_indices(clusters: np.ndarray, rng: np.random.Generator, reps: int):
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    for _ in range(reps):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        yield np.concatenate([members[k] for k in pick])


def boot_ci(values: np.ndarray, clusters: np.ndarray, reps: int, seed: int,
            alpha: float = 0.05) -> dict:
    """values 已经是"逐记录、跨重复平均后"的量；按 cluster 重抽样取均值。"""
    rng = np.random.default_rng(seed)
    stats = []
    for idx in cluster_indices(clusters, rng, reps):
        v = values[idx]
        if v.size:
            stats.append(float(np.mean(v)))
    stats = np.asarray(stats, dtype=float)
    stats = stats[np.isfinite(stats)]
    point = float(np.mean(values))
    if stats.size < 20:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_boot": int(stats.size)}
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n_boot": int(stats.size)}


def three_state(diff: float, lo: float, hi: float) -> str:
    """三态（按 CI 是否跨 0）：模型优于基线 / 无可检出差异 / 基线更优。"""
    if not np.isfinite([diff, lo, hi]).all():
        return "undetermined"
    if lo > 0:
        return "model_better"
    if hi < 0:
        return "baseline_better"
    return "no_detectable_difference"


def practical_verdict(diff: float, lo: float, hi: float, delta: float = 0.02) -> str:
    """预声明 δ 下的等效性/优效性判断（与 exp02.evaluate.delta_equivalence 同口径，本地实现）。"""
    if not np.isfinite([diff, lo, hi]).all():
        return "inconclusive"
    if lo > delta:
        return "superior_beyond_delta"
    if hi < -delta:
        return "inferior_beyond_delta"
    if lo > -delta and hi < delta:
        return "equivalent_within_delta"
    return "inconclusive"


# 参考值：r-metrics 的产物（exp01_revision/outputs/r2/{r2_multiclass_metrics,r2_baselines}.csv）
# 逐次口径 acc_within_positive 与 severity_totalK_bins 基线；仅用于对照与差异归因，不参与计算。
REF_PER_REPEAT = {5: 0.6903703703703703, 10: 0.7462433862433862,
                  20: 0.7957671957671958, 40: 0.8467724867724868}
REF_FUSED = {5: 0.765079365079365, 10: 0.8042328042328042,
             20: 0.8507936507936508, 40: 0.8899470899470899}
REF_BASELINE_K = {5: 0.6835978835978836, 10: 0.7312169312169312,
                  20: 0.7735449735449735, 40: 0.7894179894179895}


# --------------------------------------------------------------------------
# 4. 主流程
# --------------------------------------------------------------------------
def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ds = D.get_dataset(MAIN_SEED)
    tr = ds.idx(split="train")
    va = ds.idx(split="val")
    X_tr, X_va = ds.X[tr], ds.X[va]
    g_tr, g_va = ds.group_name[tr], ds.group_name[va]
    y_tr, y_va = ds.y[tr], ds.y[va]
    ph_va = ds.pattern_hash[va]

    pos_va = g_va != "G0"
    n_pos = int(pos_va.sum())
    log(f"train={len(tr)} val={len(va)} 阳性 val={n_pos}；"
        f"train 组={sorted(set(g_tr.tolist()))} val 组={sorted(set(g_va.tolist()))}")

    # --- 训练多分类探针（本文件自己的遮蔽 RNG） ---
    g_tr_pos = g_tr[y_tr == 1]
    tr_pos = y_tr == 1
    fallback = modal_label(g_tr_pos)
    classes = np.unique(g_tr)
    code = {c: i for i, c in enumerate(classes)}

    t = time.time()
    Ztr, ycode = training_block(X_tr, np.asarray([code[g] for g in g_tr]), MASK_SEED)
    Ftr = onehot_state(Ztr)
    clf = LogisticRegression(C=LOGIT_C, max_iter=2000, solver="lbfgs",
                             random_state=MAIN_SEED)
    clf.fit(Ftr, ycode)
    fit_s = time.time() - t
    log(f"多分类 logit 拟合完成（{Ftr.shape[0]} 行 × {Ftr.shape[1]} 列，{fit_s:.1f}s）")

    # 概率列 → 阳性类列（排除 G0）
    clf_classes = np.asarray(clf.classes_)
    class_of_code = np.asarray(classes, dtype=object)[clf_classes]
    pos_cols = np.where(class_of_code != "G0")[0]
    pos_labels = class_of_code[pos_cols]
    assert set(pos_labels.tolist()) >= {"G3"}, pos_labels

    rows_metrics, rows_contrast = [], []
    for k in K_LIST:
        # --- 探针：逐次 ---
        probs, corr_model = [], []
        base_pred, corr_base = [], []
        for r in range(N_REPEATS):
            keep_va = draw_masks(len(va), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
            Fva = onehot_state(masked(X_va, keep_va))
            P = clf.predict_proba(Fva)
            pred = pos_labels[np.argmax(P[:, pos_cols], axis=1)]
            corr_model.append((pred == g_va) & pos_va)
            probs.append(P)

            # --- 基线：同一批掩码，只用已答 K 题的总分 ---
            keep_tr = draw_masks(len(tr), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
            s_tr = np.where(keep_tr, X_tr, 0).sum(axis=1).astype(float)
            s_va = np.where(keep_va, X_va, 0).sum(axis=1).astype(float)
            edges = quantile_edges(s_tr[tr_pos], N_BINS)
            b_tr = bin_index(s_tr[tr_pos], edges)
            b_va = bin_index(s_va, edges)
            pr = bin_rule(g_tr_pos, b_tr, b_va, N_BINS, MIN_BIN_N, fallback)
            base_pred.append(pr)
            corr_base.append((pr == g_va) & pos_va)

        cm = np.vstack(corr_model)          # (R, n_va)
        cb = np.vstack(corr_base)
        acc_m_r = cm[:, pos_va].mean(axis=1)   # 每次重复的准确率
        acc_b_r = cb[:, pos_va].mean(axis=1)

        # --- 融合口径（把 5 次概率先平均再 argmax），用于对照 r-metrics 的 fused ---
        Pbar = np.mean(np.stack(probs, axis=0), axis=0)      # (n_va, n_classes)
        pred_fused = pos_labels[np.argmax(Pbar[:, pos_cols], axis=1)]
        acc_fused = float(np.mean(pred_fused[pos_va] == g_va[pos_va]))

        # --- 逐记录配对差（先跨重复平均，再按 cluster 重抽样） ---
        d_i = (cm.astype(float) - cb.astype(float))[:, pos_va].mean(axis=0)
        m_i = cm.astype(float)[:, pos_va].mean(axis=0)
        b_i = cb.astype(float)[:, pos_va].mean(axis=0)
        ph_pos = ph_va[pos_va]

        ci_m = boot_ci(m_i, ph_pos, BOOT_REPS, BOOT_SEED + 11 * k)
        ci_b = boot_ci(b_i, ph_pos, BOOT_REPS, BOOT_SEED + 11 * k)
        ci_d = boot_ci(d_i, ph_pos, BOOT_REPS, BOOT_SEED + 11 * k)

        rows_metrics.append({
            "order": "random", "budget": k, "n_repeats": N_REPEATS,
            "n_val": len(va), "n_pos_val": n_pos,
            "model_acc_within_positive": float(acc_m_r.mean()),
            "model_sd_across_repeats": float(acc_m_r.std(ddof=1)),
            "model_lo": ci_m["lo"], "model_hi": ci_m["hi"],
            "model_fused_acc_within_positive": acc_fused,
            "baseline_acc_within_positive": float(acc_b_r.mean()),
            "baseline_sd_across_repeats": float(acc_b_r.std(ddof=1)),
            "baseline_lo": ci_b["lo"], "baseline_hi": ci_b["hi"],
            "diff_paired": ci_d["point"], "diff_lo": ci_d["lo"], "diff_hi": ci_d["hi"],
            "ref_model_per_repeat": REF_PER_REPEAT[k],
            "delta_model_vs_ref": float(acc_m_r.mean()) - REF_PER_REPEAT[k],
            "ref_model_fused": REF_FUSED[k],
            "delta_fused_vs_ref": acc_fused - REF_FUSED[k],
            "ref_baseline": REF_BASELINE_K[k],
            "delta_baseline_vs_ref": float(acc_b_r.mean()) - REF_BASELINE_K[k],
            "n_boot": ci_d["n_boot"], "n_bins": N_BINS, "min_bin_n": MIN_BIN_N,
            "seed_model": MAIN_SEED, "seed_mask": MASK_SEED, "seed_boot": BOOT_SEED,
            "ref_source": "exp01_revision/outputs/r2/{r2_multiclass_metrics,r2_baselines}.csv",
        })
        rows_contrast.append({
            "budget": k,
            "model_per_repeat_mean": float(acc_m_r.mean()),
            "model_per_repeat_sd": float(acc_m_r.std(ddof=1)),
            "model_lo": ci_m["lo"], "model_hi": ci_m["hi"],
            "baseline_per_repeat_mean": float(acc_b_r.mean()),
            "baseline_per_repeat_sd": float(acc_b_r.std(ddof=1)),
            "baseline_lo": ci_b["lo"], "baseline_hi": ci_b["hi"],
            "diff_paired": ci_d["point"], "diff_lo": ci_d["lo"], "diff_hi": ci_d["hi"],
            "diff_ci_excludes_0": bool(ci_d["lo"] > 0 or ci_d["hi"] < 0),
            "three_state": three_state(ci_d["point"], ci_d["lo"], ci_d["hi"]),
            "practical_delta_0.02": practical_verdict(ci_d["point"], ci_d["lo"], ci_d["hi"], 0.02),
            "model_fused_acc": acc_fused,
            "fused_minus_per_repeat": acc_fused - float(acc_m_r.mean()),
            "ref_model_per_repeat": REF_PER_REPEAT[k],
            "ref_baseline": REF_BASELINE_K[k],
            "ref_model_minus_ref_baseline": REF_PER_REPEAT[k] - REF_BASELINE_K[k],
            "indep_model_minus_ref_baseline": float(acc_m_r.mean()) - REF_BASELINE_K[k],
            "model_per_repeat_by_rep": ";".join(f"{v:.4f}" for v in acc_m_r),
            "baseline_per_repeat_by_rep": ";".join(f"{v:.4f}" for v in acc_b_r),
            "n_boot": ci_d["n_boot"],
        })
        log(f"K={k:2d}: 模型逐次 {acc_m_r.mean():.4f}（sd {acc_m_r.std(ddof=1):.4f}）"
            f" | 基线逐次 {acc_b_r.mean():.4f}（sd {acc_b_r.std(ddof=1):.4f}）"
            f" | 配对差 {ci_d['point']:+.4f} [{ci_d['lo']:+.4f},{ci_d['hi']:+.4f}]"
            f" | 融合 {acc_fused:.4f}")

    df_m = pd.DataFrame(rows_metrics)
    df_c = pd.DataFrame(rows_contrast)
    df_m.to_csv(OUT / "r2_indep_metrics.csv", index=False, encoding="utf-8")
    df_c.to_csv(OUT / "r2_indep_baseline_contrast.csv", index=False, encoding="utf-8")

    meta = {
        "task": "EXP-01-R2 逐次口径第三条独立复算（r-seq）",
        "generated_by": "exp01_revision/scripts/r2_indep_multiclass.py",
        "data": {"seed": MAIN_SEED, "train": int(len(tr)), "val": int(len(va)),
                 "n_pos_val": n_pos, "sha256_ok": bool(ds.sha256_ok)},
        "features": "90 题 × 6 状态 one-hot（未答=0 列、0..4 分=1..5 列）+ 已答比例 = 541 列",
        "probe": {"model": "multinomial LogisticRegression", "C": LOGIT_C,
                  "solver": "lbfgs", "max_iter": 2000,
                  "mask_levels": list(MASK_LEVELS), "mask_draws": MASK_DRAWS,
                  "mask_seed": MASK_SEED, "rows_fit": int(Ftr.shape[0])},
        "repeats": {"n": N_REPEATS, "val_mask_seed_rule": "MAIN_SEED + 1000*r + K",
                    "metric": "逐次算 acc_within_positive，再对 5 次取均值"},
        "baseline": {"name": "severity_totalK_bins", "info_scope": "answered_k",
                     "stat": "已答 K 题总分", "n_bins": N_BINS, "min_bin_n": MIN_BIN_N,
                     "fallback": fallback},
        "bootstrap": {"cluster": "pattern_hash", "reps": BOOT_REPS, "seed": BOOT_SEED,
                      "procedure": "逐记录先对 5 次重复取均值，再按 cluster 重抽样"},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "_run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    log(f"\n写好 {OUT/'r2_indep_metrics.csv'}、r2_indep_baseline_contrast.csv、_run_meta.json"
        f"（总用时 {time.time()-t0:.1f}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
