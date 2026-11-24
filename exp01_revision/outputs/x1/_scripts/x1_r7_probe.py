"""X1 独立复核（第一批）· R7 可执行证据 + R2 融合"有效题量"换算。

本脚本只做**可执行的独立复算**，不看别人的结论：
1. 随机题序 5 次重复的掩码并集覆盖（是否可能等价于 K 题）；
2. **有效题量换算**：融合值落在逐次口径 accuracy-vs-K 曲线的哪个位置（K_eff），
   这是"融合等价于使用超过 K 题信息"的直接量化（比"并集 22.4 题"更贴近指标层面）；
3. 融合口径的 CI 宽度 vs 逐次口径的 CI 宽度（融合是否同时隐藏了掩码变异）；
4. 4 个种子的 pattern_hash 分区纯度与跨种子评价/训练重叠（R7-2a / R7-3a）；
5. 全样本 vs train+val 的 MI 差异（R7-5b 的"描述统计含 test 行"）。
6. e_overall_performance 是否逐次（auc_sd_across_repeats 列存在且>0）。

运行：
    $env:PYTHONPATH = "exp01_intrinsic\\src"
    python exp01_revision/outputs/x1/_scripts/x1_r7_probe.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
X1 = HERE.parents[1]
REV = HERE.parents[3]
REPO = REV.parent
sys.path.insert(0, str(REPO / "exp01_intrinsic" / "src"))

import exp01_probe as pr                                    # noqa: E402
from exp01 import config, data                              # noqa: E402

DETAIL = X1 / "_detail"
DETAIL.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def mi_matrix(X):
    """90x90 互信息（nats），与 exp01_probe.train_association 同定义但独立实现。"""
    X = np.asarray(X, int)
    n, p = X.shape
    marg = np.vstack([np.bincount(X[:, j], minlength=5) / n for j in range(p)])
    M = np.zeros((p, p))
    for j in range(p):
        for k in range(j + 1, p):
            joint = np.bincount(X[:, j] * 5 + X[:, k], minlength=25).reshape(5, 5) / n
            pj = np.clip(marg[j], 1e-9, None)[:, None]
            pk = np.clip(marg[k], 1e-9, None)[None, :]
            M[j, k] = M[k, j] = float(np.sum(joint * np.log(np.clip(joint, 1e-9, None) / (pj * pk))))
    return M


def main():
    out = {}
    # ---------- 1~4：数据集、掩码、分区 ----------
    ds = data.get_dataset(config.SPLIT_SEED)
    va = ds.idx(split="val")
    g_va = ds.group_name[va]
    n_va = len(va)
    is_pos = g_va != "G0"

    # 掩码并集（独立重算）+ 有效题量换算所需：逐次口径 accuracy vs K
    union_rows = []
    for k in config.DISTRACTOR_POOL:
        keep = [pr.keep_random(k, n_va, np.random.default_rng(20261124 + 1000 * r + k))
                for r in range(config.N_PROBE_REPEATS)]
        U = np.stack(keep, 0).any(0).sum(1)
        union_rows.append(dict(K=k, mean_union=float(U.mean()), min_union=int(U.min()),
                               max_union=int(U.max()), n_rows_equals_K=int((U == k).sum()),
                               n_rows=int(n_va)))
    df_union = pd.DataFrame(union_rows)
    df_union.to_csv(DETAIL / "x1_r7_union.csv", index=False, encoding="utf-8")
    out["union"] = df_union.to_dict("records")

    # ---------- 有效题量：从 r2 产物读逐次 vs 融合曲线并插值 ----------
    m = pd.read_csv(REV / "outputs" / "r2" / "r2_multiclass_metrics.csv")
    m = m[(m["model"] == "logit_multiclass")]
    per = m[(m["order"] == "random") & (m["pooling"] == "per_repeat_mean")].sort_values("budget")
    fus = m[(m["order"] == "random") & (m["pooling"] == "fused_prob_mean")].sort_values("budget")
    ks = per["budget"].to_numpy(float)
    eff = []
    for metric in ("acc_within_positive", "acc_6class_all"):
        yk = per[metric].to_numpy(float)
        for _, row in fus.iterrows():
            v = float(row[metric])
            k_eff = np.nan
            if v <= yk.max():
                k_eff = float(np.interp(v, yk, ks))
                kind = "interp"
            else:
                kind = "beyond_max"
            eff.append(dict(K=int(row["budget"]), metric=metric, fused=v,
                            k_eff=k_eff, k_eff_over_K=(k_eff / row["budget"]
                                                       if np.isfinite(k_eff) else np.nan),
                            note=kind))
    df_eff = pd.DataFrame(eff)
    df_eff.to_csv(DETAIL / "x1_r7_effective_k.csv", index=False, encoding="utf-8")
    out["effective_k"] = df_eff.to_dict("records")

    # ---------- 融合 vs 逐次 CI 宽度 ----------
    w = []
    for _, a in per.iterrows():
        b = fus[fus["budget"] == a["budget"]].iloc[0]
        for metric in ("acc_within_positive", "acc_6class_all"):
            w.append(dict(K=int(a["budget"]), metric=metric,
                          width_per=float(a[f"{metric}_hi"] - a[f"{metric}_lo"]),
                          width_fused=float(b[f"{metric}_hi"] - b[f"{metric}_lo"]),
                          sd_across_repeats=float(a[f"{metric}_sd_across_repeats"])))
    df_w = pd.DataFrame(w)
    df_w.to_csv(DETAIL / "x1_r7_ci_width.csv", index=False, encoding="utf-8")
    out["ci_width"] = df_w.to_dict("records")

    # ---------- 多种子：分区纯度 + 跨种子重叠 ----------
    seeds = (20261021, 20261022, 20261023, 20261024)
    splits, hashes = {}, {}
    for s in seeds:
        d = data.get_dataset(s)
        splits[s] = d.split
        hashes[s] = d.pattern_hash
        log(f"loaded seed {s}")
    seed_rows = []
    for s in seeds:
        h, sp = hashes[s], splits[s]
        df = pd.DataFrame({"h": h, "s": sp})
        cross = df.groupby("h")["s"].nunique()
        seed_rows.append(dict(seed=s, n_patterns=int(cross.size),
                              n_patterns_cross_split=int((cross > 1).sum())))
    df_seed = pd.DataFrame(seed_rows)
    overlap_rows = []
    for a in seeds:
        for b in seeds:
            if a == b:
                continue
            va_mask = splits[a] == "val"
            te_mask = splits[a] == "test"
            tr_b = set(hashes[b][splits[b] == "train"].tolist())
            nb = len(tr_b)
            n_va = int(va_mask.sum())
            hit_va = float(np.mean([x in tr_b for x in hashes[a][va_mask]]))
            hit_te = float(np.mean([x in tr_b for x in hashes[a][te_mask]]))
            overlap_rows.append(dict(seed_val=a, seed_train=b, n_train_patterns=nb,
                                     frac_val_in_train=hit_va, frac_test_in_train=hit_te))
    df_ov = pd.DataFrame(overlap_rows)
    df_seed.to_csv(DETAIL / "x1_r7_seed_partition.csv", index=False, encoding="utf-8")
    df_ov.to_csv(DETAIL / "x1_r7_seed_overlap.csv", index=False, encoding="utf-8")
    out["seed_partition"] = df_seed.to_dict("records")
    out["seed_overlap_range"] = dict(
        frac_val_in_train=[float(df_ov["frac_val_in_train"].min()),
                           float(df_ov["frac_val_in_train"].max())],
        frac_test_in_train=[float(df_ov["frac_test_in_train"].min()),
                            float(df_ov["frac_test_in_train"].max())])

    # ---------- 全样本 vs train+val 的 MI ----------
    X_all = ds.X
    keep = ds.split != "test"
    X_sub = ds.X[keep]
    t = time.time()
    mi_all = mi_matrix(X_all)
    mi_sub = mi_matrix(X_sub)
    iu = np.triu_indices(90, 1)
    d_mi = np.abs(mi_all - mi_sub)[iu]
    out["mi_full_vs_trainval"] = dict(
        max_abs_diff=float(d_mi.max()), median_full=float(np.median(mi_all[iu])),
        median_sub=float(np.median(mi_sub[iu])), n_items=90,
        seconds=round(time.time() - t, 1))
    log("MI done")

    # ---------- e_overall 逐次证据 ----------
    ov = pd.read_csv(REPO / "exp01_intrinsic" / "outputs" / "e" / "e_overall_performance.csv")
    rand_ov = ov[(ov["order"] == "random")][["budget", "model", "n_repeats",
                                             "auc_sd_across_repeats", "auc"]]
    grp = pd.read_csv(REPO / "exp01_intrinsic" / "outputs" / "e" / "e_group_performance.csv")
    out["e_overall_has_repeat_sd"] = bool("auc_sd_across_repeats" in ov.columns)
    out["e_group_has_repeat_sd"] = bool("auc_sd_across_repeats" in grp.columns)
    out["e_overall_random_auc_sd"] = rand_ov["auc_sd_across_repeats"].tolist()
    out["e_overall_n_repeats"] = rand_ov["n_repeats"].unique().tolist()
    rand_ov.to_csv(DETAIL / "x1_r7_e_overall_random.csv", index=False, encoding="utf-8")

    (DETAIL / "x1_r7_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    pd.set_option("display.width", 200)
    print("\n== 掩码并集 =="); print(df_union.to_string(index=False))
    print("\n== 有效题量 =="); print(df_eff.to_string(index=False))
    print("\n== CI 宽度 =="); print(df_w.to_string(index=False))
    print("\n== 分区纯度 =="); print(df_seed.to_string(index=False))
    print("\n== 跨种子重叠（val/test 落在另一 seed 的 train 里） =="); print(df_ov.to_string(index=False))
    print("\n== MI =="); print(json.dumps(out["mi_full_vs_trainval"], ensure_ascii=False))
    print(f"\ne_overall 有逐次 sd 列={out['e_overall_has_repeat_sd']}（random 的 auc sd={out['e_overall_random_auc_sd']}）；"
          f"e_group 有逐次 sd 列={out['e_group_has_repeat_sd']}")


if __name__ == "__main__":
    main()
