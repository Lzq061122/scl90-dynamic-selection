r"""R5 补充：逐对对照表入库（R5-04）+ 匹配可识别性诊断（R5-05）。

背景（verifier t8 的两条 medium）
--------------------------------
- R5-04：`r5_delta_distribution.csv` 只有汇总分布，扩展 480 对照的**逐对** ΔAUC 未入库，
  第三方无法复算 `matched_overall` / `regression_adjusted`。
- R5-05：`vs_original20` 的匹配估计精度被高估——大部分候选权重压在极少数对照对上。

本脚本做两件事（只写 `exp01_revision/outputs/r5/`）：
1. 生成 `r5_control_pairs.csv`：696 行（196 候选 + 20 原对照 + 480 扩展对照），
   只含**聚合字段**（题号、单题 AUC、联合 AUC、ΔAUC），**无 record_id / pattern_hash / 原始作答**。
2. 计算 `vs_original20` 的**可识别性诊断**（候选范围覆盖、桶内对照数、权重集中度），
   并把 `identifiability` 列写进 `r5_matched_contrast.csv`。

运行
----
    cd exp01_revision/scripts
    $env:PYTHONIOENCODING="utf-8"
    python r5_supplement.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import r5_common as R
from r5_common import log

OUT = R.OUT_R5
SRC = R.EXP01 / "outputs" / "d" / "d_pair_synergy.csv"


def main() -> int:
    R.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    ds = R.get_ds()
    df = pd.read_csv(SRC, encoding="utf-8")
    pairs_all = [(int(j[1:]) - 1, int(k[1:]) - 1) for j, k in zip(df["item_j"], df["item_k"])]
    cand = [p for p, q in zip(pairs_all, df["pool"]) if q == "candidate"]
    ctrl20 = [p for p, q in zip(pairs_all, df["pool"]) if q == "random_control"]
    all_pairs = [(j, k) for j in range(90) for k in range(j + 1, 90)]
    used = set(cand) | set(ctrl20)
    rest = [p for p in all_pairs if p not in used]
    rng = np.random.default_rng(R.EXT_CONTROL_SEED)
    ext = [rest[int(i)] for i in np.sort(rng.choice(len(rest), size=R.EXT_CONTROL_N,
                                                    replace=False))]
    pairs = cand + ctrl20 + ext
    tag = (["candidate"] * len(cand) + ["random_control_original"] * len(ctrl20)
           + ["random_control_extended"] * len(ext))
    log(f"三组题对：{len(cand)} + {len(ctrl20)} + {len(ext)} = {len(pairs)}")

    # ---- 交叉拟合（与 r5_pair_reanalysis.py 同口径） ----
    sp = R.crossfit_pairs(ds, [(j,) for j in range(90)])
    pp = R.crossfit_pairs(ds, pairs)
    va = ds.idx(split="val")
    y = ds.y[va]
    Smat = np.vstack([sp[(j,)] for j in range(90)])
    Pmat = np.vstack([pp[p] for p in pairs])
    auc_s = R.auc_rows(Smat, y)
    auc_p = R.auc_rows(Pmat, y)
    ji = np.array([p[0] for p in pairs])
    ki = np.array([p[1] for p in pairs])
    auc_max = np.maximum(auc_s[ji], auc_s[ki])
    auc_min = np.minimum(auc_s[ji], auc_s[ki])

    # ---- R5-04：逐对表（仅聚合字段） ----
    out = pd.DataFrame({
        "pool": tag,
        "item_j": [R.item_id(j) for j in ji],
        "item_k": [R.item_id(k) for k in ki],
        "auc_j": auc_s[ji],
        "auc_k": auc_s[ki],
        "auc_max_single": auc_max,
        "auc_min_single": auc_min,
        "auc_joint": auc_p,
        "delta_auc": auc_p - auc_max,
        "n_val": int(len(y)),
        "eval_protocol": "train-inner 5-fold crossfit (StratifiedGroupKFold by pattern_hash), "
                         "val = mean of 5 fold probabilities; seed=20261021",
    })
    # 与 d_pair_synergy.csv 对账（216 行）
    src = df.set_index(["item_j", "item_k"])
    m = out["pool"] != "random_control_extended"
    keys = list(zip(out.loc[m, "item_j"], out.loc[m, "item_k"]))
    d_src = np.array([src.loc[k, "delta_auc"] for k in keys])
    max_diff = float(np.max(np.abs(out.loc[m, "delta_auc"].to_numpy() - d_src)))
    R.write_csv(out, OUT / "r5_control_pairs.csv")
    log(f"与原产物对账：216 对 delta_auc 最大差 {max_diff:.2e}")

    # ---- R5-05：可识别性诊断 ----
    edges = np.quantile(auc_max, np.linspace(0, 1, 6))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    b = np.digitize(auc_max, edges[1:-1], right=True)
    is_c = np.array(tag) == "candidate"
    is_o = np.array(tag) == "random_control_original"
    is_e = np.array(tag) == "random_control_extended"
    cmin, cmax = float(auc_max[is_c].min()), float(auc_max[is_c].max())
    inside = int(((auc_max >= cmin) & (auc_max <= cmax) & is_o).sum())
    rows = []
    for k in range(5):
        inb = b == k
        nc, no, ne = int((inb & is_c).sum()), int((inb & is_o).sum()), int((inb & is_e).sum())
        rows.append({"bin": f"B{k}", "lo": edges[k], "hi": edges[k + 1],
                     "n_candidate": nc, "n_ctrl_original": no, "n_ctrl_extended": ne})
    bins = pd.DataFrame(rows)
    # 候选权重（只用两组都非空的桶）
    usable = bins[(bins["n_candidate"] > 0) & (bins["n_ctrl_original"] > 0)].copy()
    usable["weight"] = usable["n_candidate"] / usable["n_candidate"].sum()
    w_le2 = float(usable.loc[usable["n_ctrl_original"] <= 2, "weight"].sum())
    support_bins = int((usable["n_ctrl_original"] <= 2).sum())
    diag = {
        "candidate_auc_max_range": [cmin, cmax],
        "n_original_inside_candidate_range": inside,
        "n_original": int(is_o.sum()),
        "frac_original_inside": inside / float(is_o.sum()),
        "bins": rows,
        "weight_on_bins_with_le2_controls": w_le2,
        "n_bins_with_le2_controls": support_bins,
        "n_usable_bins": int(len(usable)),
        "n_min_effective_controls": int(usable["n_ctrl_original"].min()),
        "extended_min_controls_per_usable_bin": int(
            bins.loc[(bins["n_candidate"] > 0) & (bins["n_ctrl_extended"] > 0),
                     "n_ctrl_extended"].min()),
    }
    R.write_json(diag, OUT / "_r5_identifiability.json")
    log(f"可识别性：候选 auc_max 范围 [{cmin:.4f},{cmax:.4f}]；原对照落在范围内 "
        f"{inside}/{int(is_o.sum())}；候选权重压在'≤2 个对照'的桶上 {w_le2:.1%}"
        f"（{support_bins}/{len(usable)} 个可用桶）")

    # ---- 给 r5_matched_contrast.csv 加 identifiability 列 ----
    mc = pd.read_csv(OUT / "r5_matched_contrast.csv", encoding="utf-8-sig")
    def _ident(row):
        arm = str(row.get("contrast_arm", ""))
        rt = str(row.get("row_type", ""))
        if arm == "vs_original20":
            # 只有"分桶"依赖共同支撑；未匹配的原始差不需要
            return "weak" if rt in ("bin", "matched_overall") else "ok(未匹配，无需共同支撑)"
        if arm == "vs_extended500":
            return "ok"
        return "n/a"
    mc["identifiability"] = [_ident(r) for _, r in mc.iterrows()]
    note = (f"仅参考、不可识别：候选 auc_max 范围 [{cmin:.3f},{cmax:.3f}] 只覆盖原对照 "
            f"{inside}/{int(is_o.sum())}；候选权重 {w_le2:.0%} 压在'≤2 个对照'的桶上"
            f"（{support_bins}/{len(usable)} 个可用桶）→ 该行 CI 不可按字面精度解读")
    weak_mask = (mc["contrast_arm"] == "vs_original20") & mc["row_type"].isin(["bin", "matched_overall"])
    mc.loc[weak_mask, "note"] = note
    R.write_csv(mc, OUT / "r5_matched_contrast.csv")

    # ---- 供 SUMMARY 引用的数字 ----
    ext_usable = bins[(bins["n_candidate"] > 0) & (bins["n_ctrl_extended"] > 0)]
    summary_bits = {
        "vs_original20": {"identifiability": "weak", "inside": inside, "of": int(is_o.sum()),
                          "weight_on_le2_bins": w_le2, "support_bins": support_bins},
        "vs_extended500": {"identifiability": "ok",
                           "controls_per_usable_bin": ext_usable["n_ctrl_extended"].tolist()},
    }
    R.write_json(summary_bits, OUT / "_r5_matched_support.json")
    print("\n=== 供 SUMMARY 引用 ===")
    print(bins.to_string(index=False))
    print(f"\nvs_original20：范围覆盖 {inside}/{int(is_o.sum())}，"
          f"权重压 ≤2 对照桶 {w_le2:.1%}；vs_extended500：可用桶对照数 "
          f"{ext_usable['n_ctrl_extended'].tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
