r"""EXP-02E 第 1 步：**先落盘主要工作点与停止参数搜索空间**（在看任何评价结果之前）。

本脚本只写声明，不读任何 calib/val 结果。必须在 `e_02_calib_select.py` 之前运行。

产出
----
- `outputs/e/_workpoints_declared.json`  工作点定义 + 搜索网格 + 选择规则 + 时间戳 + 网格哈希
- `outputs/e/e_workpoints.csv`           声明表（`status=declared`，评价列留空）

主要工作点（规范 2.11，不可事后改）
----------------------------------
    recall_target   ∈ (0.95, 0.97, 0.98, 0.99)
  × spec_constraint ∈ (0.90, 0.95)
  × 5 个代表性策略        = 40 个工作点

搜索空间（也在此固定）
--------------------
- 停止族 `confidence_gate`：k_min ∈ (3,5,8,10,15,20,30)，
  Delta ∈ (0.00,0.02,0.05,0.10,0.15,0.20,0.30)，K_max ∈ (10,15,20,30,40,60,90)，
  判定阈值 tau ∈ 0.10:0.02:0.90（41 点）
- 停止族 `fixed_budget`：K ∈ (5,10,15,20,30,40,60,90) × 同一个 tau 网格
- 选择规则：在 **calib** 分区上，满足 recall≥target 且 specificity≥constraint 的所有配置中，
  取 `mean_items` 最小的那个；并列时依次取 `K_max` 小、`k_min` 小、`tau` 大者。
- 判定"不可行"：calib 上不存在满足约束的配置（或最优配置 `degenerate=True`，即只有全判阴才达标）。
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
sys.path.insert(0, str(EXP02_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "exp01_intrinsic" / "src"))

from exp02 import config as C  # noqa: E402
from exp02 import d_harness as H  # noqa: E402

ARMS = (C.FIXED_HIGH_VALUE, C.STATIC_GREEDY, "one_step_gain", "one_step_hardrisk", "plan2")
TAU_GRID = tuple(round(0.10 + 0.02 * i, 2) for i in range(41))       # 0.10..0.90
DELTA_GRID = (0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
KMIN_GRID = (3, 5, 8, 10, 15, 20, 30)
KMAX_GRID = (10, 15, 20, 30, 40, 60, 90)
FIXED_K_GRID = (5, 10, 15, 20, 30, 40, 60, 90)
RECALL_CURVE_GRID = tuple(round(0.90 + 0.01 * i, 2) for i in range(10))   # 0.90..0.99（曲线用）

DECL = {
    "experiment": "EXP-02E 统一性能前沿",
    "declared_before_any_calib_or_val_result": True,
    "arms": list(ARMS),
    "arm_notes": {
        C.FIXED_HIGH_VALUE: "固定题序（train 单题 AUC 降序）",
        C.STATIC_GREEDY: "固定题序（train 一次性贪心）",
        "one_step_gain": "单步分类收益动态选题（EXP-02D 的最强动态臂）",
        "one_step_hardrisk": "单步困难风险动态选题（规则派生辅助监督，单独标注）",
        "plan2": "2 步有限规划（Beam Search，目标同单步分类收益）",
    },
    "primary_workpoints": {
        "recall_targets": list(C.RECALL_TARGETS),
        "spec_constraints": list(C.SPEC_CONSTRAINTS),
        "n_cells": len(C.RECALL_TARGETS) * len(C.SPEC_CONSTRAINTS) * len(ARMS),
    },
    "stop_families": {
        "confidence_gate": {
            "rule": "stop at min{k>=k_min : p_k <= tau-Delta or p_k >= tau+Delta}, else K_max",
            "decision": "p_stop >= tau",
            "grid": {"tau": list(TAU_GRID), "delta": list(DELTA_GRID),
                     "k_min": list(KMIN_GRID), "k_max": list(KMAX_GRID)},
            "n_configs": len(TAU_GRID) * len(DELTA_GRID) * len(KMIN_GRID) * len(KMAX_GRID),
            "note": "Delta=0 即『一离开阈值侧就停』；K_max=90 即允许回到完整答卷",
        },
        "fixed_budget": {
            "rule": "固定问 K 题后判定",
            "grid": {"tau": list(TAU_GRID), "K": list(FIXED_K_GRID)},
            "n_configs": len(TAU_GRID) * len(FIXED_K_GRID),
        },
    },
    "selection_rule": (
        "只在 calib 分区上选：满足 recall>=target 且 specificity>=constraint 的配置中取 mean_items "
        "最小；并列依次取 K_max 小、k_min 小、tau 大"
    ),
    "infeasible_rule": (
        "calib 上不存在满足约束的配置 → 'infeasible_on_calib'；"
        "最优配置 degenerate=True（只有全判阴才达标，recall=0）→ 'degenerate_only'。"
        "两者都必须在表里标不可行，不得只报接近目标的结果，不得放宽约束"
    ),
    "val_reporting": (
        "把 calib 选定的配置原样搬到 val，报告**实际达到**的 recall/specificity/mean_items；"
        "val 上未达约束 → 'failed_on_val'（保留，不重选）"
    ),
    "thresholds": {
        "source": "calib 分区（D.split_view(ds,'calib')），val/test 不参与任何选择",
        "threshold_selected_in_sample_must_be_false": True,
    },
    "planned_outputs": [
        "e_workpoints.csv", "e_frontier.csv", "e_budget_dist.csv", "e_group_budget.csv",
        "e_pareto.csv", "e_compare.csv", "_workpoints_frozen.json",
    ],
    "figures": [
        "e_fig1_frontier_recall_items.png（平均题量–召回/特异度/G3/最差亚组）",
        "e_fig2_budget_distribution.png（题量分布 + 中位/P90/P95）",
        "e_fig3_pareto_frontier.png（规范 2.12 第 8 图：总体性能–题量 Pareto 前沿）",
    ],
    "info_scope": "answered_k（所有分数只用已答前缀；不使用任何 full90 后验量作前沿点）",
    "delta_equivalence": {"delta_recall": C.DELTA_MIN_RECALL, "delta_items": C.DELTA_MIN_ITEMS},
    "budget_quantiles": ["median", "p90", "p95"],
    "revision_1": {
        "what": "在固定 0.02 步长阈值网格之外，追加『每臂每 K 的特异度分位阈值』网格",
        "why": (
            "0.02 步长的 tau 网格无法精确命中特异度约束：EXP-02D 实测按 calib 选阈值后，"
            "val 上各臂实际特异度落在 0.883–0.916（偏离目标 0.90 达 ±1.7 pp），"
            "使『同特异度』对照失真，也会把本可达的工作点误判为不可行"
        ),
        "how": "tau 网格 = 固定网格 ∪ {对每个 K∈(5,10,15,20,30,40,60,90)、每个 spec 目标 "
               "s∈(0.85,0.86,...,0.99) 在 calib 上由 threshold_for_specificity 得到的阈值}",
        "val_used": False,
        "test_used": False,
        "note": "仅用 calib 结果与阈值精度论证；追加后重新冻结 _workpoints_frozen.json（见 hash）",
    },
}


def main() -> int:
    C.ensure_dirs()
    grid_sig = hashlib.sha256(json.dumps(
        {"tau": list(TAU_GRID), "delta": list(DELTA_GRID), "k_min": list(KMIN_GRID),
         "k_max": list(KMAX_GRID), "fixed_k": list(FIXED_K_GRID), "arms": list(ARMS),
         "targets": list(C.RECALL_TARGETS), "spec": list(C.SPEC_CONSTRAINTS)},
        sort_keys=True).encode()).hexdigest()
    payload = dict(DECL)
    payload["grid_sha256"] = grid_sig
    payload["declared_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    payload["arm_labels_zh"] = {a: H.ARM_LABELS_ZH.get(a, a) for a in ARMS}
    out = C.SUB_DIRS["e"] / "_workpoints_declared.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = []
    for arm in ARMS:
        for target in C.RECALL_TARGETS:
            for spec in C.SPEC_CONSTRAINTS:
                rows.append({
                    "method": arm, "arm_label_zh": H.ARM_LABELS_ZH.get(arm, arm),
                    "recall_target": float(target), "spec_target": float(spec),
                    "status": "declared", "stop_family": "", "tau_judge": np.nan,
                    "delta": np.nan, "k_min": np.nan, "k_max": np.nan, "fixed_k": np.nan,
                    "threshold_from_calib": np.nan, "threshold_selected_in_sample": False,
                    "recall_calib": np.nan, "spec_calib": np.nan, "mean_items_calib": np.nan,
                    "recall_eval": np.nan, "spec_eval": np.nan, "mean_items": np.nan,
                    "feasible": np.nan, "degenerate": np.nan, "verdict": "declared",
                    "info_scope": "answered_k",
                })
    df = pd.DataFrame(rows)
    H.write_checked(df, C.SUB_DIRS["e"] / "e_workpoints.csv", "workpoint", method_col="method")
    print(f"声明写入 {out.name}（网格哈希 {grid_sig[:12]}）与 e_workpoints.csv（{len(df)} 行）")
    print(f"  arms={list(ARMS)}")
    print(f"  targets={list(C.RECALL_TARGETS)} x spec={list(C.SPEC_CONSTRAINTS)} = "
          f"{len(C.RECALL_TARGETS) * len(C.SPEC_CONSTRAINTS)} 格 × {len(ARMS)} 臂")
    print(f"  confidence_gate 配置数={payload['stop_families']['confidence_gate']['n_configs']}"
          f"，fixed_budget 配置数={payload['stop_families']['fixed_budget']['n_configs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
