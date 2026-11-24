r"""EXP-02D 预注册（**先落盘，后看结果**）。

在看任何 calib/val 指标之前写入：
- 预算网格（小 5–10 / 中 15–20 / 大 30–40）
- 对照臂清单与命名
- 决策规则（同终端分类器、同漏报/误报成本）与 τ_plan 的**确定规则**
- 规划器的候选池与 fanout
- 最小有意义收益 δ（引自 config，禁止事后修改）
- 等效性论证的判定规则

运行
----
    python exp02_hidden_stratification\scripts\d_00_declare.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
sys.path.insert(0, str(EXP02_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "exp01_intrinsic" / "src"))

from exp02 import config as C  # noqa: E402
from exp02 import d_harness as H  # noqa: E402


DECLARATION = {
    "experiment": "EXP-02D 动态选题与长期价值",
    "declared_before_seeing_results": True,
    "budgets": {
        "small": [5, 10],
        "medium": [15, 20],
        "large": [30, 40],
        "K_grid": list(C.BUDGETS_K),
        "note": "全网格报告，不挑有利题量；平均题量在每个 K 下对所有臂严格相同（关闭早停）",
    },
    "horizon_contrast": {
        "frozen_prefix_items": [10, 20],
        "append_L": [5, 10, 20],
        "note": "同起始状态（同一前缀，fixed_high_value 前 b0 题）、同追加题量、同终端分类器",
    },
    "arms": {
        "fixed_baselines": [C.FIXED_HIGH_VALUE, C.STATIC_GREEDY, C.RANDOM],
        "single_step": ["one_step_gain", "one_step_cost", "one_step_hardrisk"],
        "multi_step": ["plan2", "plan3", "plan2_hardrisk"],
        "not_comparable": [C.HISTORICAL_RL],
    },
    "terminal_classifier": {
        "model": "MaskedProbe（LR on masked one-hot，只用 fit 分区拟合）",
        "decision_rule_primary": (
            "matched_spec90：每臂每 K 在 calib 上取满足 specificity>=0.90 的最小阈值，"
            "val 只报告（同特异度对照，规范 2.7 的硬约束）"
        ),
        "decision_rule_cost": "cost_tau：所有臂同一个 Bayes 阈值 τ=λ_FP/(λ_FN+λ_FP)=1/6（λ=5:1）",
        "note_tau_plan_retired": (
            "初版曾用『fixed_high_value@K=20 的 spec90 阈值』作为跨臂统一 τ；实测该 τ 在臂间"
            "不可比（各臂 p 尺度不同，从 0.165 跨到 0.938），已废弃，见 deviations D3"
        ),
        "decision_rule_secondary": ["spec90_calib（每臂每 K 在 calib 上取阈值）",
                                    "spec95_calib（同上，特异度≥0.95）"],
        "lambda_fn_to_fp": [5.0, 1.0],
        "lambda_sensitivity": [[1.0, 1.0], [10.0, 1.0]],
        "gamma_hard": 2.0,
    },
    "planner": {
        "candidate_pool_rule": "与已答集合 MI 之和最高的 pool=25 题（同 probe.candidate_pool）",
        "deep_level_candidates": "上一层的候选按**本层值**排序后取前 branch_cand 个（复用同一 MI 池）",
        "objective_horizon_family": (
            "plan2/plan3 与 one_step_gain 用**同一个**目标 min(p,1−p)；三者唯一的差别是 horizon，"
            "因此 horizon contrast 是单因子对照"
        ),
        "objective_cost_arm": "one_step_cost 用 Bayes 代价 min(λ_FN p, λ_FP(1−p))（λ=5:1），作为独立臂",
        "objective_hardrisk_arm": "one_step_hardrisk / plan2_hardrisk 用困难阳性加权的同一代价（γ=2）",
        "fanout": {"one_step": "全池 25", "plan2": {"beam": 6, "branch_cand": 6, "inner_beam": 2},
                   "plan3": {"beam": 4, "branch_cand": 4, "inner_beam": 1}},
        "pool_sensitivity": [10, 25, 50],
        "verified_exact": "scripts/run_01_d_e_selftest.py（S1–S9 全通过；S7b h=2 与独立两层枚举 100% 一致）",
    },
    "equivalence": {
        "delta_recall": C.DELTA_MIN_RECALL,
        "delta_items": C.DELTA_MIN_ITEMS,
        "delta_specificity": C.DELTA_MIN_SPEC,
        "primary_metric": "同 τ_plan 下的召回差（配对，按 pattern_hash 聚类 bootstrap）",
        "rule": (
            "只有 delta_equivalence 判为 'superior' 才可称长期视野有收益；"
            "判为 'equivalent' 才可称差异小于 δ；'inconclusive' 一律写证据不足。"
        ),
        "note": "不因某个两步策略不佳否定全部长期策略：plan2/plan3/plan2_hardrisk 是三条独立检验",
    },
    "reference_from_exp01_r4": {
        "scope": "EXP-01-R4：2 题预算 + 固定 S46 + 窄候选池 + 单步 + 目标总体 AUC",
        "numbers_for_contrast_only": [-0.0012, -0.0042, 0.0032],
        "forbidden_inference": "不得把该结论推广成本量表上'序贯选题无空间'",
    },
    "privacy": "逐人轨迹只写 private/runs/ 与 outputs/_traces/；outputs/d/ 只放聚合结果",
}


def main() -> int:
    C.ensure_dirs()
    out = C.SUB_DIRS["d"] / "_plan_declaration.json"
    payload = dict(DECLARATION)
    payload["arm_labels_zh"] = H.ARM_LABELS_ZH
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"预注册写入 {out}")
    print(json.dumps({k: payload[k] for k in
                      ("budgets", "horizon_contrast", "arms", "equivalence")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
