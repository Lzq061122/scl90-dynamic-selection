"""EXP-01D 总入口：一次干净进程跑完四层（统计关联 / 组合增量 / 序贯收益 / 冗余与代表案例）。

用法（PowerShell，新进程）
-------------------------
    cd scl90-dynamic-selection\\exp01_intrinsic
    $env:PYTHONPATH="src"; $env:PYTHONIOENCODING="utf-8"
    python scripts/d_dependence.py

依赖顺序：d1 落盘的 MI 矩阵是 d2/d4 的输入，d2 的 ΔAUC 表是 d4 代表案例的输入，
因此必须按 d1 → d2 → d3 → d4 执行。所有随机性用 config 中固定种子，逐次复跑结果一致。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import d_common as C  # noqa: E402
import d_l1_association as d1_association  # noqa: E402
import d_l2_synergy as d2_synergy  # noqa: E402
import d_l3_sequential as d3_sequential  # noqa: E402
import d_l4_redundancy as d4_redundancy  # noqa: E402


def main() -> dict:
    t0 = time.time()
    env = C.env_report()
    print("=" * 78)
    print("EXP-01D 题目条件依赖、互补与冗余")
    print(json.dumps(env, ensure_ascii=False))
    print("三层证据互不替代：层1 统计关联 / 层2 组合额外预测价值 / 层3 序贯决策收益")
    print("=" * 78)

    s1 = d1_association.main()
    s2 = d2_synergy.main()
    s3 = d3_sequential.main()
    s4 = d4_redundancy.main()

    out = {
        "layer1_association": {k: s1[k] for k in
                               ("n_records", "mi_global_max", "mi_global_max_pair",
                                "n_pairs_mi_ge_0.15", "group_median_mi",
                                "focus_edges_bootstrapped", "n_boot_ci_excludes_0")},
        "layer2_joint_value": {k: s2[k] for k in
                               ("n_candidate_pairs", "delta_auc_max", "delta_auc_max_pair",
                                "delta_auc_median_candidate", "delta_auc_median_random",
                                "n_delta_ci_lo_gt0", "n_delta_seeds_all_positive",
                                "synergy_max", "n_synergy_excess_positive",
                                "n_synergy_perm_p_lt_0.05")},
        "layer3_sequential": {k: s3[k] for k in
                              ("j1", "k_fixed", "net_gain_by_seed", "net_gain_mean",
                               "seeds_gain_positive", "seeds_ci_excludes_0",
                               "oracle_gain_mean", "n_value_changers")},
        "layer4_redundancy": {k: s4[k] for k in
                              ("rho_resp_max", "n_pairs_literal_rule",
                               "n_pairs_operational_rule", "n_clusters_operational",
                               "n_clusters_mi_only", "panel_full_auc")},
        "elapsed_sec": round(time.time() - t0, 1),
        "env": env,
    }
    C.write_json(C.json_ready(out), "d_run_summary.json")
    print("=" * 78)
    print(json.dumps(C.json_ready(out), ensure_ascii=False, indent=2))
    print(f"总耗时 {out['elapsed_sec']}s")
    return out


if __name__ == "__main__":
    main()
