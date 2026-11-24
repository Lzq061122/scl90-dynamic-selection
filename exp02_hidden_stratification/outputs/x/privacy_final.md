# 隐私与入库审查（privacy_final）

- 阶段：**预审（产物未齐，需在 02A–02E 出齐后重跑 `--stage final`）**
- 生成时间：2026-11-24T19:33:20
- 扫描范围：`exp02_hidden_stratification/**`（含 `git add -An` 会入库的全部文件）

## 1. 会入库的 CSV（header 扫描）

| 文件 | header（截断） | 结论 |
|---|---|---|
| `exp02_hidden_stratification\outputs\c\c_confound_controls.csv` | `﻿baseline,info_scope,confound_id,confound_zh,comparison,arm,ref_arm,L,metric,value_a,value_b,n_tau,n_tau_posit` | ok |
| `exp02_hidden_stratification\outputs\c\c_cost_efficiency.csv` | `﻿baseline,arm,L,recovered,recovered_per_1000,new_fp,new_fp_per_1000,net_per_1000,added_items_total,added_items` | ok |
| `exp02_hidden_stratification\outputs\c\c_matched_operating_points.csv` | `﻿baseline,info_scope,arm,L,ref_arm,role,tau_at_match,recovered_at_match,new_fp_at_match,recovered_per_1000,new` | ok |
| `exp02_hidden_stratification\outputs\c\c_recovery_by_group.csv` | `﻿arm,L,stratum_dim,stratum,n,positives,recovered,new_fp,recovery_rate,gate,gate_recall,gate_records,info_scope` | ok |
| `exp02_hidden_stratification\outputs\c\c_replay_validation.csv` | `﻿section,check,baseline,arm,L,item,decile,n_units,predicted_mean,realized_mean,random_expectation,ratio,spearm` | ok |
| `exp02_hidden_stratification\outputs\c\c_review_pool.csv` | `﻿baseline,group,y,stop_bucket,n,hard_positive,hard_near_boundary,mean_p_stop,mean_stop_step` | ok |
| `exp02_hidden_stratification\outputs\c\c_risk_curve.csv` | `﻿baseline,info_scope,group,n_added,n,p_median,p_q25,p_q75,share_above_tau,y_pos_share` | ok |
| `exp02_hidden_stratification\outputs\c\c_strategy_comparison.csv` | `﻿baseline,arm,L,route,info_scope,pool_n,pool_pos,pool_neg,recovered,new_fp,recovered_per_1000,new_fp_per_1000,` | ok |
| `exp02_hidden_stratification\outputs\c\c_threshold_sensitivity.csv` | `﻿tau,pool_n,pool_pos,recovered,new_fp,recovered_per_1000,new_fp_per_1000,recovery_rate_of_pool_pos,info_scope,` | ok |
| `exp02_hidden_stratification\outputs\d\d_candidate_pool_effect.csv` | `﻿arm,pool,k,eligible_candidates_at_k20,screening_basis,recall,specificity,g3_recall,hard_recall,worst_recall,a` | ok |
| `exp02_hidden_stratification\outputs\d\d_equivalence.csv` | `﻿decision_rule,k,arm_a,arm_b,recall_a,recall_b,spec_a,spec_b,diff_recall,ci_low,ci_high,p_value_recommended_mc` | ok |
| `exp02_hidden_stratification\outputs\d\d_horizon_contrast.csv` | `﻿prefix_items,append_L,total_items,arm,arm_label_zh,decision_rule,threshold,threshold_source,split,info_scope,` | ok |
| `exp02_hidden_stratification\outputs\d\d_policy_comparison.csv` | `﻿arm,arm_label_zh,k,decision_rule,threshold,threshold_selected_in_sample,threshold_source,degenerate_threshold` | ok |
| `exp02_hidden_stratification\outputs\x_stat\validation_checks.csv` | `check_id,item,expectation,measured,verdict,severity,evidence` | ok |

## 2. 会入库的 JSON（逐人数组扫描）

| 文件 | 命中 | 结论 |
|---|---|---|
| `exp02_hidden_stratification\outputs\a\a_prefix_check.json` | 无 | ok |
| `exp02_hidden_stratification\outputs\a\a_run_manifest.json` | 无 | ok |
| `exp02_hidden_stratification\outputs\c\c_protocol.json` | 无 | ok |
| `exp02_hidden_stratification\outputs\d\_plan_declaration.json` | 无 | ok |
| `exp02_hidden_stratification\outputs\d\_plan_params.json` | 无 | ok |
| `exp02_hidden_stratification\outputs\d\_report_meta.json` | 无 | ok |
| `exp02_hidden_stratification\outputs\d\_run_log.json` | 无 | ok |
| `exp02_hidden_stratification\outputs\x\d_e_selftest.json` | 无 | ok |
| `exp02_hidden_stratification\outputs\x\evaluate_version.json` | 无 | ok |
| `exp02_hidden_stratification\outputs\x\historical_rl_status.json` | 无 | ok |
| `exp02_hidden_stratification\outputs\x\sanity_report.json` | 无 | ok |
| `exp02_hidden_stratification\outputs\x_stat\validation_summary.json` | 无 | ok |

## 3. 不入库区域（git check-ignore）

| 路径 | 是否被忽略 |
|---|---|
| `exp02_hidden_stratification\outputs\_traces\probe\x.jsonl` | ✔ ignored |
| `exp02_hidden_stratification\outputs\cache\probe.json` | ✔ ignored |
| `exp02_hidden_stratification\private\x.csv` | ✔ ignored |

## 4. `outputs/**` 下不得出现 `.py`

- 无（✔）

## 5. 图表（可识别信息）

- 尚未产出图表（02A 图2/图3、02E 图8 待出）

## 结论

- 会入库文件：**61** 个（CSV 14 / JSON 12）
- BLOCK：**0**；WARN：**0**
- 状态：**PASS**

> 生成：`scripts/x_privacy_scan.py --stage pre`｜`evaluate.py` sha256 见 `outputs/x/evaluate_version.json`｜本文件可入库（不含逐人字段）
