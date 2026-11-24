# 隐私与入库审查（privacy_final）

- 阶段：**终审（Lead 汇总前）**
- 生成时间：2026-11-24T21:05:41
- 扫描范围：`exp02_hidden_stratification/**` 中**会入库的全部文件**（枚举方式 `git ls-files --cached --others --exclude-standard`，与 git 索引状态无关）

## 1. 会入库的 CSV（header 扫描）

| 文件 | header（截断） | 结论 |
|---|---|---|
| `exp02_hidden_stratification/outputs/a/a_common_support.csv` | `﻿info_scope,scheme,n_cells_shared,n_G3_total,n_G3_in_shared,share_G3_in_shared,n_G7_total,n_G7_in_shared,share` | ok |
| `exp02_hidden_stratification/outputs/a/a_control_models_full90.csv` | `﻿info_scope,usable_for_deployment,method,policy,seed,K,spec_target,block,N,positives,miss_rate,auc_M1_group_on` | ok |
| `exp02_hidden_stratification/outputs/a/a_exact_match_strata.csv` | `﻿info_scope,scheme,method,K,spec_target,cell,group,N,positives,n_G3,recall_G3,n_G7,recall_G7,diff,gate_recall,` | ok |
| `exp02_hidden_stratification/outputs/a/a_g3_substrata.csv` | `﻿info_scope,policy,seed,method,K,spec_target,dim,level,group,N,positives,recall,recall_ci_low,recall_ci_high,m` | ok |
| `exp02_hidden_stratification/outputs/a/a_group_curve.csv` | `﻿group,N,positives,tp,fn,fp,tn,recall,fnr,specificity,share_of_all_fn,n_fn,gate_recall,gate_records,tests_reli` | ok |
| `exp02_hidden_stratification/outputs/a/a_group_recall.csv` | `﻿group,N,positives,tp,fn,fp,tn,recall,fnr,specificity,share_of_all_fn,n_fn,gate_recall,gate_records,tests_reli` | ok |
| `exp02_hidden_stratification/outputs/a/a_miss_by_stratum.csv` | `﻿info_scope,policy,seed,K,spec_target,stratum_key,positives,missed,miss_rate_within_stratum,share_of_all_fn,ga` | ok |
| `exp02_hidden_stratification/outputs/a/a_miss_composition.csv` | `﻿info_scope,policy,seed,method,K,spec_target,dim,level,positives,missed,miss_rate_within_level,share_of_all_fn` | ok |
| `exp02_hidden_stratification/outputs/a/a_miss_flip_hist.csv` | `﻿info_scope,policy,K,spec_target,bin_lo,bin_hi,n_missed,n_all_positive,density_missed,density_all_positive,not` | ok |
| `exp02_hidden_stratification/outputs/a/a_overall_by_budget.csv` | `﻿info_scope,method,policy,seed,K,subset,N,positives,recall,specificity,auc,pr_auc,brier,mean_p,gate_recall,gat` | ok |
| `exp02_hidden_stratification/outputs/a/a_paired_tests.csv` | `﻿info_scope,method_a,method_b,metric,K,subset,spec_target,N,positives,recall_a,recall_b,point,lo,hi,p_value_re` | ok |
| `exp02_hidden_stratification/outputs/a/a_partition_power.csv` | `﻿info_scope,split,group,N,positives,hard_positive,hard_near_boundary,n_clusters,gate_positive` | ok |
| `exp02_hidden_stratification/outputs/a/a_severity_controlled.csv` | `﻿info_scope,method,policy,seed,K,spec_target,method_a,method_b,contrast,metric,adjust,point,lo,hi,p_value_reco` | ok |
| `exp02_hidden_stratification/outputs/a/a_trend_by_budget.csv` | `﻿info_scope,policy,seed,method,subset,recall_K5,recall_K10,recall_K15,recall_K20,recall_K30,recall_K40,delta_K` | ok |
| `exp02_hidden_stratification/outputs/b/b_component_attribution.csv` | `﻿info_scope,swap,controlled_for,method_a,method_b,policy_a,policy_b,classifier_a,classifier_b,subset,metric,N,` | ok |
| `exp02_hidden_stratification/outputs/b/b_counterfactual_items.csv` | `﻿info_scope,policy,tau,item,n_flips,share_of_recovered` | ok |
| `exp02_hidden_stratification/outputs/b/b_counterfactual_recovery.csv` | `﻿info_scope,policy,classifier,tau,subset,n,share_of_that_subset,recovered_n,recovered_rate,median_added_items,` | ok |
| `exp02_hidden_stratification/outputs/b/b_grid_results.csv` | `﻿info_scope,cell,policy,classifier,mode,K,tau,subset,N,positives,recall,specificity,recall_ci_low,recall_ci_hi` | ok |
| `exp02_hidden_stratification/outputs/b/b_group_earlystop.csv` | `﻿info_scope,policy,classifier,tau,group,kind,compared_to,N,positives,recall,recall_earlystop,recall_fixed,poin` | ok |
| `exp02_hidden_stratification/outputs/b/b_stop_point_dist.csv` | `﻿info_scope,policy,classifier,tau,subset,bucket,n,N_subset,share,gate_recall` | ok |
| `exp02_hidden_stratification/outputs/b/b_who_stopped_early.csv` | `﻿info_scope,policy,tau,dim,level,n_stopped_negative,share_of_stopped_negative,n_positive_in_level,miss_rate_in` | ok |
| `exp02_hidden_stratification/outputs/c/c_confound_c6_pairs.csv` | `﻿baseline,L,info_scope,pair,n_reviewed_q,n_reviewed_severity,added_items_q,added_items_severity,recovered_q,re` | ok |
| `exp02_hidden_stratification/outputs/c/c_confound_controls.csv` | `﻿baseline,info_scope,confound_id,confound_zh,comparison,arm,ref_arm,L,metric,value_a,value_b,n_tau,n_tau_posit` | ok |
| `exp02_hidden_stratification/outputs/c/c_cost_efficiency.csv` | `﻿baseline,arm,L,info_scope,recall,gate_recall,gate_records,threshold_from_calib,degenerate,recovered,recovered` | ok |
| `exp02_hidden_stratification/outputs/c/c_gate_x_item_pairs.csv` | `﻿baseline,info_scope,L,item_selection,n_reviewed_q,n_reviewed_severity,depth_per_subject,recovered_q_gate,reco` | ok |
| `exp02_hidden_stratification/outputs/c/c_item_signal_pairs.csv` | `﻿baseline,info_scope,L,arm_a,arm_b,pair,n_reviewed_a,n_reviewed_b,depth_per_subject,added_items_a,added_items_` | ok |
| `exp02_hidden_stratification/outputs/c/c_matched_operating_points.csv` | `﻿baseline,info_scope,arm,L,ref_arm,role,tau_at_match,recovered_at_match,new_fp_at_match,recovered_per_1000,new` | ok |
| `exp02_hidden_stratification/outputs/c/c_recovery_by_group.csv` | `﻿baseline,arm,L,stratum_dim,stratum,group,N,positives,recovered,new_fp,recall,fnr,n_fn,recovery_rate,share_of_` | ok |
| `exp02_hidden_stratification/outputs/c/c_replay_validation.csv` | `﻿section,check,baseline,arm,L,item,decile,n_units,predicted_mean,realized_mean,random_expectation,ratio,spearm` | ok |
| `exp02_hidden_stratification/outputs/c/c_review_pool.csv` | `﻿baseline,group,y,stop_bucket,n,hard_positive,hard_near_boundary,mean_p_stop,mean_stop_step` | ok |
| `exp02_hidden_stratification/outputs/c/c_risk_curve.csv` | `﻿baseline,info_scope,group,n_added,n,p_median,p_q25,p_q75,share_above_tau,y_pos_share` | ok |
| `exp02_hidden_stratification/outputs/c/c_strategy_comparison.csv` | `﻿baseline,arm,L,route,info_scope,pool_n,pool_pos,pool_neg,recovered,new_fp,recovered_per_1000,new_fp_per_1000,` | ok |
| `exp02_hidden_stratification/outputs/c/c_threshold_sensitivity.csv` | `﻿tau,pool_n,pool_pos,recovered,new_fp,recovered_per_1000,new_fp_per_1000,recovery_rate_of_pool_pos,info_scope,` | ok |
| `exp02_hidden_stratification/outputs/c/c_vs_random_pairs.csv` | `﻿baseline,info_scope,L,arm_a,arm_ref,code,n_reviewed_a,n_reviewed_ref,depth_per_subject,added_items_a,added_it` | ok |
| `exp02_hidden_stratification/outputs/c_robust/c_robust_pools.csv` | `﻿config,tau,kmin,pool_n,pool_pos,pool_neg,pool_share_of_val,stop_step_median,stop_step_p90,start_positive_pred` | ok |
| `exp02_hidden_stratification/outputs/c_robust/c_robust_recovery_composition.csv` | `﻿block,info_scope,arm,L,stratum,group,N,N_units,positives,recovered,new_fp,share_of_all_recovered,recall,gate_` | ok |
| `exp02_hidden_stratification/outputs/c_robust/c_robust_stoprule.csv` | `﻿config,tau,kmin,baseline,arm,role,label_zh,L,pool_n,pool_pos,pool_neg,recovered,new_fp,recall,recovered_per_1` | ok |
| `exp02_hidden_stratification/outputs/c_robust/c_robust_threshold.csv` | `﻿config,tau,kmin,baseline,arm,role,label_zh,L,pool_n,pool_pos,pool_neg,recovered,new_fp,recall,recovered_per_1` | ok |
| `exp02_hidden_stratification/outputs/d/d_candidate_pool_effect.csv` | `﻿arm,pool,k,eligible_candidates_at_k20,screening_basis,recall,specificity,g3_recall,hard_recall,worst_recall,a` | ok |
| `exp02_hidden_stratification/outputs/d/d_equivalence.csv` | `﻿decision_rule,k,method_a,method_b,metric,point,lo,hi,p_value_recommended,p_boot_descriptive,mcnemar_b,mcnemar` | ok |
| `exp02_hidden_stratification/outputs/d/d_group_recall.csv` | `﻿arm,k,decision_rule,threshold,group,N,positives,n_fn,n_fp,recall,specificity,gate_recall,gate_records,share_o` | ok |
| `exp02_hidden_stratification/outputs/d/d_horizon_contrast.csv` | `﻿prefix_items,append_L,total_items,k,arm,arm_label_zh,decision_rule,threshold,threshold_source,threshold_selec` | ok |
| `exp02_hidden_stratification/outputs/d/d_horizon_paired.csv` | `﻿prefix_items,append_L,total_items,k,arm,arm_label_zh,decision_rule,threshold,threshold_source,threshold_selec` | ok |
| `exp02_hidden_stratification/outputs/d/d_policy_comparison.csv` | `﻿arm,arm_label_zh,k,decision_rule,threshold,threshold_source,threshold_selected_in_sample,degenerate,split,inf` | ok |
| `exp02_hidden_stratification/outputs/e/_calib_config_digest.csv` | `﻿arm,spec_target,tag,info_scope,stop_family,tau_judge,delta,k_min,k_max,fixed_k,mean_items,recall,specificity,` | ok |
| `exp02_hidden_stratification/outputs/e/e_budget_dist.csv` | `﻿method,spec_target,stop_family,k,tau_judge,item_count,share,is_median,quantile_tag,info_scope,split,recall_ta` | ok |
| `exp02_hidden_stratification/outputs/e/e_compare.csv` | `﻿kind,method,spec_target,recall_level,mean_items,recall,specificity,note,info_scope,split,g3_recall,worst_reca` | ok |
| `exp02_hidden_stratification/outputs/e/e_frontier.csv` | `﻿method,arm_label_zh,stop_family,spec_target,k,threshold_from_calib,threshold_selected_in_sample,degenerate,me` | ok |
| `exp02_hidden_stratification/outputs/e/e_group_budget.csv` | `﻿method,cell,group,spec_target,recall_target,N,positives,recall,gate_recall,mean_items,median_items,info_scope` | ok |
| `exp02_hidden_stratification/outputs/e/e_pareto.csv` | `﻿method,spec_target,stop_family,mean_items,recall,specificity,g3_recall,worst_recall,hard_recall,share_full90,` | ok |
| `exp02_hidden_stratification/outputs/e/e_workpoints.csv` | `﻿method,arm_label_zh,recall_target,spec_target,stop_family,tau_judge,delta,k_min,k_max,fixed_k,threshold_from_` | ok |
| `exp02_hidden_stratification/outputs/lead/test_confirm.csv` | `split,policy,budget,n,n_pos,auc,recall,specificity,balanced_acc,brier,recall_G3,n_G3,recall_G5,n_G5,recall_G6,` | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02a_mh_recomputed.csv` | `policy,K,unadj_point,unadj_p,n_clusters,mh_flip_point,mh_flip_strata_used,mh_flip_coverage_G3,mh_flip_coverage` | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02a_recomputed.csv` | `policy,K,threshold,spec_calib,spec_val,spec_dev,spec_within_tol,recall_all,G3,G7,G5,G6,G2,worst_group,worst_re` | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02a_reconcile.csv` | `table,key,metric,claimed,recomputed,diff,tolerance,verdict` | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02a_support_recomputed.csv` | `scheme,n_levels,n_cells_shared,share_G3_in_shared,share_G7_in_shared,levels` | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02b_component_check.csv` | `swap,method_a,method_b,policy_a,policy_b,clf_a,clf_b,mode_a,mode_b,n_changed,changed,self_consistent` | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02b_counterfactual_check.csv` | `row,stop_step,n_added,added_is_suffix,added_is_prefix,no_reanswer` | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02c_q.csv` | `baseline,L,arm_a,arm_b,p_value_recommended,q_value_bh,q_recomputed,q_bh_lt_0.05` | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02d_equivalence_check.csv` | `decision_rule,k,method_a,method_b,metric,point,lo,hi,p_value_recommended,p_boot_descriptive,mcnemar_b,mcnemar_` | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02e_frontier_reconcile.csv` | `key,in_frontier,same_config` | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02e_workpoints_reconcile.csv` | `key,in_csv,same_config,frozen_status,csv_status` | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_env_trace_reconcile.csv` | `table,key,metric,claimed,recomputed,diff,tolerance,verdict` | ok |
| `exp02_hidden_stratification/outputs/x_c/audit_c_checks.csv` | `﻿check_id,category,expectation,measured,verdict,severity,evidence` | ok |
| `exp02_hidden_stratification/outputs/x_c/audit_c_contrasts.csv` | `﻿baseline,L,contrast,n_a,n_b,d_per_1000,lo,hi,mcnemar_b,mcnemar_c,p_value,equal_counts,note` | ok |
| `exp02_hidden_stratification/outputs/x_c/audit_c_gate_structure.csv` | `﻿baseline,L,n_recovered_risk_aware,n_recovered_severity,recovered_sets_identical,symmetric_difference,n_recove` | ok |
| `exp02_hidden_stratification/outputs/x_c/audit_c_gate_x_item_interaction.csv` | `﻿baseline,item_policy,L,q_gate,sev_gate,delta,b,c,p` | ok |
| `exp02_hidden_stratification/outputs/x_c/audit_c_item_signal.csv` | `﻿baseline,L,risk_items,standard_items,delta_people,d_per_1000,lo,hi,b,c,p` | ok |
| `exp02_hidden_stratification/outputs/x_c/audit_c_recompute.csv` | `﻿item,claimed,recomputed,delta,unit,note` | ok |
| `exp02_hidden_stratification/outputs/x_c/audit_c_subset_rank.csv` | `﻿baseline,L,arm,subset,n_subset_pos,recovered,recovered_per_1000_subset` | ok |
| `exp02_hidden_stratification/outputs/x_c/audit_c_verify_c6.csv` | `﻿baseline,L,n_reviewed_mine,n_reviewed_claimed,added_items_mine,added_items_claimed,added_items_equal_between_` | ok |
| `exp02_hidden_stratification/outputs/x_c/audit_c_verify_ties.csv` | `﻿baseline,L,n_reviewed,n_tie_block,q_recovered,severity_recovered_mean,severity_recovered_min,severity_recover` | ok |
| `exp02_hidden_stratification/outputs/x_stat/validation_checks.csv` | `check_id,item,expectation,measured,verdict,severity,evidence` | ok |

## 2. 会入库的 JSON（逐人数组扫描）

| 文件 | 命中 | 结论 |
|---|---|---|
| `exp02_hidden_stratification/outputs/a/a_analysis_manifest.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/a/a_prefix_check.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/a/a_run_manifest.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/b/b_analysis_manifest.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/b/b_run_manifest.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/c/c_protocol.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/d/_plan_declaration.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/d/_plan_params.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/d/_report_meta.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/d/_run_log.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/e/_eval_meta.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/e/_workpoints_declared.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/e/_workpoints_declared_v1_before_refine.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/e/_workpoints_frozen.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/e/_workpoints_frozen_v1_before_info_scope.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/figures/c/_manifest.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/lead/test_confirm.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02a_summary.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_02c_de_summary.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/_detail/x2_env_trace_summary.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/d_e_selftest.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/evaluate_version.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/fig_manifests/a.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/fig_manifests/b.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/fig_manifests/c.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/fig_manifests/d.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/fig_manifests/e.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/historical_rl_status.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x/sanity_report.json` | 无 | ok |
| `exp02_hidden_stratification/outputs/x_stat/validation_summary.json` | 无 | ok |

## 3. 不入库区域（git check-ignore）

| 路径 | 是否被忽略 |
|---|---|
| `exp02_hidden_stratification\outputs\_traces\probe\x.jsonl` | ✔ ignored |
| `exp02_hidden_stratification\outputs\cache\probe.json` | ✔ ignored |
| `exp02_hidden_stratification\private\x.csv` | ✔ ignored |

## 4. `outputs/**` 下不得出现 `.py`（`_scripts/` 为声明例外，须已被 ignore）

| 文件 | 已声明例外 | 会入库 |
|---|---|---|
| `exp02_hidden_stratification\outputs\x\_scripts\x2_02a_verify.py` | 是（`outputs/**/_scripts/`） | **是 → BLOCK** |
| `exp02_hidden_stratification\outputs\x\_scripts\x2_02c_de.py` | 是（`outputs/**/_scripts/`） | 否（已 ignore） |
| `exp02_hidden_stratification\outputs\x\_scripts\x2_02e_config.py` | 是（`outputs/**/_scripts/`） | 否（已 ignore） |
| `exp02_hidden_stratification\outputs\x\_scripts\x2_env_trace.py` | 是（`outputs/**/_scripts/`） | **是 → BLOCK** |

## 5. 图表（可识别信息）

| 图 | 源表 manifest | 源表 header 检查 | 结论 |
|---|---|---|---|
| `exp02_hidden_stratification\outputs\figures\a\a_fig1_recall_by_budget.png` | ../../a/a_group_curve.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\a\a_fig2_miss_composition.png` | ../../a/a_miss_composition.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\a\a_fig3_flip_distance_missed.png` | ../../a/a_miss_flip_hist.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\b\b_fig4_fixed_vs_earlystop.png` | ../../b/b_grid_results.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\b\b_fig5_risk_after_stop.png` | ../../b/b_counterfactual_recovery.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\b\b_fig6_stop_and_recovery.png` | ../../b/b_stop_point_dist.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\c\c_fig5_risk_curve.png` | ../../c/c_risk_curve.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\c\c_fig6_recovery_efficiency.png` | ../../c/c_strategy_comparison.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\c\c_fig7_cost_per_recovery.png` | ../../c/c_cost_efficiency.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\d\d_fig1_horizon_contrast.png` | ../../d/d_horizon_contrast.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\d\d_fig2_policy_comparison.png` | ../../d/d_policy_comparison.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\e\e_fig1_frontier_recall_items.png` | ../../e/e_frontier.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\e\e_fig2_budget_distribution.png` | ../../e/e_budget_dist.csv | 通过 | ok |
| `exp02_hidden_stratification\outputs\figures\e\e_fig3_pareto_frontier.png` | ../../e/e_pareto.csv | 通过 | ok |

> 本节判定范围：图 → 源聚合表 → 源表 header（机器可核）。像素级内容见下一节。

## 审计局限（**必须随本文件的结论一起引用**）

1. **逐人层面的泄漏：已排除。** 依据是四级机器检查——会入库 CSV 的 header（无 `record_id`/`pattern_hash`/`S1..S90`）、会入库 JSON 的逐人数组扫描（无 ≥50 长度数值数组、无 `answers`/`items`/`p_trace` 类键）、`_traces`/`cache`/`private` 的 `git check-ignore`、以及图表源表的 header 复核。上面 BLOCK/WARN 的成立依据就是这四项，不含任何视觉判断。

2. **像素级内容：未经视觉核验（环境限制，不是流程遗漏）。** 本环境的模型无图像输入能力，直接调用图像工具会报错，原文照录：`cannot read "..." as an image: model "deepseek/deepseek-v4.1-flash" does not declare image input; switch to an image-capable model to read images`。因此「图里到底画了什么」没有人（也没有模型）真正看过。

3. **已做的代码级代理检查**（可复算，`figure_code_audit()`）：
   - 绘图脚本里 `.scatter(` 调用共 **0** 次（确认为 0：图上没有逐人散点）；
   - `_traces` 只出现在聚合步骤，未直接进入绘图调用；
   - 图的标题/角标是否含 `info_scope`：代码级 **5/5** 个子实验达标（a/b 用 `suptitle`、c 用 `fig.text` 角标，均写 `info_scope=answered_k`）。

4. **仍未验证的三项**（代码判不了，需图像能力或人眼）：
   - 坐标轴/标注是否暴露单个受测者（如某人的分数、题号序列）；
   - 分组图的 N 标注是否与源表 `N/positives` 一致（防错标）；
   - 图内文字渲染是否真的显示了上述角标（代码写了 ≠ 画出来了）。

## 结论（一行为准）

> 隐私终审 **BLOCK**（逐人字段维度）；图内容维度 **UNVERIFIED**（环境限制：无图像输入能力，见「审计局限」）

| 维度 | 判定 | 依据 |
|---|---|---|
| 逐人字段（CSV/JSON/ignore/源表） | BLOCK | 会入库 203 文件（CSV 73 / JSON 30）；BLOCK 2 / WARN 0 |
| 图内容（像素级） | UNVERIFIED | 模型无图像输入；仅完成代码级代理检查 |

- BLOCK: exp02_hidden_stratification/outputs/x/_scripts/x2_02a_verify.py: outputs 下的 .py 会入库；**已被 git 追踪 → .gitignore 对它无效**，修法：`git rm --cached exp02_hidden_stratification/outputs/x/_scripts/x2_02a_verify.py`（保留本地文件）或迁到 `scripts/`
- BLOCK: exp02_hidden_stratification/outputs/x/_scripts/x2_env_trace.py: outputs 下的 .py 会入库；**已被 git 追踪 → .gitignore 对它无效**，修法：`git rm --cached exp02_hidden_stratification/outputs/x/_scripts/x2_env_trace.py`（保留本地文件）或迁到 `scripts/`

### 待办备注（不影响本文件结论）
- `a_group_recall.csv` 与 `a_group_curve.csv`：**已确认不是别名**（前者 K=20 单预算、144 行、33,820 B；后者 K=5..40 曲线、768 行、183,725 B，sha256 不同），登记于 `outputs/a/deviations.md` D-A3，`scripts/ab_verify.py` 有硬检查防回归。若将来退化为同一份内容，汇总时按**一份**计。
- 本文件为**终审版**：逐人字段维度按全量（tracked ∪ untracked，`git ls-files`）复核；图内容维度按上文**永久标 UNVERIFIED**（环境限制，不随阶段变化）。若终审后仍有新产物写入 `exp02_hidden_stratification/**`，需重跑 `--stage final --strict` 并更新本文件的计数与时间戳。

> 生成：`scripts/x_privacy_scan.py --stage final`｜`evaluate.py` sha256 见 `outputs/x/evaluate_version.json`｜本文件可入库（不含逐人字段）
