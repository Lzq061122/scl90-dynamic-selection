# 子实验产物摘要

## a

### `a/a_boundary_margins.csv`  (61 行 × 23 列)

列：row_type, group, variable, n, n_valid, mean, sd, mean_ci_lo, mean_ci_hi, q00, q05, q25, q50, q75, q95, q100, share_abs_lt_0.10, share_abs_lt_0.10_wilson_lo, share_abs_lt_0.10_wilson_hi, on_boundary, on_boundary_n, on_boundary_share, note

```
row_type group variable    n  n_valid       mean        sd  mean_ci_lo  mean_ci_hi   q00   q05   q25   q50    q75   q95  q100  share_abs_lt_0.10  share_abs_lt_0.10_wilson_lo  share_abs_lt_0.10_wilson_hi  on_boundary  on_boundary_n  on_boundary_share note
quantile    G0 m1_total 8069     8069 -54.626596 11.805763  -57.165877  -52.841034 -70.0 -70.0 -64.0 -56.0 -47.00 -32.0 -12.0           0.000000                 0.000000e+00                     0.000476        False            0.0           0.000000  NaN
quantile    G2 m1_total   84       84 -16.178571  5.833350  -17.476605  -14.931023 -26.0 -25.0 -21.0 -16.0 -12.75  -7.0  -2.0           0.000000                 0.000000e+00                     0.043732        False            0.0           0.000000  NaN
quantile    G3 m1_total 2839     2839 -25.555830 12.451525  -25.998955  -25.035319 -59.0 -46.0 -35.0 -25.0 -16.00  -5.0  -1.0           0.000000                 0.000000e+00                     0.001351        False            0.0           0.000000  NaN
quantile    G5 m1_total  409      409  12.501222 11.817469   11.347085   13.760235   0.0   0.0   3.0   9.0  19.00  36.0  65.0           0.063570                 4.374758e-02                     0.091514        False           26.0           0.063570  NaN
quantile    G6 m1_total  471      471  -8.535032  5.587443   -9.037600   -8.044997 -24.0 -19.0 -13.0  -7.0  -4.00  -1.0  -1.0           0.000000                 8.673617e-19                     0.008090        False            0.0           0.000000  NaN
quantile    G7 m1_total 2499     2499  44.789516 39.997454   43.151549   46.490733   0.0   3.0  16.0  32.0  63.00 122.0 290.0           0.012005                 8.421910e-03                     0.017086        False           30.0           0.012005  NaN
```

### `a/a_c3_factor_trigger.csv`  (141 行 × 13 列)

列：row_type, group, key, n, denominator_n, share, share_wilson_lo, share_wilson_hi, share_boot_lo, share_boot_hi, n_items_in_factor, mean_max_factor_mean, note

```
     row_type group          key    n  denominator_n    share  share_wilson_lo  share_wilson_hi  share_boot_lo  share_boot_hi  n_items_in_factor  mean_max_factor_mean                         note
argmax_factor    G3 somatisation   44           2839 0.015498         0.011565         0.020741       0.011055       0.020029               12.0              1.238636 argmax 只取第一个最大值因子（并列时会被归到...
argmax_factor    G3    obsessive 2031           2839 0.715393         0.698512         0.731691       0.699640       0.732556               10.0              1.279124 argmax 只取第一个最大值因子（并列时会被归到...
argmax_factor    G3 relationship  322           2839 0.113420         0.102274         0.125611       0.102443       0.124340                9.0              1.240511 argmax 只取第一个最大值因子（并列时会被归到...
argmax_factor    G3   depression   95           2839 0.033462         0.027452         0.040734       0.026831       0.040264               13.0              1.260729 argmax 只取第一个最大值因子（并列时会被归到...
argmax_factor    G3      anxiety   33           2839 0.011624         0.008289         0.016279       0.008048       0.015659               10.0              1.200000 argmax 只取第一个最大值因子（并列时会被归到...
argmax_factor    G3    Hostility   85           2839 0.029940         0.024279         0.036872       0.024017       0.035912                6.0              1.296078 argmax 只取第一个最大值因子（并列时会被归到...
```

### `a/a_components_overlap.csv`  (40 行 × 14 列)

列：row_type, term, n, share_of_all, wilson_lo, wilson_hi, boot_lo, boot_hi, effect_name, effect_value, effect_lo, effect_hi, relation_type, note

```
row_type            term      n  share_of_all  wilson_lo  wilson_hi  boot_lo  boot_hi effect_name  effect_value  effect_lo  effect_hi relation_type note
  single        C1 总分≥70 2908.0      0.202352   0.195863   0.209000 0.179970 0.219316         NaN           NaN        NaN        NaN          经验计数  NaN
  single      C2 阳性题数>43 3054.0      0.212511   0.205900   0.219276 0.188841 0.229795         NaN           NaN        NaN        NaN          经验计数  NaN
  single     C3 最大因子均分≥1 6218.0      0.432677   0.424596   0.440794 0.388728 0.463054         NaN           NaN        NaN        NaN          经验计数  NaN
  single C1∨C2∨C3（R0 阳性） 6302.0      0.438522   0.430427   0.446650 0.393949 0.469043         NaN           NaN        NaN        NaN          经验计数  NaN
pairwise           C1&C2 2499.0      0.173892   0.167782   0.180176 0.154346 0.188828         NaN           NaN        NaN        NaN          经验计数  NaN
pairwise           C1&C3 2908.0      0.202352   0.195863   0.209000 0.179970 0.219316         NaN           NaN        NaN        NaN          经验计数  NaN
```

### `a/a_group_descriptives.csv`  (72 行 × 20 列)

列：group, variable, n, mean, mean_ci_lo, mean_ci_hi, sd, sd_ci_lo, sd_ci_hi, skew, skew_ci_lo, skew_ci_hi, q00, q05, q25, q50, q75, q95, q100, ci_method

```
group variable    n       mean  mean_ci_lo  mean_ci_hi        sd  sd_ci_lo  sd_ci_hi      skew  skew_ci_lo  skew_ci_hi  q00  q05  q25   q50    q75   q95  q100                    ci_method
   G0    total 8069  15.373404   12.834123   17.158966 11.805763 11.136449 12.239527  0.664696    0.631318    0.813756  0.0  0.0  6.0  14.0  23.00  38.0  58.0 均值/sd/偏度的 CI = 按 pattern_...
   G2    total   84  53.821429   52.523395   55.068977  5.833350  5.019297  6.453631  0.327085   -0.002687    0.683121 44.0 45.0 49.0  54.0  57.25  63.0  68.0 均值/sd/偏度的 CI = 按 pattern_...
   G3    total 2839  44.444170   44.001045   44.964681 12.451525 12.197921 12.702420 -0.056086   -0.111373    0.001756 11.0 24.0 35.0  45.0  54.00  65.0  69.0 均值/sd/偏度的 CI = 按 pattern_...
   G5    total  409  82.501222   81.347085   83.760235 11.817469 10.531226 12.915456  1.419450    1.105071    1.653358 70.0 70.0 73.0  79.0  89.00 106.0 135.0 均值/sd/偏度的 CI = 按 pattern_...
   G6    total  471  61.464968   60.962400   61.955003  5.587443  5.262086  5.868542 -0.521428   -0.671193   -0.362723 46.0 51.0 57.0  63.0  66.00  69.0  69.0 均值/sd/偏度的 CI = 按 pattern_...
   G7    total 2499 114.789516  113.151549  116.490733 39.997454 38.267188 41.804269  1.580144    1.373622    1.781922 70.0 73.0 86.0 102.0 133.00 192.0 360.0 均值/sd/偏度的 CI = 按 pattern_...
```

### `a/a_group_distribution.csv`  (8 行 × 22 列)

列：group, label_zh, combo_key, c1, c2, c3, n, share_of_all, share_of_all_wilson_lo, share_of_all_wilson_hi, share_of_all_boot_lo, share_of_all_boot_hi, share_of_positive, share_of_positive_wilson_lo, share_of_positive_wilson_hi, share_of_positive_boot_lo, share_of_positive_boot_hi, n_train, n_val, n_test, observed, note

```
group     label_zh combo_key  c1  c2  c3    n  share_of_all  share_of_all_wilson_lo  share_of_all_wilson_hi  share_of_all_boot_lo  share_of_all_boot_hi  share_of_positive  share_of_positive_wilson_lo  share_of_positive_wilson_hi  share_of_positive_boot_lo  share_of_positive_boot_hi  n_train  n_val  n_test  observed                         note
   G0 三项均不满足（总体阴性）      none   0   0   0 8069      0.561478                0.553350                0.569573              0.530957              0.606051                NaN                          NaN                          NaN                        NaN                        NaN     5648   1211    1210      True                          NaN
   G1      仅 C1 总分        C1   1   0   0    0      0.000000                0.000000                0.000267              0.000000              0.000000           0.000000                     0.000000                     0.000609                   0.000000                   0.000000        0      0       0     False 规则可达但经验稀有：0 条观测，见证答卷见 a_r...
   G2    仅 C2 阳性题数        C2   0   1   0   84      0.005845                0.004724                0.007230              0.004560              0.007307           0.013329                     0.010780                     0.016472                   0.010562                   0.016172       54     15      15      True       仅描述 / 探索（80 ≤ n < 300）
   G3    仅 C3 因子均分        C3   0   0   1 2839      0.197551                0.191122                0.204141              0.175972              0.213778           0.450492                     0.438242                     0.462802                   0.438282                   0.462742     1975    439     425      True                          NaN
   G4  C1+C2（无 C3）     C1+C2   1   1   0    0      0.000000                0.000000                0.000267              0.000000              0.000000           0.000000                     0.000000                     0.000609                   0.000000                   0.000000        0      0       0     False 规则可达但经验稀有：0 条观测，见证答卷见 a_r...
   G5  C1+C3（无 C2）     C1+C3   1   0   1  409      0.028460                0.025865                0.031307              0.024570              0.032162           0.064900                     0.059079                     0.071251                   0.058970                   0.070482      290     58      61      True                          NaN
```

### `a/a_sample_adequacy.csv`  (8 行 × 14 列)

列：group, label_zh, n, share_of_all, n_train, n_val, n_test, gate_300, gate_80, tier, single_condition_trigger, can_model_independently, min_n_short_for_300, impact_on_downstream

```
group     label_zh    n  share_of_all  n_train  n_val  n_test  gate_300  gate_80                   tier  single_condition_trigger can_model_independently  min_n_short_for_300         impact_on_downstream
   G0 三项均不满足（总体阴性） 8069      0.561478     5648   1211    1210      True     True           独立实验级（n≥300）                     False                 可（阴性基线）                    0 阴性基线充足（n≫300）；EXP-01B 组内 ...
   G1      仅 C1 总分    0      0.000000        0      0       0     False    False 观测 0 条（规则可达·经验稀有，不可建模）                     False                      不可                  300 不可建模（0 条）；EXP-02/03/04 不得...
   G2    仅 C2 阳性题数   84      0.005845       54     15      15     False     True       仅描述/探索（80≤n<300）                      True              不可（仅描述/探索）                  216 仅描述/探索（80≤n<300，且实际 84 条）...
   G3    仅 C3 因子均分 2839      0.197551     1975    439     425      True     True           独立实验级（n≥300）                      True                       可                    0 可独立建模（n≫300）：是“仅 C3”的唯一大样...
   G4  C1+C2（无 C3）    0      0.000000        0      0       0     False    False 观测 0 条（规则可达·经验稀有，不可建模）                     False                      不可                  300 不可建模（0 条）；与 G1 同理，属规则可达、经...
   G5  C1+C3（无 C2）  409      0.028460      290     58      61      True     True           独立实验级（n≥300）                     False                       可                    0 过 300 门槛（≈409），可做独立实验级推断，...
```

## b

### `b/b_factor_profile.csv`  (54 行 × 9 列)

列：group, n, factor, factor_size, factor_mean, factor_sd, share_ge1, mass_share, share_is_argmax

```
group    n       factor  factor_size  factor_mean  factor_sd  share_ge1  mass_share  share_is_argmax
   G0 8069 somatisation           12     0.115628   0.159783        0.0    0.089875         0.147478
   G0 8069    obsessive           10     0.390928   0.283389        0.0    0.260948         0.532284
   G0 8069 relationship            9     0.209444   0.225643        0.0    0.105417         0.105837
   G0 8069   depression           13     0.164437   0.191622        0.0    0.114362         0.050564
   G0 8069      anxiety           10     0.166439   0.174585        0.0    0.099535         0.035816
   G0 8069    Hostility            6     0.107366   0.167321        0.0    0.035246         0.034949
```

### `b/b_group_summary.csv`  (6 行 × 38 列)

列：group, group_label, n, tier, positive, total_mean, total_sd, total_p25, total_median, total_p75, total_min, total_max, pst_mean, pst_sd, pst_min, pst_max, max_factor_mean_mean, item_mean_avg, nonzero_rate_overall, high_rate_ge3_overall, zero_score_share, gini_items, gini_ci_lo, gini_ci_hi, hhi_items_norm, hhi_ci_lo, hhi_ci_hi, profile_entropy_norm, entropy_ci_lo, entropy_ci_hi, top10_item_share, top10_ci_lo, top10_ci_hi, answer_entropy_norm, all_zero_record_share, mean_pattern_multiplicity, n_unique_patterns, n_boot

```
group  group_label    n tier  positive  total_mean  total_sd  total_p25  total_median  total_p75  total_min  total_max  pst_mean    pst_sd  pst_min  pst_max  max_factor_mean_mean  item_mean_avg  nonzero_rate_overall  high_rate_ge3_overall  zero_score_share  gini_items  gini_ci_lo  gini_ci_hi  hhi_items_norm  hhi_ci_lo  hhi_ci_hi  profile_entropy_norm  entropy_ci_lo  entropy_ci_hi  top10_item_share  top10_ci_lo  top10_ci_hi  answer_entropy_norm  all_zero_record_share  mean_pattern_multiplicity  n_unique_patterns  n_boot
   G0 三项均不满足（总体阴性） 8069   正式     False   15.373404 11.805763        6.0          14.0      23.00          0         58 12.218491  9.414146        0       43              0.460339       0.170816              0.135761               0.003788          0.864239    0.460974    0.456684    0.465451        0.009135   0.008944   0.009355              0.922279       0.920731       0.923753          0.328986     0.325750     0.332078             0.300018               0.089974                  66.691659               7009     400
   G2    仅 C2 阳性题数   84   探索      True   53.821429  5.833350       49.0          54.0      57.25         44         68 50.238095  5.580990       44       68              0.866978       0.598016              0.558201               0.001984          0.441799    0.214527    0.201007    0.240880        0.001566   0.001385   0.001979              0.983658       0.979180       0.985629          0.178722     0.173780     0.188268             0.517205               0.000000                   1.000000                 84     400
   G3    仅 C3 因子均分 2839   正式      True   44.444170 12.451525       35.0          45.0      54.00         11         69 28.676647  8.131304        5       43              1.275227       0.493824              0.318629               0.033059          0.681371    0.415969    0.411520    0.420498        0.006789   0.006619   0.006958              0.938126       0.936708       0.939457          0.292613     0.289473     0.296092             0.581164               0.000000                   1.000704               2838     400
   G5  C1+C3（无 C2）  409   正式      True   82.501222 11.817469       73.0          79.0      89.00         70        135 38.024450  4.389089       19       43              1.928289       0.916680              0.422494               0.141809          0.577506    0.343104    0.334260    0.353870        0.004137   0.003919   0.004412              0.958766       0.955699       0.960987          0.233886     0.228966     0.239620             0.768337               0.000000                   1.000000                409     400
   G6  C2+C3（无 C1）  471   正式      True   61.464968  5.587443       57.0          63.0      66.00         46         69 49.363057  5.019307       44       67              1.230027       0.682944              0.548478               0.014131          0.451522    0.265307    0.258851    0.273797        0.002483   0.002365   0.002642              0.975491       0.973858       0.976666          0.209603     0.206718     0.214200             0.635793               0.000000                   1.000000                471     400
   G7     C1+C2+C3 2499   正式      True  114.789516 39.997454       86.0         102.0     133.00         70        360 64.013205 13.419817       44       90              1.991590       1.275439              0.711258               0.141345          0.288742    0.191105    0.186113    0.196583        0.001255   0.001189   0.001326              0.987522       0.986767       0.988184          0.174542     0.172523     0.176517             0.889305               0.000000                   1.231293               2469     400
```

### `b/b_item_profile.csv`  (540 行 × 29 列)

列：group, group_label, n_group, tier, reference, n_reference, item, factor, display_order, mean, mean_ci_lo, mean_ci_hi, sd, nonzero_rate, nonzero_ci_lo, nonzero_ci_hi, high_rate_ge3, ref_mean, ref_sd, ref_nonzero_rate, ref_high_rate_ge3, cliffs_delta, delta_ci_lo, delta_ci_hi, p_value, n_boot, q_within_group, q_all, significant

```
group  group_label  n_group tier reference  n_reference  item       factor  display_order     mean  mean_ci_lo  mean_ci_hi       sd  nonzero_rate  nonzero_ci_lo  nonzero_ci_hi  high_rate_ge3  ref_mean   ref_sd  ref_nonzero_rate  ref_high_rate_ge3  cliffs_delta  delta_ci_lo  delta_ci_hi  p_value  n_boot  q_within_group  q_all  significant
   G0 三项均不满足（总体阴性）     8069   正式        G0         8069     1 somatisation              1 0.304499    0.255081    0.344489 0.563390      0.256661       0.214614       0.291361       0.004462  0.304499 0.563390          0.256661           0.004462           0.0          NaN          NaN      NaN     400             NaN    NaN          NaN
   G0 三项均不满足（总体阴性）     8069   正式        G0         8069     4 somatisation              2 0.342174    0.286985    0.389067 0.585549      0.287272       0.241086       0.325363       0.003470  0.072500 0.296356          0.063825           0.000868           0.0          NaN          NaN      NaN     400             NaN    NaN          NaN
   G0 三项均不满足（总体阴性）     8069   正式        G0         8069    12 somatisation              3 0.368819    0.311536    0.418814 0.614887      0.304003       0.257083       0.343872       0.006073  0.069525 0.293289          0.059611           0.000496           0.0          NaN          NaN      NaN     400             NaN    NaN          NaN
   G0 三项均不满足（总体阴性）     8069   正式        G0         8069    27 somatisation              4 0.072500    0.058963    0.085363 0.296356      0.063825       0.052065       0.074730       0.000868  0.214277 0.538148          0.163961           0.007064           0.0          NaN          NaN      NaN     400             NaN    NaN          NaN
   G0 三项均不满足（总体阴性）     8069   正式        G0         8069    40 somatisation              5 0.375139    0.312544    0.426840 0.768545      0.238443       0.198429       0.271860       0.021316  0.115256 0.405529          0.089726           0.004462           0.0          NaN          NaN      NaN     400             NaN    NaN          NaN
   G0 三项均不满足（总体阴性）     8069   正式        G0         8069    42 somatisation              6 0.166068    0.138143    0.189959 0.430532      0.144256       0.117851       0.164608       0.001115  0.311315 0.642255          0.228653           0.010906           0.0          NaN          NaN      NaN     400             NaN    NaN          NaN
```

### `b/b_item_shape_adjusted.csv`  (450 行 × 20 列)

列：group, n_group, n_reference, item, factor, delta_overall, delta_shape_normalized, delta_total_residual, delta_pst_residual, delta_total_stratified, delta_pst_stratified, median_abs_delta_shape, median_abs_delta_shape_ci_lo, median_abs_delta_shape_ci_hi, support_total_strat, support_pst_strat, n_eligible_total_strata, n_eligible_pst_strata, n_boot_shape, strat_note

```
group  n_group  n_reference  item       factor  delta_overall  delta_shape_normalized  delta_total_residual  delta_pst_residual  delta_total_stratified  delta_pst_stratified  median_abs_delta_shape  median_abs_delta_shape_ci_lo  median_abs_delta_shape_ci_hi  support_total_strat  support_pst_strat  n_eligible_total_strata  n_eligible_pst_strata  n_boot_shape            strat_note
   G2       84         8069     1 somatisation       0.492782                0.279623              0.168242            0.150051                0.120669                   NaN                0.332546                      0.29971                      0.343254              0.797619                0.0                        2                      0           300 pst维度与G0无共同支撑(C2规则定义)
   G2       84         8069     4 somatisation       0.255214                0.229049             -0.394390           -0.398173                0.093171                   NaN                0.332546                      0.29971                      0.343254              0.797619                0.0                        2                      0           300 pst维度与G0无共同支撑(C2规则定义)
   G2       84         8069    12 somatisation       0.284530                0.258771             -0.343220           -0.347090                0.019623                   NaN                0.332546                      0.29971                      0.343254              0.797619                0.0                        2                      0           300 pst维度与G0无共同支撑(C2规则定义)
   G2       84         8069    27 somatisation       0.512706                0.394584              0.180063            0.177829                0.207019                   NaN                0.332546                      0.29971                      0.343254              0.797619                0.0                        2                      0           300 pst维度与G0无共同支撑(C2规则定义)
   G2       84         8069    40 somatisation       0.485739                0.430643              0.071669            0.068584                0.157114                   NaN                0.332546                      0.29971                      0.343254              0.797619                0.0                        2                      0           300 pst维度与G0无共同支撑(C2规则定义)
   G2       84         8069    42 somatisation       0.452669                0.293115              0.070108            0.019622                0.032064                   NaN                0.332546                      0.29971                      0.343254              0.797619                0.0                        2                      0           300 pst维度与G0无共同支撑(C2规则定义)
```

### `b/b_joint_support.csv`  (15 行 × 16 列)

列：group, reference, n_group, n_ref, joint_bins, n_eligible_strata, n_group_in_eligible, n_ref_in_eligible, support_share_group, support_share_ref, median_abs_delta_all, median_abs_delta_joint, retention_median_abs, cos_centered_all, cos_centered_joint_mean, l1_tv_all

```
group reference  n_group  n_ref  joint_bins  n_eligible_strata  n_group_in_eligible  n_ref_in_eligible  support_share_group  support_share_ref  median_abs_delta_all  median_abs_delta_joint  retention_median_abs  cos_centered_all  cos_centered_joint_mean  l1_tv_all
   G2        G0       84   8069         648                  0                    0                  0             0.000000           0.000000              0.418937                     NaN                   NaN          0.733780                      NaN   0.276097
   G3        G0     2839   8069         648                 16                 2073               4358             0.730187           0.540092              0.167565                0.022885              0.136573          0.904875                 0.854824   0.156095
   G5        G0      409   8069         648                  0                    0                  0             0.000000           0.000000              0.311324                     NaN                   NaN          0.748291                      NaN   0.245275
   G6        G0      471   8069         648                  1                   28                 13             0.059448           0.001611              0.401826                0.138736              0.345264          0.818015                 0.660956   0.245068
   G7        G0     2499   8069         648                  0                    0                  0             0.000000           0.000000              0.605665                     NaN                   NaN          0.687702                      NaN   0.297325
   G3        G2     2839     84         648                  0                    0                  0             0.000000           0.000000              0.220739                     NaN                   NaN          0.810439                      NaN   0.202435
```

### `b/b_rule_floors.csv`  (6 行 × 19 列)

列：group, n, rule_c1, rule_c2, rule_c3, implied_min_total, implied_max_total, implied_min_pst, implied_max_pst, implied_min_nonzero_rate, implied_min_total_if_pst_floor, obs_total_min, obs_total_max, obs_pst_min, obs_pst_max, obs_nonzero_rate_min, obs_nonzero_rate_mean, share_at_c3_floor, rule_satisfied_share

```
group    n  rule_c1  rule_c2  rule_c3  implied_min_total  implied_max_total  implied_min_pst  implied_max_pst  implied_min_nonzero_rate  implied_min_total_if_pst_floor  obs_total_min  obs_total_max  obs_pst_min  obs_pst_max  obs_nonzero_rate_min  obs_nonzero_rate_mean  share_at_c3_floor  rule_satisfied_share
   G0 8069    False    False    False                  0                 69                0               43                  0.000000                            0                 0             58            0           43              0.000000               0.135761                NaN                   1.0
   G2   84    False     True    False                  0                 69               44               90                  0.488889                           44                44             68           44           68              0.488889               0.558201                NaN                   1.0
   G3 2839    False    False     True                  0                 69                0               43                  0.000000                            0                11             69            5           43              0.055556               0.318629                1.0                   1.0
   G5  409     True    False     True                 70                360                0               43                  0.000000                            0                70            135           19           43              0.211111               0.422494                1.0                   1.0
   G6  471    False     True     True                  0                 69               44               90                  0.488889                           44                46             69           44           67              0.488889               0.548478                1.0                   1.0
   G7 2499     True     True     True                 70                360               44               90                  0.488889                           44                70            360           44           90              0.488889               0.711258                1.0                   1.0
```

### `b/b_seed_stability.csv`  (40 行 × 17 列)

列：seed, scope, group, n_group, n_reference, median_abs_delta_overall, median_abs_delta_total_strat, median_abs_delta_pst_strat, cos_centered, l1_tv, auc_shape_model, auc_shape_model_strat_pst, auc_shape_retention_pst, support_total_strat, support_pst_strat, n_eligible_total_strata, n_eligible_pst_strata

```
    seed scope group  n_group  n_reference  median_abs_delta_overall  median_abs_delta_total_strat  median_abs_delta_pst_strat  cos_centered    l1_tv  auc_shape_model  auc_shape_model_strat_pst  auc_shape_retention_pst  support_total_strat  support_pst_strat  n_eligible_total_strata  n_eligible_pst_strata
20261021 train    G2       54         5648                  0.427303                     0.114332                          NaN      0.722195 0.281518         0.922171                        NaN                      NaN             0.777778           0.000000                        2                      0
20261021 train    G3     1975         5648                  0.172254                     0.035971                     0.026472      0.901322 0.159908         0.763042                   0.596372                 0.366373             0.865316           1.000000                        5                      8
20261021 train    G5      290         5648                  0.312228                          NaN                     0.095955      0.739023 0.249319         0.875957                   0.646972                 0.390928             0.000000           0.986207                        0                      4
20261021 train    G6      321         5648                  0.408612                     0.095606                     0.113580      0.814272 0.253004         0.907981                   0.501235                 0.003026             0.383178           0.140187                        2                      1
20261021 train    G7     1772         5648                  0.615115                          NaN                     0.170351      0.682704 0.302994         0.947697                   0.584467                 0.188670             0.000000           0.027652                        0                      1
20261021  full    G2       84         8069                  0.418937                     0.096692                          NaN      0.733780 0.276097         0.927432                        NaN                      NaN             0.797619           0.000000                        2                      0
```

### `b/b_severity_matched.csv`  (870 行 × 20 列)

列：group, reference, strat_var, stratum, n_group, n_ref, eligible, cos_centered, l1_tv, euclid, mean_abs_delta, median_abs_delta, weight, n_eligible_strata, support_share_group, retention_mean_abs, retention_median_abs, pooled_median_abs_delta_ci_lo, pooled_median_abs_delta_ci_hi, n_boot

```
group reference strat_var stratum  n_group  n_ref  eligible  cos_centered    l1_tv   euclid  mean_abs_delta  median_abs_delta  weight  n_eligible_strata  support_share_group  retention_mean_abs  retention_median_abs  pooled_median_abs_delta_ci_lo  pooled_median_abs_delta_ci_hi  n_boot
   G2        G0     total     ALL       84   8069      True      0.733780 0.276097 0.089380        0.408841          0.418937     NaN                2.0                  NaN                 NaN                   NaN                          NaN                            NaN         0
   G2        G0     total  [0,10)        0   3013     False           NaN      NaN      NaN             NaN               NaN     NaN                NaN                  NaN                 NaN                   NaN                          NaN                            NaN         0
   G2        G0     total [10,20)        0   2381     False           NaN      NaN      NaN             NaN               NaN     NaN                NaN                  NaN                 NaN                   NaN                          NaN                            NaN         0
   G2        G0     total [20,30)        0   1584     False           NaN      NaN      NaN             NaN               NaN     NaN                NaN                  NaN                 NaN                   NaN                          NaN                            NaN         0
   G2        G0     total [30,40)        0    771     False           NaN      NaN      NaN             NaN               NaN     NaN                NaN                  NaN                 NaN                   NaN                          NaN                            NaN         0
   G2        G0     total [40,50)       25    285      True      0.829943 0.148520 0.038031        0.129463               NaN     NaN                NaN                  NaN                 NaN                   NaN                          NaN                            NaN         0
```

### `b/b_structure_vs_severity.csv`  (5 行 × 55 列)

列：group, n_group, n_reference, auc_total_level, delta_total_level, auc_pst_level, delta_pst_level, auc_total_level_stratified, auc_pst_level_stratified, auc_shape_model, auc_shape_model_ci_lo, auc_shape_model_ci_hi, delta_shape_model, auc_shape_model_strat_total, auc_shape_model_strat_total_ci_lo, auc_shape_model_strat_total_ci_hi, auc_shape_model_strat_pst, auc_shape_model_strat_pst_ci_lo, auc_shape_model_strat_pst_ci_hi, delta_shape_model_strat_total, delta_shape_model_strat_pst, auc_shape_retention_total, auc_shape_retention_total_ci_lo, auc_shape_retention_total_ci_hi, auc_shape_retention_pst, auc_shape_retention_pst_ci_lo, auc_shape_retention_pst_ci_hi, n_boot_auc, median_abs_delta_overall, median_abs_delta_shape, median_abs_delta_total_residual, median_abs_delta_pst_residual, median_abs_delta_total_stratified, median_abs_delta_pst_stratified, median_abs_delta_joint_stratified, retention_item_joint_strat, support_joint_strat, n_eligible_joint_strata, retention_item_total_residual, retention_item_pst_residual, retention_item_total_strat, retention_item_pst_strat, spearman_overall_vs_shape, spearman_overall_vs_total_strat, spearman_overall_vs_pst_strat, sign_agree_total_strat, sign_agree_pst_strat, support_total_strat, support_pst_strat, n_eligible_total_strata, n_eligible_pst_strata, severity_control_identifiable, support_note, share_all_zero_group, n_boot_shape

```
group  n_group  n_reference  auc_total_level  delta_total_level  auc_pst_level  delta_pst_level  auc_total_level_stratified  auc_pst_level_stratified  auc_shape_model  auc_shape_model_ci_lo  auc_shape_model_ci_hi  delta_shape_model  auc_shape_model_strat_total  auc_shape_model_strat_total_ci_lo  auc_shape_model_strat_total_ci_hi  auc_shape_model_strat_pst  auc_shape_model_strat_pst_ci_lo  auc_shape_model_strat_pst_ci_hi  delta_shape_model_strat_total  delta_shape_model_strat_pst  auc_shape_retention_total  auc_shape_retention_total_ci_lo  auc_shape_retention_total_ci_hi  auc_shape_retention_pst  auc_shape_retention_pst_ci_lo  auc_shape_retention_pst_ci_hi  n_boot_auc  median_abs_delta_overall  median_abs_delta_shape  median_abs_delta_total_residual  median_abs_delta_pst_residual  median_abs_delta_total_stratified  median_abs_delta_pst_stratified  median_abs_delta_joint_stratified  retention_item_joint_strat  support_joint_strat  n_eligible_joint_strata  retention_item_total_residual  retention_item_pst_residual  retention_item_total_strat  retention_item_pst_strat  spearman_overall_vs_shape  spearman_overall_vs_total_strat  spearman_overall_vs_pst_strat  sign_agree_total_strat  sign_agree_pst_strat  support_total_strat  support_pst_strat  n_eligible_total_strata  n_eligible_pst_strata  severity_control_identifiable                 support_note  share_all_zero_group  n_boot_shape
   G2       84         8069         0.996534           0.993068       1.000000         1.000000                    0.853054                       NaN         0.927432               0.915373               0.937704           0.854863                     0.788831                     0.720218                           0.850829                              NaN                     0.430421                         0.840770                         0.577661                            NaN                   0.675735                     0.518355                         0.804766                          NaN                    -0.164438                       0.794991           400                  0.418937                0.332546                     0.195479                         0.207692                       0.096692                                NaN                              NaN                               NaN             0.000000                        0                     0.466607                       0.495760                    0.230803                       NaN                   0.762703                     0.288455                              NaN                  0.755556                   NaN             0.797619           0.000000                        2                      0                         True   pst维度与G0无共同支撑（C2规则定义）; to...                   0.0           300
   G3     2839         8069         0.941789           0.883578       0.885895         0.771789                    0.638478                  0.574941         0.766520               0.756389               0.776541           0.533040                     0.568510                     0.552402                           0.587658                         0.608064                     0.591348                         0.622809                         0.137020                       0.216128                   0.257055                     0.199096                         0.319951                     0.405463                     0.350965                       0.453755           400                  0.167565                0.102854                     0.439000                         0.376866                       0.037548                           0.028203                         0.022885                          0.136573             0.730187                       16                     2.619878                       2.249076                    0.224078                  0.168310                   0.791645                     0.350504                         0.756283                  0.211111              0.611111             0.865798           1.000000                        5                      8                         True                     两个维度均有共同支撑                   0.0           300
   G5      409         8069         1.000000           1.000000       0.983147         0.966295                         NaN                  0.642254         0.881695               0.871394               0.891889           0.763391                          NaN                          NaN                                NaN                         0.656667                     0.613644                         0.698233                              NaN                       0.313335                        NaN                          NaN                              NaN                     0.410451                     0.300916                       0.513250           400                  0.311324                0.183715                     0.241392                         0.275480                            NaN                           0.108866                              NaN                               NaN             0.000000                        0                     0.775373                       0.884865                         NaN                  0.349687                   0.671696                          NaN                         0.907873                       NaN              0.755556             0.000000           0.990220                        0                      4                         True   total维度与G0无共同支撑（C1规则定义）; ...                   0.0           300
   G6      471         8069         0.999484           0.998967       1.000000         1.000000                    0.862400                  1.000000         0.909550               0.902236               0.917543           0.819099                     0.670526                     0.530698                           0.758905                         0.511701                     0.400675                         0.615245                         0.341052                       0.023403                   0.416374                     0.075496                         0.629439                     0.028572                    -0.242862                       0.276366           400                  0.401826                0.303819                     0.159121                         0.165293                       0.095317                           0.103099                         0.138736                          0.345264             0.059448                        1                     0.395995                       0.411354                    0.237209                  0.256577                   0.629716                     0.256303                         0.578289                  0.733333              0.688889             0.358811           0.131635                        2                      1                         True                     两个维度均有共同支撑                   0.0           300
   G7     2499         8069         1.000000           1.000000       1.000000         1.000000                         NaN                  1.000000         0.950461               0.946165               0.954977           0.900922                          NaN                          NaN                                NaN                         0.579710                     0.482363                         0.683472                              NaN                       0.159420                        NaN                          NaN                              NaN                     0.176952                    -0.039516                       0.405888           400                  0.605665                0.461338                     0.034763                         0.072534                            NaN                           0.174766                              NaN                               NaN             0.000000                        0                     0.057397                       0.119759                         NaN                  0.288551                   0.398988                          NaN                         0.744836                       NaN              0.733333             0.000000           0.027611                        0                      1                         True   total维度与G0无共同支撑（C1规则定义）; ...                   0.0           300
```

## c

### `c/c_coverage.csv`  (130 行 × 7 列)

列：k, group, tier, global_topk_size, group_top10_covered, coverage, covered_items

```
 k group tier  global_topk_size  group_top10_covered  coverage  covered_items
 5    G2   探索                 5                    1       0.1             57
 5    G3   推断                 5                    5       0.5 28,41,46,55,57
 5    G5   推断                 5                    5       0.5 28,41,46,55,57
 5    G6   推断                 5                    4       0.4    28,46,55,57
 5    G7   推断                 5                    4       0.4    28,41,55,57
 6    G2   探索                 6                    1       0.1             57
```

### `c/c_item_auc_by_group.csv`  (450 行 × 17 列)

列：group, tier, group_n, g0_n, item, factor, auc, cliffs_delta, ci_lo, ci_hi, p_mwu, q_fdr_bh, rank_in_group, is_top10, global_auc, global_rank, delta_vs_global

```
group tier  group_n  g0_n  item       factor      auc  cliffs_delta    ci_lo    ci_hi        p_mwu     q_fdr_bh  rank_in_group  is_top10  global_auc  global_rank  delta_vs_global
   G2   探索       84  8069     1 somatisation 0.746391      0.492782 0.689095 0.792983 3.223631e-24 4.330251e-24             26     False    0.667905           54         0.078486
   G2   探索       84  8069     2      anxiety 0.760151      0.520301 0.713808 0.807093 4.982714e-25 7.006942e-25             19     False    0.775240           14        -0.015090
   G2   探索       84  8069     3    obsessive 0.704842      0.409684 0.653525 0.758290 1.216154e-15 1.368173e-15             49     False    0.792170           10        -0.087328
   G2   探索       84  8069     4 somatisation 0.627607      0.255214 0.578938 0.679904 9.801554e-21 1.208411e-20             80     False    0.602356           87         0.025251
   G2   探索       84  8069     5   depression 0.656473      0.312947 0.600734 0.712922 4.223458e-11 4.471896e-11             66     False    0.661060           59        -0.004587
   G2   探索       84  8069     6 relationship 0.668633      0.337267 0.612445 0.723207 5.105778e-18 6.046316e-18             65     False    0.689125           43        -0.020492
```

### `c/c_item_auc_global.csv`  (90 行 × 15 列)

列：item, factor, n_pos, n_neg, mean_pos, mean_neg, auc, cliffs_delta, ci_lo, ci_hi, bootstrap_reps, p_mwu, q_fdr_bh, rank_auc, in_top10

```
 item       factor  n_pos  n_neg  mean_pos  mean_neg      auc  cliffs_delta    ci_lo    ci_hi  bootstrap_reps  p_mwu  q_fdr_bh  rank_auc  in_top10
   46    obsessive   6302   8069  1.783085  0.463874 0.830668      0.661336 0.814926 0.851064            1000    0.0       0.0         1      True
   55    obsessive   6302   8069  1.476833  0.321105 0.826961      0.653922 0.812513 0.844300            1000    0.0       0.0         2      True
   28    obsessive   6302   8069  1.456363  0.291858 0.826209      0.652419 0.813378 0.841831            1000    0.0       0.0         3      True
   57      anxiety   6302   8069  1.442558  0.277854 0.810293      0.620586 0.797251 0.825233            1000    0.0       0.0         4      True
   41 relationship   6302   8069  1.523961  0.332755 0.806916      0.613832 0.793160 0.823675            1000    0.0       0.0         5      True
   11    Hostility   6302   8069  1.532212  0.401041 0.805688      0.611376 0.789975 0.825003            1000    0.0       0.0         6      True
```

### `c/c_item_auc_pairwise.csv`  (900 行 × 19 列)

列：pair, group_a, group_b, tier, n_a, n_b, item, factor, auc, signed_auc, abs_dev, ci_lo, ci_hi, ci_abs_lo, ci_abs_hi, p_mwu, q_fdr_bh, rank_by_absdev, is_top10

```
    pair group_a group_b tier  n_a  n_b  item       factor      auc  signed_auc  abs_dev    ci_lo    ci_hi  ci_abs_lo  ci_abs_hi        p_mwu     q_fdr_bh  rank_by_absdev  is_top10
G2_vs_G3      G2      G3   探索   84 2839     1 somatisation 0.346639    0.346639 0.153361 0.304829 0.391370   0.108630   0.195171 4.145863e-08 1.203638e-07              15     False
G2_vs_G3      G2      G3   探索   84 2839     2      anxiety 0.451073    0.451073 0.048927 0.416059 0.488317   0.011683   0.083941 1.016467e-01 1.143525e-01              77     False
G2_vs_G3      G2      G3   探索   84 2839     3    obsessive 0.579499    0.579499 0.079499 0.543908 0.617592   0.043908   0.117592 8.812486e-03 1.183767e-02              63     False
G2_vs_G3      G2      G3   探索   84 2839     4 somatisation 0.403764    0.403764 0.096236 0.352764 0.452253   0.047747   0.147236 1.733927e-07 4.334816e-07              50     False
G2_vs_G3      G2      G3   探索   84 2839     5   depression 0.452058    0.452058 0.047942 0.402324 0.499347   0.005129   0.097676 8.866824e-02 1.010145e-01              79     False
G2_vs_G3      G2      G3   探索   84 2839     6 relationship 0.441395    0.441395 0.058605 0.391651 0.492916   0.008648   0.108349 2.765610e-02 3.363580e-02              69     False
```

### `c/c_item_mi_ig.csv`  (90 行 × 21 列)

列：item, factor, mi_group_nats, h_group_nats, ig_nats, ig_norm_over_hgroup, sym_norm_mi, h_item_nats, mi_y_nats, h_y_nats, ig_y_norm, auc_global, max_group_auc, mi_rank, auc_rank, maxgroup_auc_rank, rank_gap_mi_vs_auc, abs_rank_gap, in_top10_mi, in_top10_auc, in_both_top10

```
 item     factor  mi_group_nats  h_group_nats  ig_nats  ig_norm_over_hgroup  sym_norm_mi  h_item_nats  mi_y_nats  h_y_nats  ig_y_norm  auc_global  max_group_auc  mi_rank  auc_rank  maxgroup_auc_rank  rank_gap_mi_vs_auc  abs_rank_gap  in_top10_mi  in_top10_auc  in_both_top10
   31 depression       0.257307      1.192027 0.257307             0.215857     0.223233     1.113246   0.183666  0.685569   0.267903    0.796588       0.924242        1         8                  1                   7             7         True          True           True
   57    anxiety       0.256567      1.192027 0.256567             0.215236     0.214144     1.204183   0.190117  0.685569   0.277313    0.810293       0.922307        2         4                  2                   2             2         True          True           True
   28  obsessive       0.253865      1.192027 0.253865             0.212969     0.211425     1.209445   0.206143  0.685569   0.300688    0.826209       0.911203        3         3                  4                   0             0         True          True           True
   30 depression       0.253634      1.192027 0.253634             0.212775     0.233595     0.979543   0.168153  0.685569   0.245274    0.770283       0.917018        4        18                  3                  14            14         True         False          False
   55  obsessive       0.247050      1.192027 0.247050             0.207252     0.204562     1.223378   0.206553  0.685569   0.301287    0.826961       0.906149        5         2                  6                  -3             3         True          True           True
   46  obsessive       0.236409      1.192027 0.236409             0.198325     0.185605     1.355411   0.204663  0.685569   0.298530    0.830668       0.895368        6         1                 13                  -5             5         True          True           True
```

### `c/c_rank_agreement.csv`  (30 行 × 11 列)

列：comparison_type, a, b, scoring, n_items, spearman, kendall, top10_overlap, top10_jaccard, top10_overlap_random_expect, tier

```
comparison_type  a  b   scoring  n_items  spearman  kendall  top10_overlap  top10_jaccard  top10_overlap_random_expect tier
 group_vs_group G2 G3 auc_vs_G0       90  0.476297 0.338826              1       0.052632                     1.111111   探索
 group_vs_group G2 G5 auc_vs_G0       90  0.556340 0.384769              3       0.176471                     1.111111   探索
 group_vs_group G2 G6 auc_vs_G0       90  0.765568 0.575531              5       0.333333                     1.111111   探索
 group_vs_group G2 G7 auc_vs_G0       90  0.709100 0.509114              4       0.250000                     1.111111   探索
 group_vs_group G3 G5 auc_vs_G0       90  0.960999 0.825218              7       0.538462                     1.111111   推断
 group_vs_group G3 G6 auc_vs_G0       90  0.874075 0.696380              5       0.333333                     1.111111   推断
```

### `c/c_rank_by_group.csv`  (100 行 × 19 列)

列：group, tier, rank_in_group, item, factor, auc, ci_lo, ci_hi, cliffs_delta, global_auc, global_rank, delta_vs_global, delta_ci_lo, delta_ci_hi, delta_centered, delta_centered_ci_lo, delta_centered_ci_hi, group_median_delta, global_bottom50pct

```
group tier  rank_in_group  item       factor      auc    ci_lo    ci_hi  cliffs_delta  global_auc  global_rank  delta_vs_global  delta_ci_lo  delta_ci_hi  delta_centered  delta_centered_ci_lo  delta_centered_ci_hi  group_median_delta  global_bottom50pct
   G2   探索              1    33      anxiety 0.824440 0.775494 0.873485      0.648880    0.682064           47         0.142376     0.092074     0.191062        0.131397              0.081503              0.181306            0.010979                True
   G2   探索              2    18     paranoia 0.816837 0.767275 0.862262      0.633674    0.738902           28         0.077936     0.029613     0.121934        0.066957              0.017016              0.112948            0.010979               False
   G2   探索              3    57      anxiety 0.813272 0.770982 0.853329      0.626544    0.810293            4         0.002979    -0.035236     0.035999       -0.008000             -0.044999              0.025955            0.010979               False
   G2   探索              4    30   depression 0.799927 0.747268 0.844737      0.599855    0.770283           18         0.029645    -0.022185     0.073320        0.018666             -0.031504              0.064227            0.010979               False
   G2   探索              5    80      anxiety 0.798562 0.744725 0.847369      0.597124    0.720530           33         0.078031     0.025489     0.126814        0.067053              0.014749              0.115730            0.010979               False
   G2   探索              6    34 relationship 0.794448 0.749625 0.839466      0.588897    0.787926           11         0.006523    -0.035552     0.047547       -0.004456             -0.047706              0.035807            0.010979               False
```

### `c/c_specialist_items.csv`  (2 行 × 19 列)

列：group, tier, definition, item, factor, global_auc, global_rank, group_auc, group_rank, delta, delta_ci_lo, delta_ci_hi, delta_centered, delta_centered_ci_lo, delta_centered_ci_hi, boot_top10_rate, seed_repro_count, seed_repro_seeds, stable

```
group tier                   definition  item  factor  global_auc  global_rank  group_auc  group_rank    delta  delta_ci_lo  delta_ci_hi  delta_centered  delta_centered_ci_lo  delta_centered_ci_hi  boot_top10_rate  seed_repro_count             seed_repro_seeds  stable
   G2   探索      primary_global_bottom50    33 anxiety    0.682064           47   0.824440           1 0.142376     0.092074     0.191062        0.131397              0.081503              0.181306            0.927                 4 20261021|20261022|2026102...    True
   G2   探索 sensitivity_global_rank_gt30    80 anxiety    0.720530           33   0.798562           5 0.078031     0.025489     0.126814        0.067053              0.014749              0.115730            0.676                 3   20261021|20261022|20261024    True
```

### `c/c_stability.csv`  (86 行 × 8 列)

列：group, tier, dimension, comparison, metric, value, n_group_train, note

```
group tier                 dimension           comparison        metric  value  n_group_train                         note
   G2   探索 seed_train_vs_full_sample         seed20261021 top10_overlap    7.0           54.0 各划分种子只用 train 重算排序，与全样本点估...
   G2   探索 seed_train_vs_full_sample         seed20261022 top10_overlap    8.0           65.0 各划分种子只用 train 重算排序，与全样本点估...
   G2   探索 seed_train_vs_full_sample         seed20261023 top10_overlap    8.0           60.0 各划分种子只用 train 重算排序，与全样本点估...
   G2   探索 seed_train_vs_full_sample         seed20261024 top10_overlap    9.0           54.0 各划分种子只用 train 重算排序，与全样本点估...
   G2   探索             seed_pairwise 20261021_vs_20261022 top10_overlap    8.0           58.0                jaccard=0.667
   G2   探索             seed_pairwise 20261021_vs_20261023 top10_overlap    6.0           58.0                jaccard=0.429
```

## d

### `d/d_conditional_rank_shift.csv`  (7220 行 × 11 列)

列：item_j, value, n_sub, skipped, item_k, sub_auc, global_auc, global_rank, sub_rank, rank_shift, split

```
item_j  value  n_sub  skipped item_k  sub_auc  global_auc  global_rank  sub_rank  rank_shift split
   S46      0   5942        0     S1 0.637810    0.673947         53.0      43.0        10.0 train
   S46      0   5942        0     S2 0.749113    0.780892         14.0       6.0         8.0 train
   S46      0   5942        0     S3 0.775529    0.798371          9.0       2.0         7.0 train
   S46      0   5942        0     S4 0.567664    0.604315         88.0      82.0         6.0 train
   S46      0   5942        0     S5 0.631896    0.665900         58.0      44.0        14.0 train
   S46      0   5942        0     S6 0.665410    0.696618         43.0      31.0        12.0 train
```

### `d/d_item_value.csv`  (90 行 × 8 列)

列：item, factor, auc_train_raw, auc_val_cf, auc_val_cf_by_seed_min, auc_val_cf_by_seed_max, rank_train, rank_val

```
item    factor  auc_train_raw  auc_val_cf  auc_val_cf_by_seed_min  auc_val_cf_by_seed_max  rank_train  rank_val
 S46 obsessive       0.833510    0.831579                0.809384                0.831579           1         1
 S55 obsessive       0.830880    0.813745                0.804129                0.818427           2         3
 S28 obsessive       0.830533    0.814595                0.814595                0.830252           3         2
 S11 Hostility       0.815247    0.794230                0.783960                0.800284           4         7
 S57   anxiety       0.813393    0.795201                0.777759                0.797898           5         6
  S9 obsessive       0.809271    0.763911                0.758066                0.763911           6        15
```

### `d/d_mi_diff.csv`  (20025 行 × 14 列)

列：group, n_group, item_j, item_k, mi_global, mi_group, diff, diff_lo, diff_hi, p_boot, q_bh, booted, selection, abs_diff

```
group  n_group item_j item_k  mi_global  mi_group      diff   diff_lo   diff_hi   p_boot     q_bh  booted                    selection  abs_diff
   G0     8069    S30    S31   0.254570  0.036510 -0.218060 -0.230163 -0.206246 0.001996 0.001996       1 top_abs_diff_G0+top_abs_d...  0.218060
   G0     8069    S54    S79   0.253943  0.047587 -0.206356 -0.219521 -0.193938 0.001996 0.001996       1 top_abs_diff_G0+top_globa...  0.206356
   G0     8069    S36    S37   0.201849  0.026480 -0.175369 -0.186694 -0.164551 0.001996 0.001996       1 top_abs_diff_G0+top_globa...  0.175369
   G0     8069    S29    S30   0.237278  0.063225 -0.174054 -0.186478 -0.161298 0.001996 0.001996       1 top_abs_diff_G0+top_abs_d...  0.174054
   G0     8069    S28    S71   0.198953  0.026235 -0.172718 -0.182494 -0.162007 0.001996 0.001996       1 top_abs_diff_G0+top_abs_d...  0.172718
   G0     8069    S71    S79   0.188635  0.018766 -0.169869 -0.180357 -0.160158 0.001996 0.001996       1 top_abs_diff_G0+top_globa...  0.169869
```

### `d/d_pair_mi.csv`  (90 行 × 91 列)

列：item, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15, S16, S17, S18, S19, S20, S21, S22, S23, S24, S25, S26, S27, S28, S29, S30, S31, S32, S33, S34, S35, S36, S37, S38, S39, S40, S41, S42, S43, S44, S45, S46, S47, S48, S49, S50, S51, S52, S53, S54, S55, S56, S57, S58, S59, S60, S61, S62, S63, S64, S65, S66, S67, S68, S69, S70, S71, S72, S73, S74, S75, S76, S77, S78, S79, S80, S81, S82, S83, S84, S85, S86, S87, S88, S89, S90

```
item       S1       S2       S3       S4       S5       S6       S7       S8       S9      S10      S11      S12      S13      S14      S15      S16      S17      S18      S19      S20      S21      S22      S23      S24      S25      S26      S27      S28      S29      S30      S31      S32      S33      S34      S35      S36      S37      S38      S39      S40      S41      S42      S43      S44      S45      S46      S47      S48      S49      S50      S51      S52      S53      S54      S55      S56      S57      S58      S59      S60      S61      S62      S63      S64      S65      S66      S67      S68      S69      S70      S71      S72      S73      S74      S75      S76      S77      S78      S79      S80      S81      S82      S83      S84      S85      S86      S87      S88      S89      S90
  S1 0.000000 0.098531 0.064827 0.098724 0.032903 0.034041 0.034922 0.030462 0.055179 0.038553 0.064974 0.071564 0.030262 0.070022 0.031894 0.038002 0.049693 0.043648 0.051135 0.050981 0.015206 0.036994 0.050481 0.039963 0.028796 0.046723 0.063285 0.044743 0.041885 0.058913 0.052582 0.046118 0.057197 0.048095 0.022090 0.043238 0.041542 0.024000 0.057374 0.071991 0.033056 0.056328 0.040146 0.048647 0.022529 0.037354 0.021998 0.046254 0.054386 0.040676 0.047904 0.051639 0.051632 0.038954 0.041536 0.063960 0.053649 0.058838 0.038746 0.023990 0.035612 0.042719 0.030097 0.028290 0.026340 0.045054 0.039849 0.035951 0.042361 0.028369 0.042965 0.042350 0.030219 0.026501 0.029503 0.031090 0.037383 0.050966 0.038592 0.045500 0.024612 0.029897 0.027062 0.020502 0.026894 0.019575 0.059946 0.031246 0.031955 0.039850
  S2 0.098531 0.000000 0.193479 0.051683 0.050789 0.077602 0.072200 0.072725 0.100412 0.086623 0.164344 0.066217 0.040212 0.129629 0.056912 0.048338 0.058797 0.107453 0.065377 0.077059 0.046270 0.062347 0.108335 0.070642 0.037459 0.132303 0.044614 0.135372 0.113542 0.164673 0.189765 0.092898 0.108534 0.127014 0.037017 0.097478 0.095334 0.058927 0.084628 0.073061 0.119368 0.055633 0.073111 0.072102 0.070553 0.096803 0.033205 0.055623 0.057976 0.103052 0.100455 0.052950 0.056266 0.112860 0.123317 0.091680 0.142429 0.074441 0.085807 0.035077 0.097942 0.094340 0.060064 0.035502 0.048756 0.071127 0.065823 0.088209 0.123681 0.059380 0.110822 0.091230 0.053480 0.051786 0.048410 0.069098 0.096163 0.115494 0.106802 0.098169 0.029645 0.037049 0.046649 0.047978 0.063896 0.066244 0.094370 0.077516 0.062443 0.079249
  S3 0.064827 0.193479 0.000000 0.040660 0.049971 0.070641 0.067693 0.077199 0.103153 0.086118 0.135733 0.048889 0.034661 0.116844 0.053131 0.055097 0.049314 0.090711 0.051541 0.057875 0.050501 0.058621 0.087002 0.067374 0.032027 0.121744 0.037560 0.120407 0.095675 0.127522 0.146749 0.086688 0.084160 0.114551 0.039231 0.094775 0.083688 0.052312 0.070734 0.050575 0.114456 0.050327 0.065168 0.066990 0.064113 0.099869 0.029679 0.043003 0.050197 0.096781 0.094467 0.043683 0.053234 0.101522 0.134370 0.088295 0.120045 0.062885 0.092221 0.040567 0.094570 0.136750 0.064395 0.032586 0.046858 0.061890 0.064719 0.117388 0.091342 0.054165 0.093675 0.071014 0.046981 0.049961 0.039891 0.062635 0.081368 0.082922 0.097513 0.098698 0.028660 0.033370 0.041215 0.064206 0.071106 0.070476 0.083414 0.069214 0.065050 0.084984
  S4 0.098724 0.051683 0.040660 0.000000 0.024347 0.031944 0.033163 0.021275 0.036083 0.021257 0.039556 0.062396 0.028687 0.047249 0.036856 0.036812 0.052261 0.036366 0.042927 0.041790 0.013364 0.035059 0.048163 0.037710 0.026107 0.032929 0.044631 0.030145 0.029847 0.047277 0.037429 0.034390 0.052578 0.035507 0.020963 0.032637 0.037542 0.019943 0.055798 0.060312 0.021768 0.040933 0.037192 0.040658 0.013061 0.022383 0.023526 0.056108 0.054163 0.032674 0.038097 0.061768 0.049864 0.029307 0.029775 0.054062 0.036158 0.058595 0.032411 0.019488 0.023904 0.032702 0.028383 0.027379 0.026182 0.033015 0.036425 0.030236 0.038379 0.024381 0.032434 0.048217 0.025682 0.030022 0.031705 0.028333 0.027380 0.049909 0.031243 0.038388 0.034217 0.032207 0.028235 0.015604 0.022031 0.011409 0.048928 0.024244 0.031491 0.033928
  S5 0.032903 0.050789 0.049971 0.024347 0.000000 0.042713 0.034354 0.034424 0.057788 0.036823 0.052189 0.026856 0.025935 0.057174 0.037453 0.025582 0.024703 0.057411 0.032556 0.037598 0.029875 0.031954 0.037458 0.028634 0.023658 0.044104 0.027552 0.044781 0.044985 0.047012 0.045855 0.071195 0.039057 0.044986 0.021362 0.039652 0.034222 0.025265 0.032566 0.031006 0.039641 0.025757 0.029048 0.029224 0.023233 0.035841 0.021868 0.024344 0.026793 0.043659 0.049935 0.025679 0.024126 0.048107 0.035549 0.040145 0.037030 0.032368 0.039497 0.023563 0.039929 0.038832 0.025172 0.020593 0.022909 0.028431 0.028817 0.041616 0.039120 0.031977 0.039971 0.031241 0.025202 0.019107 0.022134 0.028286 0.043434 0.033908 0.044322 0.041913 0.016039 0.023594 0.024338 0.016745 0.028079 0.024344 0.031876 0.049375 0.030999 0.039697
  S6 0.034041 0.077602 0.070641 0.031944 0.042713 0.000000 0.069458 0.160041 0.058418 0.064527 0.108535 0.037622 0.028255 0.062345 0.034817 0.034043 0.032501 0.076096 0.032277 0.042255 0.034485 0.051701 0.051192 0.070523 0.030000 0.078417 0.029078 0.068268 0.058214 0.077465 0.077253 0.060705 0.059526 0.066992 0.042091 0.085960 0.081715 0.033594 0.041475 0.039608 0.066230 0.033958 0.058455 0.041124 0.030657 0.048511 0.026367 0.035166 0.034968 0.051714 0.051880 0.032803 0.035528 0.063254 0.058221 0.052587 0.063637 0.044817 0.047237 0.031381 0.064784 0.057770 0.059629 0.031606 0.037115 0.038330 0.052782 0.058547 0.077467 0.035897 0.061617 0.048767 0.038905 0.070592 0.032573 0.063622 0.057614 0.054366 0.057955 0.054549 0.032042 0.029502 0.049555 0.041466 0.041488 0.037944 0.049765 0.052996 0.043419 0.048930
```

### `d/d_pair_mi_by_group.csv`  (20025 行 × 5 列)

列：group, n_group, item_j, item_k, mi_group

```
group  n_group item_j item_k  mi_group
   G0     8069     S1     S2  0.037020
   G0     8069     S1     S3  0.019145
   G0     8069     S1     S4  0.035407
   G0     8069     S1     S5  0.010683
   G0     8069     S1     S6  0.008182
   G0     8069     S1     S7  0.005190
```

### `d/d_pair_mi_top_edges.csv`  (200 行 × 7 列)

列：rank_global, item_j_id, item_k_id, factor_j, factor_k, mi_global, mi_train

```
 rank_global item_j_id item_k_id   factor_j     factor_k  mi_global  mi_train
           1       S30       S31 depression   depression   0.254570  0.261096
           2       S54       S79 depression   depression   0.253943  0.261469
           3       S29       S30 depression   depression   0.237278  0.243806
           4       S29       S77 depression    Psychotic   0.212210  0.216523
           5       S28       S31  obsessive   depression   0.211503  0.215684
           6       S28       S41  obsessive relationship   0.207571  0.217936
```

### `d/d_pair_mi_train.csv`  (90 行 × 91 列)

列：item, S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15, S16, S17, S18, S19, S20, S21, S22, S23, S24, S25, S26, S27, S28, S29, S30, S31, S32, S33, S34, S35, S36, S37, S38, S39, S40, S41, S42, S43, S44, S45, S46, S47, S48, S49, S50, S51, S52, S53, S54, S55, S56, S57, S58, S59, S60, S61, S62, S63, S64, S65, S66, S67, S68, S69, S70, S71, S72, S73, S74, S75, S76, S77, S78, S79, S80, S81, S82, S83, S84, S85, S86, S87, S88, S89, S90

```
item       S1       S2       S3       S4       S5       S6       S7       S8       S9      S10      S11      S12      S13      S14      S15      S16      S17      S18      S19      S20      S21      S22      S23      S24      S25      S26      S27      S28      S29      S30      S31      S32      S33      S34      S35      S36      S37      S38      S39      S40      S41      S42      S43      S44      S45      S46      S47      S48      S49      S50      S51      S52      S53      S54      S55      S56      S57      S58      S59      S60      S61      S62      S63      S64      S65      S66      S67      S68      S69      S70      S71      S72      S73      S74      S75      S76      S77      S78      S79      S80      S81      S82      S83      S84      S85      S86      S87      S88      S89      S90
  S1 0.000000 0.104038 0.071575 0.103858 0.035725 0.039342 0.039064 0.038569 0.062893 0.045314 0.072726 0.075618 0.032543 0.072477 0.033861 0.040687 0.052128 0.047292 0.052830 0.054878 0.018508 0.039963 0.052870 0.044615 0.031066 0.049746 0.067620 0.051417 0.045610 0.060449 0.056002 0.049526 0.058519 0.050352 0.025186 0.048897 0.045515 0.028065 0.060276 0.076924 0.037374 0.059963 0.044466 0.053899 0.027081 0.042392 0.026014 0.051254 0.059235 0.044526 0.050754 0.055386 0.056620 0.045189 0.046824 0.067546 0.059099 0.062353 0.041243 0.027231 0.039069 0.045037 0.032156 0.031507 0.028427 0.049018 0.041329 0.038731 0.046364 0.033585 0.048110 0.043258 0.033217 0.030488 0.029908 0.035554 0.039269 0.053543 0.044027 0.046569 0.025771 0.032175 0.028927 0.022164 0.030056 0.023947 0.064451 0.033951 0.034887 0.041857
  S2 0.104038 0.000000 0.202128 0.053057 0.054340 0.084350 0.076176 0.081380 0.113265 0.100041 0.176371 0.070318 0.044471 0.134475 0.060384 0.050920 0.061847 0.108145 0.069322 0.081183 0.051549 0.065478 0.112907 0.076589 0.037918 0.135718 0.046293 0.145213 0.119153 0.168051 0.194517 0.095831 0.109723 0.129969 0.037244 0.096869 0.095988 0.064352 0.083661 0.075529 0.124000 0.062071 0.076580 0.077101 0.080572 0.100997 0.034889 0.058785 0.060458 0.105106 0.104739 0.054778 0.058580 0.117621 0.128709 0.094730 0.147891 0.076257 0.092259 0.039956 0.100655 0.095717 0.063206 0.038819 0.051206 0.072181 0.068356 0.089281 0.128517 0.063065 0.114757 0.090796 0.055564 0.057934 0.048316 0.074316 0.099482 0.114187 0.115135 0.104154 0.032750 0.041734 0.047945 0.051346 0.066941 0.074924 0.097057 0.081349 0.063913 0.085184
  S3 0.071575 0.202128 0.000000 0.041698 0.055736 0.080124 0.071342 0.091538 0.113416 0.096270 0.145669 0.050489 0.039123 0.125254 0.054283 0.058322 0.052880 0.096913 0.055741 0.063224 0.058779 0.061329 0.092398 0.073520 0.037334 0.124979 0.039451 0.126298 0.102909 0.132871 0.157054 0.092934 0.086339 0.120504 0.043046 0.098955 0.086686 0.059872 0.075777 0.055243 0.116896 0.055660 0.069479 0.069100 0.073464 0.107776 0.032891 0.048610 0.054493 0.104969 0.100437 0.046690 0.059119 0.105023 0.141607 0.094830 0.131618 0.067043 0.099868 0.048727 0.104086 0.139520 0.069188 0.036797 0.050844 0.066070 0.068531 0.123179 0.100409 0.060675 0.101014 0.073084 0.050289 0.057842 0.043308 0.069401 0.089662 0.085476 0.109149 0.105414 0.031242 0.037627 0.044190 0.068315 0.077959 0.081827 0.089490 0.077442 0.068770 0.093734
  S4 0.103858 0.053057 0.041698 0.000000 0.024317 0.033175 0.033580 0.022539 0.039271 0.024148 0.041382 0.062549 0.030279 0.048923 0.036843 0.040045 0.055145 0.038269 0.045249 0.043653 0.015982 0.037656 0.050238 0.040559 0.027957 0.035722 0.043282 0.033299 0.033607 0.048227 0.040751 0.034922 0.053279 0.036805 0.020763 0.035243 0.037250 0.022128 0.058136 0.064786 0.025101 0.043337 0.039669 0.043954 0.015576 0.022642 0.025874 0.057244 0.056971 0.035898 0.040296 0.062786 0.052149 0.032561 0.031563 0.052846 0.038196 0.060264 0.033372 0.022397 0.026559 0.033248 0.029419 0.030792 0.028292 0.035485 0.036789 0.030991 0.040350 0.027015 0.034519 0.050594 0.029035 0.033075 0.031908 0.031410 0.029227 0.052562 0.034076 0.039023 0.036513 0.033633 0.028295 0.017053 0.024260 0.013384 0.050490 0.025810 0.034044 0.034250
  S5 0.035725 0.054340 0.055736 0.024317 0.000000 0.047063 0.037513 0.037369 0.063606 0.042105 0.059093 0.026881 0.026585 0.057801 0.036087 0.027736 0.026283 0.058145 0.035246 0.040665 0.032196 0.032966 0.038082 0.030322 0.023286 0.045889 0.030119 0.046151 0.046533 0.049380 0.046451 0.070093 0.040211 0.045316 0.025024 0.039859 0.035314 0.027521 0.031785 0.032621 0.043905 0.028867 0.030221 0.031467 0.029441 0.038956 0.023755 0.025357 0.029118 0.044888 0.053353 0.026386 0.025416 0.049887 0.038781 0.041497 0.039707 0.032866 0.039429 0.028242 0.040532 0.041023 0.026757 0.023279 0.025879 0.031372 0.030433 0.044332 0.038848 0.035711 0.041703 0.031659 0.026543 0.021075 0.023552 0.029228 0.042894 0.035477 0.046975 0.041150 0.018030 0.024727 0.024168 0.018241 0.029819 0.029192 0.033659 0.052085 0.031387 0.039050
  S6 0.039342 0.084350 0.080124 0.033175 0.047063 0.000000 0.074244 0.167383 0.064087 0.072653 0.117309 0.038851 0.032094 0.068127 0.035245 0.037098 0.035936 0.077877 0.035905 0.048436 0.042291 0.055571 0.054148 0.073554 0.033515 0.085125 0.030473 0.073230 0.062946 0.081844 0.082167 0.062608 0.059800 0.073501 0.044657 0.088364 0.085193 0.036788 0.043841 0.044731 0.071685 0.040009 0.063022 0.047976 0.038243 0.053309 0.030593 0.039751 0.039964 0.058615 0.058545 0.034916 0.039418 0.071853 0.066917 0.060624 0.071387 0.048117 0.052511 0.037764 0.073642 0.063645 0.064770 0.036003 0.041243 0.044255 0.055956 0.062772 0.083637 0.039216 0.065216 0.052522 0.040973 0.077761 0.035609 0.066225 0.062559 0.056267 0.066309 0.057748 0.035537 0.032866 0.052557 0.045096 0.048233 0.044913 0.052979 0.057869 0.046957 0.053093
```

### `d/d_pair_partner_scan.csv`  (1780 行 × 8 列)

列：item_j, item_k, cv_auc_single_j, cv_auc_pair, marginal, mi_train, in_candidate_pool, rank_within_j

```
item_j item_k  cv_auc_single_j  cv_auc_pair  marginal  mi_train  in_candidate_pool  rank_within_j
    S2     S1         0.777319     0.802561  0.025242  0.104038                  0             80
    S2     S3         0.777319     0.844108  0.066789  0.202128                  1             23
    S2     S4         0.777319     0.792563  0.015244  0.053057                  0             89
    S2     S5         0.777319     0.812056  0.034737  0.054340                  0             62
    S2     S6         0.777319     0.818532  0.041213  0.084350                  0             50
    S2     S7         0.777319     0.805638  0.028319  0.076176                  0             77
```

### `d/d_pair_synergy.csv`  (216 行 × 52 列)

列：item_j, item_k, pool, factor_j, factor_k, n_val, auc_j, auc_k, auc_max_single, auc_joint, delta_auc, delta_lo, delta_hi, delta_p_boot, delta_auc_inter, delta_seed_min, delta_seed_max, delta_seed_mean, delta_seeds_positive, boot_reps, delta_20261021, delta_20261022, delta_20261023, delta_20261024, auc_j_recfold, auc_k_recfold, auc_max_single_recfold, auc_joint_recfold, delta_auc_recfold, delta_lo_recfold, delta_hi_recfold, delta_p_boot_recfold, delta_auc_inter_recfold, delta_seed_min_recfold, delta_seed_max_recfold, delta_seed_mean_recfold, delta_seeds_positive_recfold, boot_reps_recfold, delta_20261021_recfold, delta_20261022_recfold, delta_20261023_recfold, delta_20261024_recfold, synergy, synergy_null_mean, synergy_null_p95, synergy_excess, synergy_perm_p, mi_global, mi_group_max, fdr_q_delta, fdr_q_synergy, rank_delta

```
item_j item_k           pool   factor_j   factor_k  n_val    auc_j    auc_k  auc_max_single  auc_joint  delta_auc  delta_lo  delta_hi  delta_p_boot  delta_auc_inter  delta_seed_min  delta_seed_max  delta_seed_mean  delta_seeds_positive  boot_reps  delta_20261021  delta_20261022  delta_20261023  delta_20261024  auc_j_recfold  auc_k_recfold  auc_max_single_recfold  auc_joint_recfold  delta_auc_recfold  delta_lo_recfold  delta_hi_recfold  delta_p_boot_recfold  delta_auc_inter_recfold  delta_seed_min_recfold  delta_seed_max_recfold  delta_seed_mean_recfold  delta_seeds_positive_recfold  boot_reps_recfold  delta_20261021_recfold  delta_20261022_recfold  delta_20261023_recfold  delta_20261024_recfold   synergy  synergy_null_mean  synergy_null_p95  synergy_excess  synergy_perm_p  mi_global  mi_group_max  fdr_q_delta  fdr_q_synergy  rank_delta
   S45    S79 random_control  obsessive depression   2156 0.739404 0.737204        0.739404   0.844887   0.105483  0.088766  0.120751      0.001996         0.103921        0.100861        0.105483         0.102977                     4        500        0.105483        0.103061        0.100861        0.102505       0.739404       0.737204                0.739404           0.844895           0.105491          0.088768          0.120769              0.001996                 0.103921                0.100861                0.105491                 0.102973                            4                 500                0.105491                0.103047                0.100861                0.102494 -0.042737           0.000806          0.001368       -0.043543             1.0   0.047481      0.033934     0.001996            1.0           1
   S30    S45      candidate depression  obsessive   2156 0.775421 0.739404        0.775421   0.867185   0.091764  0.078888  0.106316      0.001996         0.091665        0.091764        0.095660         0.093671                     4        500        0.091764        0.094744        0.092516        0.095660       0.775421       0.739404                0.775421           0.867198           0.091776          0.078918          0.106321              0.001996                 0.091665                0.091776                0.095653                 0.093671                            4                 500                0.091776                0.094744                0.092510                0.095653 -0.051751           0.000802          0.001329       -0.052553             1.0   0.057154      0.038898     0.001996            1.0           2
   S26    S45      candidate depression  obsessive   2156 0.759525 0.739404        0.759525   0.850635   0.091111  0.077321  0.104378      0.001996         0.090876        0.080778        0.094839         0.090125                     4        500        0.091111        0.093772        0.080778        0.094839       0.759525       0.739404                0.759525           0.850637           0.091112          0.077362          0.104383              0.001996                 0.090876                0.080778                0.094839                 0.090125                            4                 500                0.091112                0.093770                0.080778                0.094839 -0.058021           0.000788          0.001313       -0.058808             1.0   0.065363      0.035514     0.001996            1.0           3
    S9    S26      candidate  obsessive depression   2156 0.763911 0.759525        0.763911   0.852437   0.088526  0.074956  0.101870      0.001996         0.088767        0.078077        0.088526         0.083646                     4        500        0.088526        0.083971        0.084007        0.078077       0.763911       0.759525                0.763911           0.852437           0.088526          0.074956          0.101870              0.001996                 0.088640                0.078099                0.088526                 0.083627                            4                 500                0.088526                0.083971                0.083913                0.078099 -0.071600           0.000812          0.001356       -0.072413             1.0   0.088624      0.047790     0.001996            1.0           4
   S45    S51      candidate  obsessive  obsessive   2156 0.739404 0.771010        0.771010   0.858652   0.087642  0.073118  0.100352      0.001996         0.087396        0.087642        0.102397         0.095293                     4        500        0.087642        0.090541        0.100590        0.102397       0.739404       0.771010                0.771010           0.858620           0.087610          0.073094          0.100306              0.001996                 0.087361                0.087610                0.102397                 0.095325                            4                 500                0.087610                0.090541                0.100753                0.102397 -0.042822           0.000821          0.001322       -0.043642             1.0   0.056764      0.043264     0.001996            1.0           5
   S10    S26      candidate  obsessive depression   2156 0.742817 0.759525        0.759525   0.846151   0.086626  0.072844  0.100775      0.001996         0.086412        0.082383        0.089380         0.086485                     4        500        0.086626        0.087550        0.082383        0.089380       0.742817       0.759525                0.759525           0.846151           0.086626          0.072844          0.100775              0.001996                 0.086412                0.082383                0.089367                 0.086482                            4                 500                0.086626                0.087550                0.082383                0.089367 -0.066582           0.000815          0.001346       -0.067397             1.0   0.083574      0.047007     0.001996            1.0           6
```

### `d/d_redundancy.csv`  (510 行 × 16 列)

列：item_j, item_k, factor_j, factor_k, mi_global, rho_resp, rho_profile, rho_resp_rel, marginal_given_j, rank_within_j, redundant_literal, redundant_operational, cluster_id_operational, rep_item, rank_train_j, rank_train_k

```
item_j item_k   factor_j     factor_k  mi_global  rho_resp  rho_profile  rho_resp_rel  marginal_given_j  rank_within_j  redundant_literal  redundant_operational  cluster_id_operational rep_item  rank_train_j  rank_train_k
   S30    S31 depression   depression   0.254570  0.614316          1.0      0.957649          0.067679           22.0                  0                      1                       1      S31            19            10
   S54    S79 depression   depression   0.253943  0.641484          1.0      1.000000          0.041022           58.0                  0                      1                       2      S54            16            22
   S29    S30 depression   depression   0.237278  0.595428          1.0      0.928204               NaN            NaN                  0                      1                       1      S31            24            19
   S29    S77 depression    Psychotic   0.212210  0.589454          1.0      0.918892               NaN            NaN                  0                      1                       1      S31            24            32
   S28    S31  obsessive   depression   0.211503  0.573635          0.9      0.894231          0.048189           18.0                  0                      0                      -1      NaN             3            10
   S28    S41  obsessive relationship   0.207571  0.569243          0.9      0.887384          0.051530           16.0                  0                      0                      -1      NaN             3             7
```

### `d/d_redundancy_clusters.csv`  (10 行 × 13 列)

列：rule, cluster_id, cluster_size, members, rep_item, rep_auc_train, mean_mi, max_mi, mean_rho_resp, panel_auc_rep_only, panel_auc_all_members, redundancy_loss, members_rank_train

```
       rule  cluster_id  cluster_size                      members rep_item  rep_auc_train  mean_mi   max_mi  mean_rho_resp  panel_auc_rep_only  panel_auc_all_members  redundancy_loss           members_rank_train
operational           0             4              S23;S33;S72;S78      S33       0.683730 0.147091 0.174759       0.568480            0.947220               0.950061         0.002841                  57;48;70;54
operational           1             4              S29;S30;S31;S77      S31       0.797339 0.188463 0.254570       0.544997            0.949222               0.953738         0.004517                  24;19;10;32
operational           2             3                  S54;S71;S79      S54       0.778276 0.207413 0.253943       0.590951            0.946858               0.947121         0.000263                     16;23;22
operational           3             2                      S36;S37      S36       0.744487 0.201849 0.201849       0.603481            0.950691               0.952704         0.002012                        27;35
operational           4             2                      S63;S67      S63       0.656919 0.154495 0.154495       0.579556            0.946250               0.948768         0.002518                        65;73
    mi_only           0            35 S2;S3;S9;S10;S11;S14;S23;...      S46       0.833510 0.105896 0.254570       0.417391            0.831579                    NaN              NaN 14;9;6;13;4;12;57;59;20;3...
```

### `d/d_representative_cases.csv`  (5 行 × 21 列)

列：case_id, case_type, item_j, item_k, mi_global, rho_resp, auc_j, auc_k, delta_auc, delta_lo, delta_hi, delta_seeds_positive, synergy, synergy_excess, synergy_perm_p, marginal_given_j, rank_within_j, seeds_in_top10, redundancy_loss, stability, note

```
 case_id         case_type item_j item_k  mi_global  rho_resp    auc_j    auc_k  delta_auc  delta_lo  delta_hi  delta_seeds_positive   synergy  synergy_excess  synergy_perm_p  marginal_given_j  rank_within_j  seeds_in_top10  redundancy_loss    stability                         note
       1         冗余（MI 最高）    S30    S31   0.254570  0.614316 0.775421 0.800445   0.042362  0.032334  0.052750                     4 -0.125414       -0.126251             1.0               NaN            NaN             NaN              NaN           稳定 本数据 MI 最高的题对；字面冗余规则不可达，只能...
       2            组合增量最大    S30    S45   0.057154  0.299142 0.775421 0.739404   0.091776  0.078918  0.106321                     4 -0.051751       -0.052553             1.0               NaN            NaN             NaN              NaN           稳定 ΔAUC 最大，但信息论协同为负：两题互补来自“两...
       3 高 MI 低增量（次可加+低增量）    S29    S30   0.237278  0.595428 0.720900 0.775421   0.029528  0.019595  0.039063                     4 -0.102171       -0.102982             1.0               NaN            NaN             NaN              NaN           稳定 MI 高但联合增量最小：典型“信息重叠替代不了额外...
       4         价值一般但改变排序    S11    S88   0.073434  0.350511      NaN      NaN        NaN       NaN       NaN                     4       NaN             NaN             NaN          0.045777           33.0             4.0              NaN   稳定（4/4 种子） 全局 train AUC 排名 38，但在 1 个...
       5     序贯不增益（层 3 代表）    S46    S28        NaN       NaN      NaN      NaN  -0.001809 -0.010734  0.007792                     0       NaN             NaN             NaN               NaN            NaN             NaN              NaN 稳定（4/4 种子为负） 固定第二题 S28，按答案换题后 val AUC ...
```

### `d/d_sequential_gain.csv`  (4 行 × 21 列)

列：seed, j1, k_fixed, auc_fixed, auc_dynamic, auc_oracle, net_gain, gain_lo, gain_hi, gain_p, oracle_gain, random_mean_gain, random_p95_gain, n_random_ge_dynamic, k_dyn_by_value, k_oracle_by_value, n_val, n_boot, switched_values, best_fixed_choice_auc_val, best_fixed_choice_item

```
    seed  j1 k_fixed  auc_fixed  auc_dynamic  auc_oracle  net_gain   gain_lo  gain_hi  gain_p  oracle_gain  random_mean_gain  random_p95_gain  n_random_ge_dynamic               k_dyn_by_value            k_oracle_by_value  n_val  n_boot  switched_values  best_fixed_choice_auc_val best_fixed_choice_item
20261021 S46     S28   0.896620     0.894811    0.901590 -0.001809 -0.010734 0.007792   0.758     0.004971         -0.010135        -0.000983                   34 v0->S9;v1->S28;v2->S28;v3... v0->S3;v1->S28;v2->S31;v3...   2156    1000                2                   0.900692                    S31
20261022 S46     S28   0.886657     0.882426    0.888039 -0.004231 -0.012882 0.004205   0.320     0.001382         -0.018408        -0.008101                    2 v0->S9;v1->S28;v2->S28;v3... v0->S28;v1->S28;v2->S55;v...   2156    1000                2                   0.886657                    S28
20261023 S46     S28   0.890160     0.889000    0.891946 -0.001160 -0.010844 0.008661   0.818     0.001786         -0.015653        -0.004720                    7 v0->S9;v1->S28;v2->S28;v3... v0->S3;v1->S28;v2->S28;v3...   2156    1000                1                   0.891009                    S26
20261024 S46     S28   0.895399     0.891607    0.899966 -0.003792 -0.012196 0.005635   0.456     0.004567         -0.021232        -0.008607                    8 v0->S3;v1->S28;v2->S28;v3... v0->S55;v1->S55;v2->S28;v...   2156    1000                1                   0.895399                    S28
```

### `d/d_value_changers.csv`  (90 行 × 11 列)

列：item_k, global_rank, n_cond_top10, n_cond_top5, best_sub_rank, best_sub_auc, n_cond, promotion, seeds_in_top10, seeds_global_rank_gt20, is_value_changer

```
item_k  global_rank  n_cond_top10  n_cond_top5  best_sub_rank  best_sub_auc  n_cond  promotion  seeds_in_top10  seeds_global_rank_gt20  is_value_changer
   S88         38.0             1            0            8.0      0.864312      50       30.0               4                       4                 1
   S18         28.0             1            1            4.0      0.901478      50       24.0               4                       4                 1
   S36         27.0             3            1            4.0      0.888476      50       23.0               4                       4                 1
   S71         23.0            12            2            2.0      0.903346      50       21.0               4                       4                 1
   S68         29.0             1            0           10.0      0.895911      50       19.0               4                       4                 1
   S29         24.0             2            0            7.0      0.878272      50       17.0               4                       4                 1
```

## e

### `e/e_group_pair_within_decile.csv`  (429 行 × 10 列)

列：order, control, budget, stratum, pair, n_a, n_b, auc, lo, hi

```
 order control  budget     stratum     pair  n_a  n_b      auc  lo  hi
random   p_pos       5          D6 G2_vs_G3   10  105 0.953333 NaN NaN
random   p_pos       5 pooled_high G2_vs_G3   15  354 0.969868 NaN NaN
random   p_pos       5          D6 G2_vs_G5   10    9 0.955556 NaN NaN
random   p_pos       5 pooled_high G2_vs_G5   15   58 0.994253 NaN NaN
random   p_pos       5          D6 G2_vs_G6   10   17 0.747059 NaN NaN
random   p_pos       5 pooled_high G2_vs_G6   15   75 0.624000 NaN NaN
```

### `e/e_group_performance.csv`  (228 行 × 11 列)

列：order, budget, model, n_val, group, metric, n_group_val, adequacy, value, lo, hi

```
 order  budget            model  n_val       group   metric  n_group_val    adequacy    value       lo       hi
random       5 logit_multiclass   2156          G2  ovr_auc           15 counts_only 0.952514 0.931037 0.971826
random       5 logit_multiclass   2156          G3  ovr_auc          439   inference 0.819483 0.798813 0.839742
random       5 logit_multiclass   2156          G5  ovr_auc           58 counts_only 0.901688 0.875952 0.924534
random       5 logit_multiclass   2156          G6  ovr_auc           75 counts_only 0.925395 0.907875 0.942429
random       5 logit_multiclass   2156          G7  ovr_auc          358   inference 0.982981 0.977475 0.987677
random       5 logit_multiclass   2156 __overall__ top1_all         2156   inference 0.335343 0.315387 0.354847
```

### `e/e_group_vs_positive.csv`  (212 行 × 25 列)

列：order, control, budget, stratum, n_pos, n_groups_present, groups_present, model_top1, decile_rule_top1, decile_only_optimum_val, decile_rule_expected_top1, increment_vs_rule, inc_vs_rule_lo, inc_vs_rule_hi, increment_vs_optimum, inc_vs_opt_lo, inc_vs_opt_hi, H_group_given_decile, baseline_decile_rule, model_macro_recall, baseline_macro_recall, macro_increment, macro_inc_lo, macro_inc_hi, n_boot

```
 order control  budget stratum  n_pos  n_groups_present groups_present  model_top1  decile_rule_top1  decile_only_optimum_val  decile_rule_expected_top1  increment_vs_rule  inc_vs_rule_lo  inc_vs_rule_hi  increment_vs_optimum  inc_vs_opt_lo  inc_vs_opt_hi  H_group_given_decile baseline_decile_rule  model_macro_recall  baseline_macro_recall  macro_increment  macro_inc_lo  macro_inc_hi  n_boot
random   p_pos       5      D2     15                 1             G3    1.000000          1.000000                 1.000000                   0.864198           0.000000        0.000000        0.000000              0.000000       0.000000       0.000000              0.575696               D2->G3            1.000000                   1.00         0.000000      0.000000      0.000000     500
random   p_pos       5      D3     20                 1             G3    0.950000          0.950000                 0.950000                   0.831776           0.000000        0.000000        0.000000              0.000000       0.000000       0.000000              0.671176               D3->G3            1.000000                   1.00         0.000000      0.000000      0.000000     500
random   p_pos       5      D4     47                 1             G3    0.978723          0.978723                 0.978723                   0.778210           0.000000        0.000000        0.000000              0.000000       0.000000       0.000000              0.800598               D4->G3            1.000000                   1.00         0.000000      0.000000      0.000000     500
random   p_pos       5      D5     92                 2          G3|G6    0.891304          0.902174                 0.902174                   0.667606          -0.010870       -0.032609        0.000000             -0.010870      -0.032609       0.000000              1.006013               D5->G3            0.493976                   0.50        -0.006024     -0.018875      0.000000     500
random   p_pos       5      D6    147                 5 G2|G3|G5|G6|G7    0.687075          0.714286                 0.714286                   0.560732          -0.027211       -0.074830        0.013605             -0.027211      -0.074830       0.013605              1.192461               D6->G3            0.318095                   0.20         0.118095      0.036535      0.188735     500
random   p_pos       5      D7    192                 4    G3|G5|G6|G7    0.536458          0.552083                 0.552083                   0.433987          -0.015625       -0.088542        0.054818             -0.015625      -0.088542       0.054818              1.201954               D7->G3            0.379275                   0.25         0.129275      0.084455      0.168924     500
```

### `e/e_next_item_gain.csv`  (6720 行 × 12 列)

列：stratum_type, stratum, budget, order, item, mean_exp_abs_dp, mean_exp_brier_drop, mean_exp_eig, rank_in_stratum, n_rows, eig_lo, eig_hi

```
stratum_type stratum  budget            order  item  mean_exp_abs_dp  mean_exp_brier_drop  mean_exp_eig  rank_in_stratum  n_rows  eig_lo  eig_hi
       group      G0       5 fixed_high_value     0         0.003570            -0.001113     -0.003100               76    1211     NaN     NaN
       group      G0       5 fixed_high_value     1         0.032896             0.003513      0.010988               19    1211     NaN     NaN
       group      G0       5 fixed_high_value     2         0.065018             0.005339      0.017669                8    1211     NaN     NaN
       group      G0       5 fixed_high_value     3         0.011682             0.000314      0.001116               62    1211     NaN     NaN
       group      G0       5 fixed_high_value     4         0.018170            -0.000986     -0.002448               73    1211     NaN     NaN
       group      G0       5 fixed_high_value     5         0.019852             0.002170      0.006617               36    1211     NaN     NaN
```

### `e/e_next_item_stratum_agreement.csv`  (360 行 × 7 列)

列：budget, stratum_type, stratum_a, stratum_b, spearman, kendall, top5_jaccard

```
 budget stratum_type stratum_a stratum_b  spearman  kendall  top5_jaccard
      5        group        G0        G2  0.622142 0.445938      0.666667
      5        group        G0        G3  0.356283 0.239776      0.666667
      5        group        G0        G5  0.266230 0.174790      0.111111
      5        group        G0        G6  0.181982 0.107563      0.666667
      5        group        G0        G7  0.152550 0.082913      0.250000
      5        group        G2        G3  0.836643 0.660504      1.000000
```

### `e/e_next_item_top1_switch.csv`  (12 行 × 8 列)

列：budget, stratum_type, n_strata, n_distinct_top1, switch_rate_vs_ref, ref_stratum, ref_top1_item, top1_by_stratum

```
 budget stratum_type  n_strata  n_distinct_top1  switch_rate_vs_ref ref_stratum  ref_top1_item              top1_by_stratum
      5        group         6                4            0.800000          G0             45 G0->S45；G2->S9；G3->S45；G5...
      5  risk_decile        10                4            0.777778          D5             45 D0->S56；D1->S56；D2->S56；D...
     10        group         6                4            1.000000          G0             56 G0->S56；G2->S10；G3->S38；G...
     10  risk_decile        10                5            0.888889          D5             45 D0->S56；D1->S56；D2->S56；D...
     15        group         6                4            1.000000          G0             56 G0->S56；G2->S38；G3->S38；G...
     15  risk_decile        10                5            0.888889          D5             45 D0->S56；D1->S56；D2->S56；D...
```

### `e/e_overall_performance.csv`  (38 行 × 25 列)

列：order, budget, model, n_repeats, train_mask, n_val, n_pos_val, auc_sd_across_repeats, n_boot, seed, auc, auc_lo, auc_hi, balanced_acc, balanced_acc_lo, balanced_acc_hi, brier, brier_lo, brier_hi, logloss, logloss_lo, logloss_hi, calib_slope, calib_slope_lo, calib_slope_hi

```
           order  budget model  n_repeats    train_mask  n_val  n_pos_val  auc_sd_across_repeats  n_boot     seed      auc   auc_lo   auc_hi  balanced_acc  balanced_acc_lo  balanced_acc_hi    brier  brier_lo  brier_hi  logloss  logloss_lo  logloss_hi  calib_slope  calib_slope_lo  calib_slope_hi
fixed_high_value       5   hgb          1 random-levels   2156        945                    0.0    1000 20261643 0.940974 0.931051 0.950491      0.868199         0.853744         0.882012 0.093230  0.084644  0.101457 0.304653    0.280352    0.328718     0.122984        0.119822        0.126523
fixed_high_value      10   hgb          1 random-levels   2156        945                    0.0    1000 20262148 0.964342 0.957088 0.971161      0.895697         0.882736         0.908830 0.072538  0.064841  0.080192 0.237150    0.215310    0.259806     0.102983        0.100555        0.105559
fixed_high_value      15   hgb          1 random-levels   2156        945                    0.0    1000 20262653 0.969709 0.963602 0.975496      0.908628         0.896511         0.920842 0.066883  0.059895  0.074408 0.219283    0.198330    0.241437     0.093195        0.091093        0.095275
fixed_high_value      20   hgb          1 random-levels   2156        945                    0.0    1000 20263158 0.979002 0.973959 0.983456      0.921210         0.909618         0.931733 0.056659  0.050404  0.063213 0.185946    0.167929    0.205448     0.088097        0.086189        0.089921
fixed_high_value      30   hgb          1 random-levels   2156        945                    0.0    1000 20264168 0.984618 0.980314 0.988413      0.934462         0.923288         0.944552 0.047630  0.042015  0.053636 0.158733    0.142663    0.176421     0.082739        0.081182        0.084381
fixed_high_value      40   hgb          1 random-levels   2156        945                    0.0    1000 20265178 0.986399 0.982651 0.989735      0.938976         0.927425         0.949123 0.043659  0.038214  0.049378 0.146674    0.130492    0.164930     0.076532        0.075091        0.078058
```

## x

### `x/audit_checks_part1.csv`  (56 行 × 8 列)

列：check_id, category, expectation, measured, verdict, severity, evidence, note

```
check_id category                  expectation                     measured verdict severity                     evidence note
     D01     数据指纹  SHA256 == 0889d014bc969eb8…                           一致     可采信        - E:\lzq的文件\大学\03_竞赛与项目\心理组...  NaN
     D02     数据规模  行数 14371、90 题列齐全、0–4 整数、无缺失 rows=14371, cols=122, 缺题列...     可采信        - E:\lzq的文件\大学\03_竞赛与项目\心理组...  NaN
     L01     口径复核 G0..G7 计数与 group_distribu... 全部一致：G0=8069, G1=0, G2=84...     可采信        - phase3_positive_heterogen...  NaN
     L02     口径复核 每个 G 组的 (C1,C2,C3) 位模式与 g...                         全部一致     可采信        - group_distribution.csv 的 ...  NaN
     L03     口径复核      R0 阳性总数 6302、阳性率 43.85% 实测 n_positive=6302, rate=...     可采信        -             data_audit.md §7  NaN
     L04     口径复核 单项条件命中数 C1=2908, C2=3054,...    C1=2908, C2=3054, C3=6218     可采信        -             data_audit.md §7  NaN
```

### `x/audit_leakage.csv`  (12 行 × 8 列)

列：check_id, group, expectation, measured, verdict, severity, evidence, note

```
check_id group                  expectation                     measured verdict severity                     evidence                         note
      K1   ALL       任何脚本都不得把 test 用于拟合/选阈值 源码中出现 test 的行 26 处，其中与 sp...     可采信     info            scripts/*.py 全文扫描 A:361; E:132; E:133; E:56...
      K2     B 形状模型的标准化必须在交叉拟合的训练折内完成，且折... crossfit_shape_score 用 P[...     可采信     info scripts/b_profiles.py:221...                          NaN
     K2b     B 其余 z-score/分位数统计是否用于全样本描述... b_group_summary/b_item_pr...     可采信     info scripts/b_profiles.py:391...                          NaN
      K3     D L2 ΔAUC 必须在 train 上拟合、val... crossfit_val(Xtr, ytr, Xv...     可采信     info scripts/d_l2_synergy.py:1...                          NaN
     K3b     D train 内 5 折交叉拟合是否按 patter... d_common.crossfit_val / c...     需修正    minor  scripts/d_common.py:165,177 影响仅限 train 内 CV 量（伙伴扫描 17...
      K4   ALL  所有 CI 都按 pattern_hash 聚类重抽样 A:有聚类 bootstrap; B:有聚类 bo...     可采信     info scripts/*.py 源码 + 各组 SUMM...                          NaN
```

### `x/audit_reconcile.csv`  (39 行 × 13 列)

列：check_id, group, quantity, claimed, recomputed, diff, abs_diff, tolerance, verdict, within_tolerance, claimed_from, method, note

```
check_id group                     quantity          claimed       recomputed    diff  abs_diff  tolerance verdict  within_tolerance             claimed_from                       method                         note
    A-G3     A          G3 n 与 share_of_all (2839, 0.197551) (2839, 0.197551)     NaN       NaN   0.000001     可采信              True a_group_distribution.csv 由 S1..S90 重算 C1/C2/C3 → 位...                          NaN
    A-G2     A          G2 n 与 share_of_all   (84, 0.005845)   (84, 0.005845)     NaN       NaN   0.000001     可采信              True a_group_distribution.csv 由 S1..S90 重算 C1/C2/C3 → 位...                          NaN
    A-G7     A          G7 n 与 share_of_all (2499, 0.173892) (2499, 0.173892)     NaN       NaN   0.000001     可采信              True a_group_distribution.csv 由 S1..S90 重算 C1/C2/C3 → 位...                          NaN
    A-G0     A          G0 n 与 share_of_all (8069, 0.561478) (8069, 0.561478)     NaN       NaN   0.000001     可采信              True a_group_distribution.csv 由 S1..S90 重算 C1/C2/C3 → 位...                          NaN
   A-phi     A φ(C1,C3) 与边际上界 φ_max（SUMM...            0.577           0.5767 -0.0003    0.0003   0.000500     可采信              True  outputs/a/SUMMARY.md §3 重算 φ=0.576742；φ_max=0.576... φ_max 重算 0.5767；φ_max 相对 ...
   A-imp     A P(C3|C1) 与反例数（SUMMARY 1.0...         (1.0, 0)         (1.0, 0)     NaN       NaN   0.000000     可采信              True  outputs/a/SUMMARY.md §3          C1=2908, C1∧C3=2908              C1 完全蕴含于 C3 的复算
```

### `x/audit_reproduce.csv`  (11 行 × 9 列)

列：group, script, returncode, seconds, n_files, n_identical, n_differing, verdict, note

```
group                       script  returncode  seconds  n_files  n_identical  n_differing     verdict                         note
    A scripts/a_group_structure.py           0      4.4     12.0         12.0            0        逐位一致                          NaN
    B        scripts/b_profiles.py           0     82.6     15.0         14.0            1 逐位一致（仅挂钟字段） 仅有时间戳/耗时字段变化：outputs/b/ru...
    C      scripts/c_item_value.py           0     15.1     15.0         15.0            0        逐位一致                          NaN
    D      scripts/d_dependence.py           0    234.2     25.0         24.0            1 逐位一致（仅挂钟字段） 仅有时间戳/耗时字段变化：outputs/d/d_...
    E           scripts/e_probe.py           0    180.8     14.0         14.0            0        逐位一致                          NaN
CACHE (exp01.data.get_dataset 自动写)           0      NaN      NaN          NaN            0         可采信                          无变化
```

## lead

### `lead/kfold_sensitivity.csv`  (432 行 × 7 列)

列：item_j, item_k, grouped, is_control, auc_joint, auc_best_single, delta_auc

```
 item_j  item_k  grouped  is_control  auc_joint  auc_best_single  delta_auc
      2       3    False       False   0.845401         0.794343   0.051058
      2       3     True       False   0.840178         0.784764   0.055414
      2       9    False       False   0.867328         0.804548   0.062780
      2       9     True       False   0.866295         0.800934   0.065361
      2      10    False       False   0.858287         0.778489   0.079798
      2      10     True       False   0.854914         0.769109   0.085805
```

## 图表

- `figures/a/a_group_sizes.png`
- `figures/a/a_margin_dist.png`
- `figures/a/a_overlap.png`
- `figures/b/b_group_item_heatmap.png`
- `figures/b/b_nonzero_rate_heatmap.png`
- `figures/b/b_severity_matched.png`
- `figures/c/c_rank_shift.png`
- `figures/c/c_specialist.png`
- `figures/c/c_value_heatmap.png`
- `figures/d/d_conditional_value_shift.png`
- `figures/d/d_mi_heatmap.png`
- `figures/d/d_synergy_top.png`
- `figures/e/e_budget_curve.png`
- `figures/e/e_group_curve.png`
- `figures/e/e_next_item_gain.png`