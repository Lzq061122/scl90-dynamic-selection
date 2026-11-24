# R6 运行日志

```
[data] n=14371  n_items=90  阳性=6302
[hand] 有手算期望的 9/10 条：9/9 与期望一致；全部 10/10 条翻转可行性验证通过
  [info] C_pst44_total44: 无手写期望，actual=1（pst 44->43 至少降 1；是否更高取决于是否有因子被完整填满（见 actual））
[bruteforce] C3 域穷举 40/40 与 MILP 一致（mismatch=0）
[full] 全量完成 32.8s  阳性 MILP 已全部求解
[out] 明细（不入库）：E:\lzq的文件\大学\03_竞赛与项目\心理组\scl90-dynamic-selection\exp01_revision\outputs\r6\_detail\flip_distance.csv
[key] 阳性 6302，其中 dist=0 压线 889
[key] 压线阳性 flip_distance 中位 = 1.0 分；非压线 = 13.0 分
[key] 压线阳性中 flip_distance>20 的比例 = 7.2%（非压线 38.7%）
[key] 阴性 flip_distance 中位 = 5.0 分，最小 = 1，路径分布 = {'C3': 0.998884620151196, 'C2': 0.001115379848804065}
[std] 训练集 flip_distance 均值=12.86 sd=23.20
```
