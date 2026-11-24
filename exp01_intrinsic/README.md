# EXP-01 数据内在规律研究

SCL-90 多条件阳性判定（冻结 R0：`C1 总分≥70 ∨ C2 阳性题数>43 ∨ C3 某因子均分≥1`）下的
数据结构研究。目标不是提升某个指标，而是回答**"不同阳性模式是否真的需要不同的题目信息"**，
并为 EXP-02/03/04 提供可复用的数据层、统计层与探针层组件。

**汇报稿（先看这份）**：[`EXP-01_汇报.md`](EXP-01_汇报.md)（对外汇报，含完整成果地图与云端链接）
**主报告**：[`EXP-01_数据内在规律研究报告.md`](EXP-01_数据内在规律研究报告.md)（摘要 + 9 章 + 3 附录）
**实验规范（预注册）**：[`EXPERIMENT_SPEC_EXP01.md`](EXPERIMENT_SPEC_EXP01.md)
**独立复核**：`outputs/x/AUDIT_PART1.md`、`outputs/x/AUDIT_PART2.md`

## 一句话结论

R0 阳性在本数据上是"严重度主轴 + 单/多因子形状"的两层结构：判"是否阳性"很容易
（10–20 题 AUC 0.95+），判"是哪一种阳性"很难（90 题也只有 40% top-1），
而"按答案换题"在小预算下几乎没有空间（2 题 oracle 上界 +0.0032）。
值得投入的是"三条件边界状态的联合预测 + 状态相关选题 + 尾部召回 + 概率校准"。

## 数据（只读，不入库）

| 项 | 值 |
|---|---|
| 文件 | `analysis_ready.csv`（14,371 × 90 题，`S1..S90`，0–4 编码） |
| SHA256 | `0889d014…1f0c`（脚本启动时校验，不匹配即中止） |
| 划分 | 按答卷模式分组 70/15/15，主种子 20261021（复用 `p3c.data.frozen_split`） |
| 测试集 | **只在 `scripts/lead_test_confirm.py` 中读取一次**，不参与任何调参 |

原始数据与派生缓存不入库。默认数据路径写在本机开发环境对应的位置，可用环境变量覆盖：

```powershell
$env:SCL90_ANALYSIS_READY = "D:\path\to\analysis_ready.csv"
# 可选：$env:SCL90_RAW_DATA = "D:\path\to\Data_collegestudent.csv"
```

## 目录

```
src/exp01/           共享模块（config 口径/路径 · data 只读加载+边界裕度 · stats 聚类 bootstrap 等 · viz 中文字体）
src/exp01_probe.py   部分作答探针（NaN 掩码状态、one-hot+K 特征、下一题期望收益）
scripts/             run_00_sanity · a_* · b_* · c_* · d_* · e_* · x_* · lead_*
outputs/a..e/        各子实验的 CSV/JSON/SUMMARY.md
outputs/figures/     15 张图（按子实验分目录）
outputs/x/           独立复核（口径/泄漏/对账/复现）
outputs/lead/        产物索引、digest、测试集确认
```

## 运行

```powershell
cd <repo>\scl90-dynamic-selection\exp01_intrinsic
$env:PYTHONPATH="src"; $env:PYTHONIOENCODING="utf-8"

python scripts/run_00_sanity.py      # 11 项自检（约 10s）
python scripts/a_group_structure.py  # EXP-01A（约 3s）
python scripts/b_profiles.py         # EXP-01B（约 76s）
python scripts/c_item_value.py       # EXP-01C（约 60s）
python scripts/d_dependence.py       # EXP-01D（约 260s）
python scripts/e_probe.py            # EXP-01E（约 184s）
python scripts/x_audit_part1.py      # 复核一（约 20s）
python scripts/x_audit_part2.py      # 复核二（含重跑，约 10min）
python scripts/lead_test_confirm.py  # 测试集一次性确认（约 60s）
python scripts/lead_collect.py       # 产物索引与 digest
```

所有脚本固定随机种子、打印版本，重复运行逐位可复现（各子实验 SUMMARY 记录了两次运行的
SHA256/MD5 一致性）。原始数据与历史目录只读，未被修改。

## 复现与审计约定

- 所有区间为**按 `pattern_hash` 的聚类 bootstrap**（重复答卷会把 iid 区间吹窄约 40 倍）。
- 逐题扫描给 BH-FDR q；n≥300 才做推断，80≤n<300 仅描述，n<80 只计数。
- 任何方法偏离登记在 `outputs/<子>/deviations.md`；预声明门槛写在 `EXPERIMENT_SPEC_EXP01.md`。
