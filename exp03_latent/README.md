# EXP-03 深化研究 · 潜在判定结构学习与动态选题

从[研究报告](REPORT.md)开始。复现包根目录另附八页 PDF。所有新研究内容均在 exp03_latent 中。已训练模型、开发阈值及推断入口可以离线使用。旧项目的必要源码及冻结对照附在相邻目录。

## 运行冻结算法

在复现包解压后的根目录运行。训练环境为 CPython 3.14.7、NumPy 2.5.2、SciPy 1.18.1、scikit-learn 1.9.1，完整依赖见随包 requirements.txt。模型使用 joblib，对外部验证应使用校验清单匹配的模型副本。

```powershell
python -m pip install -r exp03_boundary/requirements.txt
python exp03_latent/verify.py
python -m pytest -q -p no:cacheprovider exp03_latent/test_latent.py
python exp03_latent/algorithm.py --challenger
python exp03_latent/algorithm.py --challenger --answers 0
```

第一条推断命令给出下一题的一基题号。第二条示例提交该题的 0 分答案。后续每次按返回题号收集真实回答。重复传入此前的有序答案即可重建状态，直至结果含 asked 和 r0_prediction。Python 服务可调用 algorithm.load_session，循环 next_item()、submit(题号, 0至4整数) 保持状态。r0_prediction 表示模型对完整量表 R0 的预测。

| 调用 | 冻结配置 | 用途 |
|---|---|---|
| --challenger | latent_router_bound / primary | 下一独立队列首选待验算法，内部均值 16.36 题 |
| --target primary | latent_adaptive_bound / primary | 本轮原定主算法，内部均值 14.31 题 |
| --target strict | latent_global / strict | 原定严格档，内部均值 29.77 题 |

三个接口均为纯数据推断。固定输入域为 90 个题号和 0–4 的完整回答。题号是原量表顺序，不能按当前作答次序重新编号。缺答、拒答和退出须作为独立状态记录。

## 复现开发实验

使用 SHA-256 为 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c 的授权 analysis_ready.csv。在独立解压目录中运行，产物写入该目录的 models 与 results。原仓库中的标准相邻目录可自动定位数据。

```powershell
$env:SCL90_ANALYSIS_READY = 'D:\authorized-data\analysis_ready.csv'
python exp03_latent/run.py
python exp03_latent/validation_design.py
python exp03_latent/figures.py
python exp03_latent/verify.py
```

run.py 依次训练结构和静态证书对照、拟合并冻结策略、执行内部审核与敏感性检查。structure.py 在 fit/value 选容量和检验稳定性，develop.py 在 risk 校准、在 value 选工作点，audit.py 只读本阶段冻结物和历史 val。R0 机制对照位于 mechanism.py。前一期模型的逐人配对结果以群体汇总方式提供。如果还需从授权数据重算这项历史比较，先在独立副本中运行 python exp03_boundary/train.py 和 python exp03_boundary/extend.py 以生成上一期模型，再运行 python exp03_latent/sensitivity.py。该程序先核对上一期模型摘要。

reproduce_check.py 会创建单独工作目录，从无本轮产物的状态重新训练，并对照 16 张关键汇总表。普通结果核验只需 verify.py。制版使用 render.py，需 Playwright、可用的 Chromium 浏览器和中文字体。

## 文件导读

| 文件 | 内容 |
|---|---|
| PROTOCOL.md、results/iteration1_lock.json、results/lock.json | 两轮开发的选择规则、历史版本与最终阈值、模型及源码 SHA-256 |
| results/structure_sweep.csv、stability.csv、optimizer_sensitivity.json | 容量、惩罚、优化器收敛和按模式重抽的方向匹配 |
| results/direction_weights.csv、direction_summary.csv、condition_alignment.csv、activation_context.csv | 每方向每题两种权重、偏秩相关、激活人群和逐方向删除后的贡献。无定义的值留空 |
| results/value_grid.csv.gz、value_frontier.csv.gz、audit_workpoints.csv | 全部开发配置、分信息路线的四维前沿、22 个冻结点的内部审核。items 越低越好 |
| results/paired_ablation.csv、historical_paired.csv | 差值和 95% 配对区间均为 A 减 B。识别率差乘 100 得到百分点 |
| results/audit_fixed_budget.csv、acquisition_states.csv、r0_subgroups.csv | 固定题量分类、选题分散度、按 R0 条件组合分解的漏报和误报 |
| results/certificate_search.csv、certificate_audit.csv | 对固定顺序直接优化平均首次证书时间，及静态、动态确定性证书的配对对照 |
| results/all_endpoint_sensitivity.csv、prospective_quotas.csv | 同时校正全部冻结端点后的下限、新队列验证的条件样本量 |

内部审核中两个预先选定的纯数据赢家均未通过各自全部下限。学习切换策略是预先冻结的比较臂，其三项下限通过主目标。所有识别率均以完整答卷 R0 为参照。

