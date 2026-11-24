"""Phase 3-C：多条件阳性判定下的隐性分层与序贯决策风险研究（C0/C1）。

模块划分
--------
config   常量、冻结口径、网格与种子
data     只读数据加载、R0 分量、互斥分组、冻结划分复现
groups   分组可达性、聚合组、重复模式影响
models   部分答卷预测模型（HGB / 多项 Logit / ExtraTrees）
orders   固定题序与 EIG 动态选题
engine   批量锁步回放引擎（含 S3 停止语义、提前停止反事实）
metrics  亚组指标、区间、效应量、多重比较
c0       C0 分析
c1       C1 分析
"""

__version__ = "0.1.0"
