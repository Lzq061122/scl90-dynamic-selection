"""EXP-01 数据内在规律研究：共享分析模块。

模块边界
--------
config   常量、路径、预声明门槛
data     只读数据入口（复用 p3c 冻结口径与划分）+ 边界裕度 + 自检
stats    聚类 bootstrap、AUC/Cliff's delta、CMI、排序一致性、FDR
viz      中文字体与图片保存约定
probe    部分作答探针（掩码构造、模型封装、泄漏自检）  —— 由 EXP-01E 使用

约定：任何模块不得写入原始数据或历史产物目录。
"""

from . import config, data, stats, viz  # noqa: F401

__all__ = ["config", "data", "stats", "viz"]
