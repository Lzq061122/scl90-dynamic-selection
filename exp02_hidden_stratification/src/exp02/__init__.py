"""EXP-02 共享模块（隐性识别缺陷与定向复核）。

模块分工
--------
- `config`   路径 / 冻结口径 / 预算 / 预声明门槛 / 命名常量
- `data`     exp01 数据复用 + flip_distance + 分层构造 + 受试者水平视图
- `env`      SequentialEnv（序贯回放）+ State + Trajectory + run_batch
- `policies` 7 类题序策略
- `probe`    状态编码 + logit 分类器 + Logistic Calibration + 泄漏审计
- `evaluate` 分组指标 / 特异度约束 / 聚类 bootstrap / 配对检验 / BH-FDR
- `viz`      统一绘图

最小用法
--------
>>> from exp02 import config, data, env, policies
>>> config.ensure_dirs()
>>> ds = data.get_dataset()
>>> e = env.SequentialEnv(ds, "val")
>>> ids = e.sample_ids(200, seed=0)
>>> pol = policies.FixedHighValuePolicy.build(ds)      # 只用 train
>>> res = env.run_batch(e, ids, pol, k_max=10, probe=probe)
>>> env.write_traces(e, res, run="demo", strategy=pol.name)

硬约束（规范 2.3 / 2.4）
------------------------
策略与分类器**只能**读 `env.observe(state)`。真实模式、完整总分、未答题分数
只能用于环境反馈、训练监督与事后评价（`env.post_hoc`）。
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent                     # .../src/exp02
_EXP02_SRC = _SRC.parent                                   # .../src
_REPO = _SRC.parents[2]                                    # scl90-dynamic-selection/
_EXP01_SRC = _REPO / "exp01_intrinsic" / "src"
_EXP01_REV_SRC = _REPO / "exp01_revision" / "src"

for _p in (_EXP02_SRC, _EXP01_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
# exp01_revision 可能尚未产出；存在则加入，不存在静默跳过（data.py 会报告降级）
if _EXP01_REV_SRC.exists() and str(_EXP01_REV_SRC) not in sys.path:
    sys.path.insert(0, str(_EXP01_REV_SRC))

__all__ = ["config", "data", "env", "policies", "probe", "evaluate", "viz"]
__version__ = "0.1.0"
