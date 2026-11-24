# dev_probes — 开发期一次性探针（非正式管线）

这些脚本是 C0/C1 实现过程中用于**核实历史产物**与**调试对拍**的一次性探针，
保留下来是为了让审计链可追溯。它们不是正式复现入口，也不保证在数据/环境变化后
仍然可运行（部分依赖 `phase2_cost_sensitive/src` 的历史模块）。

| 脚本 | 用途 | 结论去向 |
|---|---|---|
| `_probe_history.py` | 从 `errors_phase2.csv` + `traj_cache` 反推停止规则 | `historical_fn_audit.csv`、`DATA_AND_PROTOCOL_AUDIT.md` §6 |
| `_probe_fn.py` | 历史 82 例漏报的分组分解与画像 | `C0_HETEROGENEITY_REPORT.md` §3 |
| `_probe_stoptiming.py` | 复算 Phase 2.1 §8.1 的停止时机分布 | `DATA_AND_PROTOCOL_AUDIT.md` §7（I2/I3） |
| `_probe_model.py` / `_probe_tables.py` | 冻结 pickle 的结构与统计表一致性 | §6.3（无法从零重训的说明） |
| `_probe_replay.py` / `_probe_frozen_replay.py` | 用新引擎 + 冻结模型重放历史轨迹 | `historical_fn_audit.csv` 最后一行 |
| `_probe_gain*.py` / `_probe_selector.py` / `_probe_stepwise.py` / `_probe_first_item.py` | EIG 增益与历史实现逐步对拍（定位了三处实现缺陷） | `DATA_AND_PROTOCOL_AUDIT.md` §9（偏离 D3） |
| `bench_env.py` | 模型拟合/预测吞吐基准（排期用，非研究结果） | `DEVELOPMENT_VERIFICATION.md` §2 |

正式入口是上一级目录的 `run_audit.py` / `run_c0.py` / `run_c1.py` /
`run_c1_oracle.py` / `run_decision.py` / `make_figures.py`。
