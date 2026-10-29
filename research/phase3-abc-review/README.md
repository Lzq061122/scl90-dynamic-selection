# SCL-90 Phase 3：A/B/C 研究审查
核对日期：2026-10-30（北京时间）。状态：研究设计完成；环境/策略实现和正式实验尚未执行。A/B/C 是本次任务的三个设计部分，不是已完成训练的阶段。

来源分支：`research/phase3-sequential-policy-learning`；核对 HEAD：`c7a919ed84f328579d19ba0e07c617cc8a680430`；来源树：`76d917ad7ad44093b21fec1ee0bf8bb38f698078`。
交付分支：`research/phase3-abc-design-review`，含义是本次任务定义、数据可行性和实验协议的审查文档分支，不代表导师批准或实验启动。

- [实际状态与证据审查](EVIDENCE_REVIEW.md)
- [A：任务、环境与防泄漏契约](A_TASK_CONTRACT.md)
- [B：数据、代码与最小验证](B_FEASIBILITY.md)
- [C：正式对照和外部验证](C_EXPERIMENT_PROTOCOL.md)
- [开发 Agent 派单](DEVELOPMENT_DISPATCH.md)：仅准备派单，未发给开发组。
- [本机只读数据核验](DATA_READONLY_AUDIT.json)、[历史聚合结果重算](HISTORICAL_RECOUNT.json)、[所读文件 blob 清单](SOURCE_MANIFEST.json)。

当前建议：先实现受约束模拟环境及真正的动态 Greedy，对泄漏、停止和收益计算做可区分的验证；通过后再决定是否启动受限长期价值学习试验。不直接开展大规模 DQN 搜索。原始数据具备回放条件，但不能由样本量推断长期策略一定可学或优于固定序。外部完整答卷的取得应同时推进。

本目录是对旧目标/讨论稿的具体化；若边界有差异，以本目录明确标为“本次拟议约定”的内容用于下一次审查，不能解释为已冻结正式协议。旧文档和实验文件均保留。正式召回/特异要求、导师是否指定 RL、外部数据授权仍待确认；这些不阻碍本轮设计交付。

[术语登记](TERMINOLOGY.md)解释本次分支名、A/B/C、S3及算法名称；不作为训练或验收状态依据。
