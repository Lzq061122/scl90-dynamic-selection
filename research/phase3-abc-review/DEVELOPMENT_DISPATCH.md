# 开发 Agent 派单：受约束回放环境及非RL验证
状态：可直接交付的派单文本；本轮仅编写，未派发、未启动开发或训练。建议一名开发Agent即可，不要求多Agent并发。本单不是正式训练授权。

## 目标与范围
落实A_TASK_CONTRACT.md的状态、ASK/STOP、奖励、合法动作和数据隔离；完成B_FEASIBILITY.md的机制测试、精确小环境对拍与有限非RL真实回放。实现真正动态风险Greedy，并与固定序/EIG保持公平。交付可复现机制证据，不训练DQN。

## 前置检查
1. 核对owner/name、分支/HEAD、dirty状态、实际Python及依赖；读本地AGENTS.md。以本派单所在文档提交SHA创建独立开发分支，不覆盖dirty工作、不切共享分支、不改main/来源研究分支。
2. 对比来源c7a919e和本单契约，核实requirements可运行。先收集测试；禁止运行历史train.py/evaluate.py/scripts/audit_data.py及历史run_*入口，它们会改写产物。
3. 输入显式指定有权使用的analysis CSV，完整SHA与DATA_READONLY_AUDIT.json相同；先严格检查90列整数0…4/缺失、两种R0算法一致及分组隔离。权限不明只做合成。
4. 冻结新split与资源预算；新增目录ignore须覆盖私有数据、缓存、ID、逐人路径/预测/误判/划分和模型。公共结果仅聚合；不上传个人原始路径。
5. 修改前登记以下验收，不得为过测试改变R0、样本或停止语义。

## 交付物
在phase3_policy_learning/独立新增src/p3/、tests/、scripts/、README.md及必要ignore；小文件可合并，不增无关框架。旧模块只读复用。环境统一1-based题号；策略只持有可见状态副本，不能接收完整环境/guard/x/y/ID。

实现以下新命令接口（目前不存在，交付时须可运行）：
- scripts/audit_data.py --data --out：只读schema、SHA、R0独立计算及分组审计。
- scripts/verify_environment.py --out：无真实数据依赖的合成穷举、独立递归精确值、协同信息任务及防窥探检查；本单只做精确规划，不训练长期模型。
- scripts/smoke_baselines.py --data --seed --max-subjects --max-episodes --max-asks --wall-seconds --out：仅train内部fit/验证，外层test不读，强制预算先到停。
- manifest：数据/代码/split/config/model hash、解释器/依赖、RNG、调用次数、资源和退出原因。
- 聚合验证报告：机制、真实烟测分别写已运行/未运行/失败，给命令退出码与限制；不声称Phase3学习收益。
- 原始文件和历史已跟踪文件前后hash不变证据；最终diff仅新增本单文件。报告、测试不得写旧outputs或model目录。

## 验收标准
- 0分/未答区别；仅ASK揭示一题、费用1；重复/越界/负数/bool/小数题号、terminal后step拒绝且状态不变；snapshot外部修改不影响环境。
- 同可见前缀、不同隐藏后缀/标签，固定策略RNG，观测及动作相同；评分仅终止后可变；覆盖reset/info/reward/缓存，不只测guard.get。
- budget0/1/40/90、零题STOP、p等于hi/lo/thr、预算同时跨阈值、最后一题后显式STOP；逐步/批量停止对拍一致。
- 2–4题穷举与独立递归精确解一致；γ=1、terminal bootstrap=0；协同信息例确有多步收益。合成正确不代表SCL-90有效。
- R0两种计算逐位一致；按受测者/模式分区后才生成mask/轨迹；组无重叠；改评估标签不改预测或训练参数hash；错误缓存指纹拒绝。
- 动态Greedy每状态重算L与U，使用train-only q，不偷用当前未答真实分数；不私自U≤0停止；并列确定、动作池公平。
- 全阳/全阴及手算混淆矩阵正确；不可行而未预测的指标NA，禁止FN=0。
- 真实烟测：至多512受测者、一次共同预测器拟合、5,000 episode、200,000 ASK、7,200秒；先到停，不自行增额度。固定序/EIG/动态Greedy共用模型与停止权利。
- 机制全过才运行真实烟测。数据不可用交“合成通过、真实未验证/阻塞”及具体原因，不写整体验收通过。

## 测试命令
仓库根目录PowerShell执行；以下新命令由本单实现后才可用，按实际解释器替换python：
```powershell
$env:PYTHONPATH="src;phase2_cost_sensitive/src;phase2_1_stop_audit/src;phase2_2_fair_baseline/src;phase3_policy_learning/src"
python -m pytest --collect-only -q phase3_policy_learning/tests
python -m pytest -q phase3_policy_learning/tests
python phase3_policy_learning/scripts/verify_environment.py --out phase3_policy_learning/outputs/synthetic
python phase3_policy_learning/scripts/audit_data.py --data "$env:SCL90_ANALYSIS_READY" --out phase3_policy_learning/outputs/audit
python phase3_policy_learning/scripts/smoke_baselines.py --data "$env:SCL90_ANALYSIS_READY" --seed 20261030 --max-subjects 512 --max-episodes 5000 --max-asks 200000 --wall-seconds 7200 --out phase3_policy_learning/outputs/smoke
git diff --check
git diff --name-status
git status --short
```
先验证SCL90_ANALYSIS_READY非空且显式指向正确文件，禁止空路径自动搜其他副本。已有回归测试先审副作用，必要时临时目录运行。给出真实命令/退出码/聚合证据，不只写测试通过。

## 禁止事项与收口
禁止RL/DQN训练、正式多折或大规模搜索；禁止改历史代码/结果/模型/报告、改标签、上传逐人资料、从test选配置、额外架构重构/前端/服务/部署；不得以模型能跑或guard存在宣称研究通过。

最终交付独立分支URL、commit、diff清单、验证命令/资源、机制与真实证据分开的结论、失败与待决定项。完成本单即交回Work审查；长期学习小试与正式实验分别按C门槛及后续明确授权启动。数据/依赖或机制阻塞时交可复现证据，不自行扩大范围。
