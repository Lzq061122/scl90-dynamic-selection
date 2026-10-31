# 当前统一派单：真实学习接入交付包（不含真实梯度训练）
更新日期2026-11-01。合并时核对远端dev/phase3-constrained-replay=734a90388226ef9da9ac4982f8ba0d9c7a3ce44a，最近实现为12feaee；当前未见真实适配代码交付。

## 1. 目标、效力与连续执行
交付一个可验收的真实学习接入包：实现真实环境/奖励接线、完整资源约束与检查点/证据持久化，完成必要测试和一次已经批准的fit分区零更新核对，修复范围内缺陷并复验，整合资产清单、可执行配置、使用说明和最终报告，再集中交付。
这是一个工作目标、一张派单，下面各项是内部步骤，不是各自等待回报的小任务。
执行者可在已授权范围内连续完成实现、必要验证、缺陷修复、复验、整合及提交；前置机制通过后直接继续，不因进入真实回放、资产检查或整合就等待designer再发单。
只在重大需求歧义、必须新增授权或真实阻塞使后续不可可靠执行时中断。普通测试失败、可定位导入/路径问题、适配小缺陷应自行修复，不每次请求决策；不能靠增加运行次数/扩大预算修成绿。

本单采用已重新读取的本机C:\Users\Administrator\.codex\AGENTS.md第八节23—27条。替代当前剩余任务的执行组织方式，合并：
- reviews/REVIEW_a881aaf_REAL_LEARNING_DRAFT.md中的尚未完成接线、预算、持久化、资产清单及可执行协议准备；
- reviews/REVIEW_12feaee_REAL_ADAPTER_GATE.md的全部未完成实现与32条零更新核对。
旧文件保留作目标/授权来源，本单自包含当前剩余范围；不再把它们解释成“每完成一个步骤都返回designer”的程序。两候选真实训练的数值只是未来草案，本单没有把它升级为已批准训练。
本单不启动/发送新的Agent任务；人类交给现有执行者即可，不要求多Agent或新聊天。

## 2. 先盘点、复用完成成果
开工核对实际repo、HEAD、dirty、AGENTS、解释器及已有产物；如果另一个执行者已经完成本单某项，先验来源和证据后复用，不重复实现或执行。
已完成并保留：
- Phase1—2.2历史代码/聚合结果及Phase3 A/B/C研究设计；
- 两个真实内部划分、强固定序和q诊断、一次取证重放及条件配对区间；
- 表格合成任务、执行总账更正；
- 12feaee的180维/92动作函数近似入口、独立CPU环境、必要机制测试和一次合成探针。
这些不再重跑来“重建上下文”，尤其不重复取证fit、完整toy_value/approx_probe训练批次或原15方法真实对照。必要回归按实际改动选择；可运行相关测试与完整回归套件，但先检查其中是否启动完整训练批次，不因“pytest”字样就忽略训练消耗。
保持任务独立环境.venv-approx，不改全局Python。历史结果、旧模型/私有目录、源CSV只读，不覆盖、不清理。不得安装无关框架、扩GPU/多进程或重构历史模块。

## 3. 本单授权边界与真实验证额度
允许代码/配置/导出/必要测试与一次零梯度真实回放。真实神经训练、HGB.fit、LR.fit、inner选参、新outer评价、第三划分、512扩样、secondary、正式多折均不允许。
“真实学习入口交付完成”不等于“真实训练获批”；这是资源与研究授权的边界，必须保留，但它不阻止执行者把本单内全部准备工作做到完整可审查。

原734a903的额度不新增、不重置：
- 实际分区：第二划分seed20261031的原fit8551行；从该fit以seed20261103不看y抽32个不同记录。
- 仅一次零更新回放，32episode、ASK≤1280、transition≤1312、前缀/候选额外预计算=0；外层整次时限300秒。
- 网络初始化seed20261103，一次初始化，online/target权重冻结；梯度/optimizer步骤/缓冲写入/target同步均0，HGB.fit=LR.fit=0。
- 前16条按固定题序问3题后交替STOP_POS/NEG，后16条问40题后同规则STOP。预期实际ASK=688；标签不得改变动作。
- 两组λ仅对这32条相同轨迹解析计终止奖励，不各跑一次。新输出目录拒绝覆盖。
实现/合成验证可修复复验；真实预算包括失败尝试，不按新目录重领。真实回放无论完成或失败只交一次结果，不重试直到绿；修复后可用合成证据复验，若需第二次真实回放须说明具体阻塞和新增资源需要。此项沿用原裁定，不把一次回放许可改成额度内任意重试。
已有合成5000episode探针额度不是本单新额度，不重复领一批。新增必要机制测试优先用手算transition/张量/少量有界步骤，不用完整训练批次代替测试；未授权的真实TD更新不能用“测试”包装执行。

## 4. 连续实现与内部验收
### A. 实际数据与执行路径
只读数据SHA：
0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c。
读取second-split/evidence/meta.json与原报告，核对实际8551个fit ID/内容/来源指纹；实际路径显式传入，禁止从其他副本自动补齐。
先查S1…S90缺失、整数及0…4范围再转换；冻结R0标签，计算fit自然阳性先验。允许核验全文件SHA和分区元数据，但只向回放数据源传fit切片，不把inner/outer/test数据给agent。
1-based题号与0-based ASK动作仅在适配处转换，STOP90/91不是第91/92题。agent只消费VisibleState编码，不持有完整行、y、ID/组键；评估/评分器与策略边界分清。
先在真实使用CLI做纯导入/参数/输出目录预检，不能只依赖pytest改sys.path而漏掉独立进程入口。

### B. 奖励与预算接线
ASK=-1，正确STOP=0；FN=-λ_FN/p_fit_pos，FP=-λ_FP/p_fit_neg；候选(40,10)、(80,10)，只是当前冻结候选，不调参或改临床要求。
零更新运行只计算两组解析损失。真实终止标签不得进入obs/info或next_state；保持0分/未答区别与40题后的显式STOP。
把未来每候选episode/ASK/transition/gradient独立预留和全局总账接到更新调用前；这些配置可prepare-only输出，但训练默认拒绝。延用原草案每候选5000episode/200000ASK/205000转移/25000更新，总上限10000/400000/410000/50000，标清“待批准，不可执行”。
terminal target严格为reward，不能依赖0×(-inf)/NaN屏蔽；非terminal合法next动作才求max。覆盖terminal全false next_mask。
实时检查时间与资源后才允许动作/更新，不仅检查stopped_by是否已有值。

### C. 持久化与零更新核对
网络初始化后保存检查点与配置/来源；对原始参数和target保存权重指纹。真实轨迹逐条在聚合前落盘，包含本地稳定ID/模式组/y/pred/asks/complete、两套终止损失、独立参考计算、必要ASK日志和资源账本。
纯合成用例确认：导出开关不改变计算、保存文件可加载、恢复输出一致、错误路径/覆盖拒绝、ID对齐与聚合重建正确。不要只测hash字段有值。
零更新路径令remember/maybe_update/backward/optimizer.step一旦被调用即失败；运行后比对online/target权重逐位不变、缓冲0、更新0、同步0。脚本化动作仅检验接线，不拿未训练网络的召回/题量作研究结论。
前置机制和文件身份核对通过后，执行上述唯一零更新回放；无须回来请求下一张派单。随后直接继续下面的资产整合和协议交付。

### D. 资产清单、配置与整合
只读核对second-split现成的模型/先验/实际题序/停止器/fit-inner-eval ID/逐人结果及hash；列“已存在可用/缺失/不适用”及原因。EIG/动态Greedy在该划分primary无解仍记NA，不为填清单补训练或改secondary。
原环境生成的HGB资产若需加载核验，在匹配原环境只读加载，不fit、不迁移重存来制造新指纹。资产不齐先描述证据缺口，能完成本单其余部分则继续，只有确使后续授权内步骤不能可靠执行才请求决策。
整理未来真实两候选最小学习的最终可执行配置与调用说明：同第二划分、180→64→92、原网络优化参数、自然fit抽样、两λ候选、仅最终checkpoint、inner仅选一次、outer仅锁定后评分、outer_test不读、两候选预算互不挪用、全程持久化、默认拒绝真实训练。
该配置用于集中审查，不能在“整合验证”时实际消耗真实训练预算；只运行prepare-only/合成张量验证它可解析和受约束，不跑真实批次。
必要当前说明直接更新，历史流水记录保留；不为本单增写一串无关阶段报告或更改旧实验解释。

## 5. 测试与缺陷处理原则
只补与本单风险相关的测试：严格数据schema/切片边界、两套奖励手算、动作ID、terminal数值、真实更新门禁、全部计数上限、导出/恢复/聚合一致性、独立进程入口。
已证实的纯函数和已有机制不反复跑整批。无torch主环境结果与有torch独立环境结果分别报告，skip不能冒充通过。
测试失败后在范围内修复并复验，不逐个停下等designer；环境/产物不一致先核实际解释器、代码hash、执行路径，再分析逻辑，避免在同一日志上反复猜测。
必要代码修改仅在p3与直接相关脚本/测试/当前说明，不重构无关模块；若必须影响其他位置说明原因。修复不得调整冻结目标、数据、模型容量或真实运行额度。
可用的命令骨架由执行者以实际新增入口名称落实并在报告给出；不强行新增框架或照抄尚不存在的命令。至少涵盖：新增/直接相关机制测试、独立CLI预检、run_bounded300秒的真实零更新运行、对拍/资产检查、git diff --check、相对本单基点的diff与status。
原有approx_probe.py --real-input拒绝保持；实际接入核对使用独立明确的零更新入口，不悄悄解除训练门禁。

### 可直接落实的验证命令
以下从实际仓库根目录执行。real_adapter_check.py/test_real_adapter.py是本单建议的新增入口/测试文件名，当前734a903尚不存在；若仓库已出现等价实现则复用并在最终报告改为实际命令，不重复造入口。零更新入口固定拒绝训练，--help不读真实数据。下列真实命令只执行一次，路径占位符先替换为本地已核验路径；不能原样运行占位符。

```powershell
C:\Python314\python.exe -m pytest phase3_policy_learning/tests -q
.\phase3_policy_learning\.venv-approx\Scripts\python.exe -m pytest phase3_policy_learning/tests/test_approx_net.py phase3_policy_learning/tests/test_approx_probe.py phase3_policy_learning/tests/test_real_adapter.py -q
.\phase3_policy_learning\.venv-approx\Scripts\python.exe phase3_policy_learning/scripts/real_adapter_check.py --help
git diff --check
git status --short
```

真实命令合同（实现时同时支持、测试这些参数与硬上限；已有等价CLI可复用）：
```powershell
$p3Python = '.\phase3_policy_learning\.venv-approx\Scripts\python.exe'
$adapterRun = 'phase3_policy_learning/outputs/real-adapter-check-<实际执行SHA>'
C:\Python314\python.exe phase3_policy_learning/scripts/run_bounded.py --timeout 300 --out "$adapterRun/bound.json" -- $p3Python phase3_policy_learning/scripts/real_adapter_check.py --data "<只读analysis_ready.csv>" --meta "<second-split/evidence/meta.json>" --source-report "<second-split原报告>" --expect-sha256 0889d014bc969eb8030ff4c30fa3088c304d402c7e8426a20db9f89929ea1f0c --seed 20261103 --subjects 32 --budget 40 --max-asks 1280 --max-transitions 1312 --wall-seconds 300 --out "$adapterRun"
```
该脚本只允许本单固定脚本化动作与32条零更新模式，参数不能成为扩额开关；prepare-only配置检查同样不训练、不扫描inner或评新outer。上述pytest中的新增文件按真实实现调整后列入交付，报告清楚主解释器skip与任务环境实际执行结果。

## 6. 最终集中验收与交付
一次性交付：
1. 实现、必要测试及范围内修复，真实命令与两个环境分别的结果；
2. 唯一真实零更新回放的退出码/时限、32记录或实际partial、实际ASK、逐步/聚合奖励对拍、0更新/权重不变证据和文件hash；
3. 基线/分区资产清单、可执行但训练关闭的两候选配置、剩余未知与未来预算；
4. 新实际执行SHA、代码diff、私有产物位置与脱敏聚合报告，必要说明已整合；推送到既有开发分支，保留审查方/他人提交，不改main、不覆盖dirty；
5. 承认限制：该交付只证明接线与执行纪律，不证明真实学习效果；两候选真实训练未获批准。
源数据、原meta、旧报告前后hash不变；逐人资料/模型/路径/组键留在ignored私有目录，只推代码/测试与必要脱敏文档。

不再把A/B/C/D拆成四次交接，也不在“最小验证完成”“真实回放完成”“资产核对完成”处分别结束当前工作。完成整包后再回到designer集中验收。若真实机制失败使后续可靠性不成立，停止依赖该机制的工作，同时完成不依赖它的合成/配置/证据整理并交具体阻塞，不把失败包装通过。

## 7. 本单不改变的边界
真实答卷梯度训练属于新增授权，当前停止线不是可省略的常规验收流程。届时需要新裁定，但不再把已完成整包重新实现或重跑。未来得到完整训练目标授权时，应把训练、必要内部评价、证据保存、缺陷修复和最终交付作为同一完整派单，不再机械拆成每个阶段的许可。
本轮designer仅合并剩余任务并更新执行规则，未替执行者启动任何测试/真实回放/训练，未向其他聊天发消息，未新增资源额度。
