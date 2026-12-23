# Sai Lab RUA V2 论文立项评审

**评审结论　保留研究方向，退回当前论文计划重写。** 现有评测里，规则门控加脚本与学习门控加脚本都能拿到 4/4。先证明学习型中间层能带来独立增益，再投入五秒抓取和多后端集成。

评审日期为 2026 年 12 月 19 日。依据为本轮 276 行 V2 计划、[rua.md](rua.md)、[Goose ADR](../Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/ADR_RUA_ARCHITECTURE.md)、[V3 ABI](../Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/V3_ABI_SPEC.md) 与当前工作区。下文“计划 L”指附件行号。“复测”仅指当前仓库已有模型、数据或 MuJoCo 场景。V2 新控制器、在线 VLM、真机和跨机型泛化均未验证。旧产物目录名 `rollouts_v2` 是数据版本，不能把它当成本轮 V2 架构的结果。

## 1. 先确定论文要证明什么

[rua.md L55–60](rua.md#L55) 的三层设想包含中频技能路由、降速、抢占和拒识。按本次明确的科研目标，**还要证明中间网络能够把抽象任务变成这个机身在此时此地能执行的动作选择**。这比旧文档中的安全监控多了一项可以单独失败的责任。

计划 L79–108 明确画出了 `Compiler → NavWBC / ManipWBC`，还有 `PCAGrasp → ManipWBC`。中层接收观测，图中缺少大脑给中层的任务输入，文字 L220 虽有 `expected_state`，却没有规定谁绑定物体、谁选候选目标、谁最终下发参数。L145–151 的 `grasp_and_stow` 和 `unload_and_place_at` 已能包办长段行为。**只要上层和技能够强，把中层换成恒放行或规则，整套系统仍可能达标。** 这是设计漏洞。下节的实验证明，旧评测已经允许类似情况。

[ADR §2 和 §6.7](../Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/ADR_RUA_ARCHITECTURE.md#L13) 限制的是以遥操作模仿学习 VLA、单体三箱抓取 PPO 为主线。它明确允许上层发末端目标。把目标选择责任交给 Level 1.5 是此次研究建议，需要在实验分支里明确写出，不应倒称旧 ADR 已经这样规定。建议删除“严禁任何 VLA”。模型的输入输出、训练方法和决策频率是三个独立选择。[VLA-RL](https://arxiv.org/abs/2505.18719) 就对预训练 VLA 做在线强化学习。本文可限定“无需为本任务采集人类遥操作动作示范，固定底层 PPO 与控制器”，并披露预训练、示范、教师标注及仿真交互各自用量。

**可选论文题目**　《面向移动操作的语言意图落地与闭环技能选择》

**主假设**　在相同大脑、感知、候选集合、PPO、控制器和调用预算下，让中间网络根据任务与机载观测历史预测各候选的执行后果。在未见任务组合和扰动上，它能比强规则或只会叫停的监控器取得更高的限时正确完成率，且不突破预定碰撞、误停和成本界限。正常选目标和异常恢复分别检验。若只在恢复上有增益，论文就只主张恢复。

值得保留的部分包括强类型技能接口、机载估计、在线完工自检、执行中改令和原速录像。低层技能可以有确定性的接触阶段机。需要禁止的是按测试任务、物体身份或故障名称预写正确答案。只有区分这两类逻辑，才有可能把可靠控制与开放任务决策分别验收。

## 2. 旧结果能证明多少

### P0　不用学习型中层和在线大脑，也能通过全部旧闭环场景

我保持 `three_layer_rua` 调度分支、底层控制、故障和裁判不变，显式选用 `System2Planner(mode="deterministic")`。只切换仓库的 [RuleSafetyBaseline](../experiments/rua_infra/system15/baseline.py#L25) 和 [ONNX 学习门控](../experiments/rua_infra/system15/vegaml_edge.py#L307)。每个组合跑一次，再用附录脚本复跑一次，均未联网。重复运行不增加独立场景数。两组各四局的汇总字段相同，以下给出终点，单位米。

| 旧场景 | 规则门控 + 恢复脚本 | 学习门控 + 恢复脚本 | 旧判定 |
|---|---|---|---|
| 正常 | (0.406, 0.002) | (0.406, 0.002) | 均通过 |
| 货舱松脱 | (0.811, −0.036) | (0.811, −0.036) | 均通过，均有 3 tick 未锁紧移动 |
| 60 mm 台阶 | (0.489, 0.004) | (0.489, 0.004) | 均通过 |
| 突发路障 | (0.053, 0.703) | (0.053, 0.703) | 均通过 |

原因之一在[三层分支 L171–192](../experiments/rua_infra/eval_closed_loop.py#L171)。调度器检查了取消和拒识，却没有把中层推荐的技能与降速等级用于正常选技和调速。一次处理后，`handled_fault` 还会阻止同局再次触发。即使离线技能选择满分，这组闭环实验也没有检验它。

这是对[旧 4/4](../experiments/rua_infra/artifacts/closed_loop_eval_report.json) 解释力的反例。它保留了底层学习策略，也保留了旧评测中的信息泄漏。不能据此断言两个门控在新任务上等效，也不能据此断定历史运行用了哪个后端。

| 已确认的问题 | 证据和影响 | V2 应怎样修 |
|---|---|---|
| 裁判让两个对手必败 | [eval_closed_loop.py L129–214](../experiments/rua_infra/eval_closed_loop.py#L129) 只有三层分支会设 `handled_fault=True`，台阶和路障却都要求该标志。旧表小脑走到 x=0.51 失败，三层 x=0.49 通过。路障局原目标向前 1.4 m，侧移 0.15 m 也可过关。 | 统一按外部目标、时限、碰撞和稳定性评分。是否叫醒大脑只是过程指标。把相同轨迹冠以不同方法名，分数必须相同。 |
| 比较对象被削弱 | [L154–169](../experiments/rua_infra/eval_closed_loop.py#L154) 的 `cot_polling` 是每 25 tick 查阈值、延迟 24 tick 后只能停车的规则。[旧测试](../experiments/rua_infra/tests/test_wave3_closed_loop.py#L50) 还把本方法必须赢写入断言。 | 将其标成延迟敏感性实验。真正的周期大脑基线应有相同工具和恢复权。CI 检查协议与可复现性，允许基线赢。 |
| 故障名进入策略 | [评测 L117–123、175–187](../experiments/rua_infra/eval_closed_loop.py#L117) 把场景名写进目标 ID 和唤醒原因。[规划器](../experiments/rua_infra/system2/planner.py#L273) 会把原因、快照和侧带一并发给在线模型。复测同一平地空图帧，只改原因字符串，离线规划就分别给出继续、绕行、换爬阶技能、重夹。 | 评测进程独占扰动、种子和标签。策略只能见到传感器推断出的事件，目标 ID 随机且不编码任务。 |
| 控制器能关掉故障 | [sai001_adapter.py L454–462](../experiments/rua_infra/adapters/sai001_adapter.py#L454) 收到重新夹紧指令会调用 `inject_unclamp_fault(False)`。复测在同一仿真时刻 0.0 s 开关已从真变假。这没有证明夹爪已夹紧。 | 瞬态松脱和持续故障分开测。由环境控制故障是否结束，执行器只能发物理命令。持续失效时应停稳、报告或另选方案。 |
| 调用记录可误导 | [planner.py L300–335](../experiments/rua_infra/system2/planner.py#L300) 失败后走脚本仍记 28 个生成 token。复测无模型也每次记 28。历史表三次也都是 28，缺少后端字段。另有 [Clef 适配器 L305–329](../experiments/rua_infra/system15/backends.py#L305) 在缺接口时丢弃前向结果，返回固定值。另一个 [CoT 适配器](../experiments/rua_infra/system15/backends.py#L397) 手填 0.92 或 0.08。 | 缺接口直接报告不可用，分别记实耗、估算、缺失与回退。禁止用常数算校准。现有[门控表](../experiments/rua_infra/artifacts/arena_benchmark_report.json)只列规则与本地网络，没有证据称 Clef 这条分支参与了该表。 |

**演示与科研证据也需拆开。** [搬运脚本](../experiments/rua_infra/run_pick_carry_place_mission.py#L191) 读物体真值并生成日志，[绕障段](../experiments/rua_infra/run_pick_carry_place_mission.py#L304) 收到真实门控事件后直接编排两个航点。`brain_log` 里的自然语言是程序写的。该任务有真实物理仿真、IK 和局部门控，不能把日志当大模型自主规划记录。[报告](../experiments/rua_infra/artifacts/pick_carry_place_report.json) 记 103.56 秒仿真，现有 MP4 为 649 帧、25 fps、25.96 秒。抓放段按 50 Hz 每 10 tick 取一帧，约 5 倍速，其他段倍率有别。以上证明呈现和评价存在误导风险，无法据此判断作者动机。

### P0　OOD 满分可以复现，未见故障识别能力仍无证据

复测使用[门控报告指明的数据](../experiments/rua_infra/artifacts/arena_benchmark_report.json)和对应 ONNX，未重新训练。按[采样代码](../experiments/rua_infra/colab/rollout_miner.py#L174)和元数据核对，训练、校准、测试分别有 96、32、32 个回合，每组都有相同的 8 种场景，连 `unseen_ood_combo` 都分别有 12、4、4 局。**3,040 行的 `y_ood` 与 `y_cancel` 全部相等。** 在这份数据上，识别何时停车就足以拿到 OOD 满分。

测试的 608 行中，344 行双路 RGB 在训练集逐字节出现过。再要求 24 维数值特征也完全相同，仍有 **287 行，占 47.2%**。这是按测试行计数，不能解读为 287 个独立事件。确定性仿真可自然产生重复，不能据此推定有人复制样本或网络只靠记忆。整回合切分仍不足以隔离场景族。

| 对同一批 608 行做推理干预 | 取消判断正确 | 误停 | 漏停 | 技能首选正确 | 旧 OOD F1 |
|---|---:|---:|---:|---:|---:|
| 原输入 | 608 | 0 | 0 | 608 | 1.000 |
| 双路图像置黑 | 605 | 3 | 0 | 298 | 0.895 |
| 两路图像配对打乱，保留遥测 | 536 | 58 | 14 | 475 | 0.872 |
| 打乱整行遥测，保留图像 | 377 | 131 | 100 | 244 | 0.575 |
| 仅将物体相对末端的 4 维特征替换为训练均值 | 552 | 34 | 22 | 558 | 0.894 |

置黑后技能选择明显变差，说明图像确实影响模型。去掉四维相对位置也改变了 56 次取消判断。干预可能产生物理上不一致的样本，只能测敏感性。要估计合规性能，须去掉特权通道、重新生成数据、重训并盲测。技能栏单算 top-1，区别于[旧表把“首选命中或集合包含”合并](../experiments/rua_infra/system15/arena_benchmark.py#L92)的口径。当前[模型](../experiments/rua_infra/system15/vegaml_edge.py#L35)是本地双图 CNN 加状态网络，确实读取两张图，但没有语言输入。[颜色均值](../experiments/rua_infra/system15/backends.py#L58)属于另一些适配器。计划把问题都归到颜色过拟合，证据不足。

## 3. V2 仍能走的捷径

### P0　“只传 ObservationFrame”无法保证没有真值

计划 L18、L22、L30、L67、L155、L250 的边界互相冲突。最关键的是每个数从哪里来、能到达哪里。现有三条通路都可以绕过上层关键词检查。

| 通路 | 现状 | 主实验要求 |
|---|---|---|
| 物体和接触 | [适配器 L525–578](../experiments/rua_infra/adapters/sai001_adapter.py#L525) 按指定物体 ID 过滤接触，直接算三维位置和入舱状态。[导出 L1028–1047](../experiments/rua_infra/adapters/sai001_adapter.py#L1028) 的 `cargo_secured` 还读故障开关。[特征 L40–89](../experiments/rua_infra/colab/rollout_miner.py#L40) 把相对物体误差等送给网络。 | 接触传感器不得自动知道碰到哪个物体。用实装或明确建模的夹爪、夹垫信号和视觉轨迹估计身份与锁定。目标缺失要显式报未知。 |
| 地形和底座 | [场景 L276–296、338–374](../experiments/rua_infra/adapters/sai001_arena.py#L276) 从至少 2 m 高处向下只扫地形组，还加密扫描。[底层 L784–848、921–937](../experiments/rua_infra/adapters/sai001_adapter.py#L784) 将高度交给策略及悬挂。[反馈 L498–518](../experiments/rua_infra/adapters/sai001_adapter.py#L498) 用真位姿算残差。 | 由机载深度、编码器和里程计估计同维地形与位姿，记录遮挡、时戳、漂移和无效区域。先验证冻结 PPO 在换观测后能否工作。若仍用原扫描，单列“底层特权”条件。 |
| 跨机型语义 | [Goose 桥 L98–114](../experiments/rua_infra/adapters/goose_v3_bridge.py#L98) 将喙接触映射成已入舱、已锁定、两侧各 1 N，并用末端位置代替物体位置。[V3 ABI §6.7](../Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/V3_ABI_SPEC.md#L183) 使用喙偏航和弧度开口，计划 L134–143 使用腕滚转和米制开口。 | 保留共用意图，分机型声明能力、单位、坐标系和缺失值。先测适配正确性，再做冻结中层的跨机体验证。协议可解析不足以声称 1:1 迁移。 |

建议拆成三个进程。环境进程负责物理和扰动，策略进程只收白名单传感器消息并发有界指令，独立裁判只读真值和动作日志。生成标签时可用训练集真值，评测时禁止未来帧、物体身份、故障开关、场景名和裁判结论回流。用机身模型结合估计状态算 FK、IK 和重力补偿是合理的。`mj_ray` 若严格模拟随身传感器的安装、视场、遮挡与误差也可以使用。检查其观测模型比检查函数名更重要。

**验收建议**　在锁定历史、随机性和缓存后，回放相同合法消息，改隐藏物体、场景标签或故障表，策略请求与决策应不变。反过来，固定场景只换“蓝罐”与“同色杯”，再固定指令交换两者位置，执行目标应相应改变。给裁判注入误报成功、抓错物、短暂经过托盘、未松爪、持续故障和中途改令后旧计划迟到等反例。任何一条能冒充成功，就阻断正式评测。

### P1　五秒、硬件与实时性要分别举证

1. **统一计时。** 计划 L9 指抓放 4.5–6.0 s，L21 指抓取加锁，L184 把 4.8–6.0 s 写成“实测”，L257 又允许入舱 6.5 s、卸载 5.5 s。两段上限合计 12 s，尚未计搜索和运输。在本次材料中找不到支持“实测”的 V2 轨迹。建议只将五秒定义为已停靠、收到有效目标到物体入舱、夹持稳定且手臂让开的局部目标。另报卸载到松爪静止、指令到终局的全时长、失败与超时占比、成功条件下的 P50/P95 和全样本限时成功率。不能对比新峰值与旧均速来算提速。
2. **有实际几何反例。** 当前 [Sai001 模型清单](../../Sai_Robots/robots/Sai_Agent_001/models/full/robot.json) 的 `open_gap_m` 为 0.164，单侧 `slider_stroke_m` 为 0.067。两侧合到底的名义间隙为 **164 − 2 × 67 = 30 mm**。若接触处沿夹紧方向只有 18 或 22 mm，按此模型无法保证两侧同时压紧。杆件可旋转换向，细圆柱未必可行。应把可抓、可入舱、可锁、可直接持物搬运分别建模。直接持物能力未验证时，正确行为可以是拒接或请求帮助。清单还注明自碰撞、相机投影、接触力和舵机响应等限制。
3. **分开额定与极限。** 若具体料号是 [飞特 ST-3215-C018，厂商手册](https://www.feetechrc.com/Data/feetechrc/upload/file/20240706/2024%E9%A3%9E%E7%89%B9%E5%AE%A3%E4%BC%A0%E5%86%8C.pdf#page=9)，12 V 下最高 45 rpm 约 4.71 rad/s，额定 10 kgf·cm 约 0.98 N·m，堵转 30 kgf·cm 约 2.94 N·m。两个峰值不能作为可同时持续达到的工作点。旧[仿真控制 L945–967](../experiments/rua_infra/adapters/sai001_adapter.py#L945) 已裁剪输出，事后检查上限可能只是在验证裁剪。应测带载速度、饱和占时、跟踪误差、电压、电流、温升和制停距离。核实具体舵机与标定后才能声称真机可行。[MuJoCo 的 actuator_force](https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html) 是执行器空间力，不能直接当已标定电流或抓对物体的证据。
4. **运动可行性要单测。** [TOPP-RA](https://arxiv.org/abs/1707.07239) 解给定路径的时间参数化，五个节点和限速本身不能保证中间扫过的体积无碰撞。[HiWET 原论文](https://arxiv.org/abs/2602.06341) 用分层强化学习和运动学先验，仓库 [DLS-IK](../experiments/goose_v03_ppo/v3/wbc/ik.py#L269) 可称受其启发。对称圆柱的水平 PCA 主轴不稳定，杯柄和遮挡会偏移质心。需输出多个带置信度的候选，联合停靠角、可达性、载荷、碰撞和视野筛选。单独测试 0.28 m 台面、不可达、桌沿与狭窄空间，L257 的两种高度不足以覆盖承诺。
5. **真时间从采集算到动作生效。** [旧循环](../experiments/rua_infra/eval_closed_loop.py#L134) 每步续租并同步等规划，[看门狗](../experiments/rua_infra/adapters/sai001_adapter.py#L900) 只看仿真时间。阻塞时仿真也会停。独立物理循环要继续运行，命令带版本、采集时间和截止时间，失联由本地控制器保持或制动。记录图像年龄、事件到实际减速及停稳的 P50/P95/P99、错过截止比例和墙钟实时率。10 Hz 的采样间隔本身就是 100 ms。[ROS 2 取消请求](https://design.ros2.org/articles/actions.html) 被接受仍有取消过程。`SAFE_HOLD` 要分别验证接触、带载、伸臂和坡面状态，不能靠一个枚举证明安全。
6. **核算全部推理。** 计划 L207–208 与 L231 须区分在线 VLM 定位、独立检测器和规划器。分别报各自调用、输入输出 token、端到端时延与成本。`require_live_vlm` 应记录请求与图像摘要、模型版本、原始回应、解析结果、执行回执与实际用量，异常不能静默退回脚本。[当前历史 L279–322](../experiments/rua_infra/system2/planner.py#L279) 只回填文本摘要和重新序列化的原语，未保留原多模态前缀。[vLLM 缓存依赖相同前缀与多模态输入](https://docs.vllm.ai/en/latest/design/prefix_caching/)，须实测命中和首 token 时延。HTTP 接口本身不能推导缓存全失效，启用参数也不能证明命中。`rua.md` 中的固定时延、显存和“90%”宜降为待验证假设。[OpenJev-2 模型卡](https://huggingface.co/openjev/OpenJev-2) 也明确区分并发整套耗时与单请求时延。

### P1　分清分布外样本、危险状态和拒绝决策

`α=0.05` 在普通 split conformal 假设下约束的是**可交换样本上的边际覆盖率**。它不能推出遇到新物体能识别 95%、连续运行整局安全或取消概率已校准。参见[保形预测教程 §1](https://arxiv.org/pdf/2107.07511)、[非可交换条件](https://arxiv.org/abs/2202.13415)与机器人任务级设计 [KnowNo](https://arxiv.org/abs/2307.01928)。

[旧实现 L240–260](../experiments/rua_infra/system15/vegaml_edge.py#L240) 在同一批数据上选温度和技能集合阈值，[L360–372](../experiments/rua_infra/system15/vegaml_edge.py#L360) 会用首选填回空集，并令取消触发拒识。建议按独立场景或任务回合拆分训练、调参、保形校准、封存测试。若主张整局覆盖，须定义整局评分和对应校准单位。独立报告原集合覆盖率、集合大小与空集率，风险预测的可靠性与误停漏停，以及拒识率和接受后错误率。专门加入“新但安全”“熟悉但危险”“观测不足但可再看”的样本。真实分布偏移只报告实测效果和区间。

## 4. 把 Level 1.5 做成能被检验的研究对象

最接近的 [FlashRUA v4](https://arxiv.org/html/2612.13580v4) 已有动作队列、本体反馈、视觉中断和可选 VLA 原语。[RoC](https://arxiv.org/html/2611.26341v1) 已经学习执行进度并按事件唤醒上层，[SEER](https://arxiv.org/html/2612.09158v1) 用状态估计和谓词就可触发重规划。[相关工作对照](rua_v2_related_work.md)还列出了三层真机、执行桥和失败处置先例。因此“首次三层、零输出 token、没有演示、接上 ROS 2”都不宜作为主要创新。**值得验证的差异是，中层能否根据机身当前能力，在出现失败之前选出更可行的具体目标，并在扰动后决定哪种介入值得做。**

### 一个最小闭环

| 模块 | 输入与输出 | 责任和可检查的证据 |
|---|---|---|
| System 2 | 人类语言和必要观测 → 目标描述、关系、禁区、约束、成功条件和任务版本 | “把桌上蓝罐放进绿盘，别碰旁边杯子”。保留多种执行方式，不能事先把唯一正确位姿和恢复顺序交给中层。 |
| 共享感知与几何 | 双路 RGB-D、编码器、里程计 → 带时间、置信度的物体轨迹和多组停靠、抓取与摆放候选 | 候选包含误检和不可达项。报告至少存在一个可解候选的比例及候选数，所有对照使用同一生成器。 |
| Level 1.5 | 意图、最近一段观测、动作历史、当前技能反馈、机身能力、候选 → 目标绑定、技能和局部参数，或继续、重看、修正、请求重规划、拒绝 | 每轮单次前向给候选评分。记录候选集、选中项、被否决原因、实际下发的目标。正常任务也经过此选择，不能只在失败时打分。 |
| System 1 | 经校验的相对航点、姿态和末端目标 → 冻结 PPO、IK、伺服与本地保护 → 执行残差与接触证据 | 统一仲裁，硬保护可否决任何层的动作。每次动作标明来自何种控制器。旧 Sai001 [抓取腿部是解析参考](../experiments/rua_infra/adapters/sai001_adapter.py#L611)，[载货爬行是独立 MLP](../experiments/rua_infra/adapters/sai001_adapter.py#L58)，不能笼统写成全程全身 PPO。 |

第一版可以用冻结视觉语言编码器、短时序特征和轻量候选评分头。**监督信号来自执行后果。** 从训练场景的同一决策点保存物理、控制器、策略记忆、队列与随机状态，用相同剩余预算分叉跑多个选择，包括继续、改停靠角、重观测、换抓取、保持后唤醒。固定后续策略和时域，记录是否按意图成功、违规、耗时、调用数。用真实分支结果训练成功与风险预测、时间回归和候选排序。避免用人工阈值生成唯一正确技能后再让网络复述。高成本分支可抽样，报告覆盖与不确定性。训练集允许裁判离线标注，测试时只执行被选分支，不得偷跑其它分支选答案。没有观测能区分的情形，应允许主动看、询问或拒绝。

例如，在预先验证蓝罐能入舱的场景里，换成同样能抓起却可能锁不住的细杆。应考察中层会不会改姿态、选择已验证的另一种运输技能或报告不可行。换回同一个罐、同一场景，只把绿盘改为灰盘，就应改变放置目标。若底层一直拿着物体真值或 `grasp_and_stow` 内部已经替它选完，实验就失去了要测的能力。

### 最小实验矩阵与判负标准

1. **固定两端，先比较中间。** A 组用大脑直发加共享几何，B 组用带记忆的规则和谓词触发，C 组只学进度、停机与唤醒，D 组再学习正常选目标和局部修正。对 B–D 固定意图格式、观测、候选、底层、硬保护、恢复权限和预算。A 单列为整系统直连基线。另做真实周期 VLM、同预算小型 VLA 中层或动作模仿对照，披露训练资源。未做公平 VLA 对照，结论限定为中层消融。涉及论文方法的简化版标成“受其启发”。
2. **先看正常执行是否依赖中层。** 同场景换指令、同指令换物体位置、同目标换载荷或可达性。仅在仿真中旁路中层、在同阶段合法候选间打乱其输出、屏蔽语言或历史。比较发出的目标、执行器实际接受的目标、动作和得分。变化只到日志为止就说明被旁路。若动作变而成功率不变，尚未证明有益。参考[路点干预实验](https://arxiv.org/html/2609.30833v1)。
3. **再看恢复是否有净收益。** 对正常片段、故障前后和漏报片段独立取样，在独立评测中从相同快照分叉。报告从失败救回多少、把本可成功的任务打断多少、干预是否太迟。预测准不等于救得回来。参考 [RESCUE](https://arxiv.org/abs/2610.13516)。
4. **封存未见因素。** 把新 seed 同分布、新几何或资产族、新语言关系或任务图、新布局拓扑、训练未出现的故障和联合偏移分别列表。留出资产源、生成模板和故障机制，跨集合检查重复并冻结提示词、阈值、模型与评测清单。加入目标缺失、歧义、不可行和指令撤销。零样本只指本项目训练和调参未见的因素。可参考 [LIBERO-PRO](https://arxiv.org/abs/2510.03827)。单一取放图最多支持该任务族内的泛化。
5. **独立终局判分。** 任务生成时封存语义和目标身份，判分看指定物体是否在正确支撑区、无夹持且持续静止、无禁碰、满足顺序并在限时内。检测“到错盘、错物、掉落、停着不动却自报成功”。VLM 自检只供在线纠错。可行任务中的拒绝、超时、崩溃和人工接管计入分母。无解与歧义任务另报正确拒绝和澄清率。全部尝试保留，报告首次成功、预算内成功和重试次数。
6. **允许论文假设失败。** 主指标为同一批可行场景的限时正确完成率配对差，按房间或任务族聚类给 95% 区间，同时报告安全、耗时、干预和算力。先用开发集确定最小有用提升、安全非劣界、比较对象、统计功效和多训练种子数，再封存盲测。20 个种子只作先导。若仅有 20 个独立二元试验，16 次成功的 Wilson 95% 区间约 58.4%–91.9%。同房间多条指令不自动独立。区间过宽报告证据不足。若强规则达到相当水平、差异仅来自调用更多大脑或改进底层，停止宣称学习桥带来了收益。

## 5. 建议的投入顺序与三项决策

| 阶段 | 最小交付 | 哪种结果应改变方向 |
|---|---|---|
| 先修评测 | 独立裁判、输入来源表、去泄漏、可复现回放、无模型和强规则基线 | 去掉俯视高度后冻结底层无法走稳，优先补机载状态估计或重训该底层，重新冻结全部对照。 |
| 先做小规模分叉 | 同场景双候选、两类指令、可行与不可行操作、可恢复与持续故障，先只测停靠和抓取选择 | 如果共享候选里几乎从来没有正确选项，先修感知和技能。若永远只有一个可行选项，换能区分策略的任务。 |
| 验证中层后再扩展 | 预注册盲测、新资产与新任务图、真实在线模型、控制时间与带载边界 | 若只在固定房间有效，限定为仿真域内结论。跨机体、真机与五秒性能各自独立验收。 |

对计划 L48–55，首轮只接**一个固定版本的在线后端**。本地能满足显存和时延就用本地，否则用单一隔离云端，记录网络时间并保证物理循环不断。程序几何用于开发，封存独立网格和任务模板用于盲测。先用中英文文本，语音另测转写错误。五秒可保留为并行工程目标。最先要回答的问题是，**在同一局里换掉 Level 1.5，机器人会不会作出不同且更好的决定。**

## 附录　复测方法

本轮只在内存中做干预，未重训，未重写原报告。工作树基准为 `108d66b3`，本次审阅的 `experiments/rua_infra` 和 `Docs/rua.md` 在复测时未被该提交跟踪，单独记录 SHA-256 便于识别快照。附件的 SHA-256 为 `b91d9a2fea43b54e78f6c4ace16505040853cedaba19e4a903a6f9a50d66e6f8`。

| 文件 | SHA-256 |
|---|---|
| `eval_closed_loop.py` | `b423afbe91b9eed78e5699597bfe88aea2628b601dc3f54b8fd99db18ede0435` |
| `system15/vegaml_edge.py` | `bab8500fb60fe5a20721111319405acf814c0be9f0e26d527e2562fa2c82a942` |
| `system2/planner.py` | `4a2d361169d791875f547918167b241607e043183a479519514e2e4f8ad4f344` |
| `adapters/sai001_adapter.py` | `6a80ce7e3e92c8af00882bad50f35ade6773852826ee8fedbc7a93714ea83c96` |
| `sai001_rollouts.npz` | `558dda0b853498af417a20b551d1c935129dc2d917c0e44b8d9fbef2a4997950` |
| `sai001_rollouts_meta.jsonl` | `b59adf8e7add136da09fce47d5d7d5ce55e378be79f1b984805ca3891b7d9015` |
| `vegaml_sys15_edge.onnx` | `68bfaa5bc055e5f0f38bd4651c42fd062e4e904337c271b629d7b860d3ef0132` |
| `vegaml_cal.json` | `01b4aec2535919365db2d954df0eb650c7bd96d20bf6bd67436d68a7af44cbe0` |

在仓库根目录使用原有 `sailab-sim312` 解释器，Python 3.12.14、NumPy 2.3.1、ONNX Runtime 1.26.0、MuJoCo 3.15.0，`OMP_NUM_THREADS=1`。三个代码块可各自独立运行。闭环依赖相邻 Sai_Robots 仓库和现有仿真渲染环境。复用原试验函数的模型加载设置。复测不调用会覆盖报告的 `run_closed_loop_matrix`。视频时长用 `ffprobe -v error -show_entries stream=nb_frames,avg_frame_rate,duration -of json experiments/rua_infra/artifacts/pick_carry_place_rua_mission.mp4` 读取。

<details>
<summary>复查数据、标签与输入敏感性</summary>

```python
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from experiments.rua_infra.system15.vegaml_edge import VegaMLConformalBackend
from experiments.rua_infra.colab.rollout_miner import extract_numeric_state_features
from experiments.rua_infra.core.protocol import CargoManipSideband, RuaSystem15Snapshot

root = Path("experiments/rua_infra")
data, art = root/"data/rollouts_v2", root/"artifacts"
npz, meta = data/"sai001_rollouts.npz", data/"sai001_rollouts_meta.jsonl"
onnx, cal = art/"vegaml_sys15_edge.onnx", art/"vegaml_cal.json"
for path in (npz, meta, onnx, cal):
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
with np.load(npz) as f:
    d = {k:f[k] for k in f.files}
rows = [json.loads(s) for s in meta.read_text(encoding="utf8").splitlines()]
train, calibration, test = [np.flatnonzero(d["splits"] == i) for i in range(3)]
for name, idx in zip(("train","cal","test"),(train,calibration,test)):
    assert all(rows[i]["split"] == name for i in idx)
    cases = {(rows[i]["scenario"],rows[i]["episode"]) for i in idx}
    print(name, len(idx), len(cases), sorted(Counter(s for s,e in cases).items()))
print("equal labels", np.sum(d["y_cancel"] == d["y_ood"]), len(rows))
feats = np.stack([extract_numeric_state_features(
    RuaSystem15Snapshot(**r["snapshot"]).to_dict(),
    CargoManipSideband(**r["sideband"]).to_dict()) for r in rows])
assert np.array_equal(feats,d["num_feats"])
for cols in (("main_rgb","wrist_rgb"), ("main_rgb","wrist_rgb","num_feats")):
    def key(i):
        return hashlib.sha256(b"".join(d[k][i].tobytes() for k in cols)).digest()
    seen = {key(i) for i in train}
    print(cols, "test rows also in train", sum(key(i) in seen for i in test))

be = VegaMLConformalBackend(onnx, cal)
m,w,x = (d[k][test] for k in ("main_rgb","wrist_rgb","num_feats"))
yc,yo,ys = (d[k][test] for k in ("y_cancel","y_ood","y_skill"))
def evaluate(name, a, b, c):
    out = [be.predict_raw(i,j,k) for i,j,k in zip(a,b,c)]
    pc = np.array([r.should_cancel for r in out])
    po = np.array([r.ood_abstain for r in out])
    ps = np.array([be.skill_classes.index(r.recommended_skill) for r in out])
    f1 = 2*(po*yo).sum()/(po.sum()+yo.sum())
    print(name, "correct, false stop, miss, skill top1, OOD F1",
          (pc==yc).sum(), (pc & (yc==0)).sum(), (~pc & (yc==1)).sum(),
          (ps==ys).sum(), round(f1,5))

p = np.random.default_rng(42).permutation(len(test))
evaluate("full", m,w,x)
evaluate("black", 0*m,0*w,x)
evaluate("shuffle images", m[p],w[p],x)
evaluate("shuffle telemetry", m,w,x[p])
masked = x.copy()
masked[:,20:24] = np.asarray(be.feat_mean).ravel()[20:24]
evaluate("mean item delta", m,w,masked)
```

</details>

<details>
<summary>规则和学习门控的同场闭环试验</summary>

```python
from pathlib import Path
from experiments.rua_infra.eval_closed_loop import run_single_closed_loop_trial, System2Planner
from experiments.rua_infra.system15.vegaml_edge import VegaMLConformalBackend
from experiments.rua_infra.system15.baseline import RuleSafetyBaseline

art = Path("experiments/rua_infra/artifacts")
learned = VegaMLConformalBackend(art/"vegaml_sys15_edge.onnx", art/"vegaml_cal.json")
for gate in (RuleSafetyBaseline(), learned):
    planner = System2Planner(mode="deterministic")
    for case in ("nominal","fault_unclamp","fault_riser_60mm","fault_roadblock"):
        row = run_single_closed_loop_trial(mode="three_layer_rua", scenario=case,
                                           vegaml=gate, planner=planner)
        print(gate.name, row, planner.last_plan.backend_used if planner.last_plan else None)
```

</details>

<details>
<summary>同帧改原因与故障开关试验</summary>

```python
from experiments.rua_infra.core import ObservationFrame, RuaSystem15Snapshot, WakeupEvent, ActionGoal
from experiments.rua_infra.system2 import System2Planner
from experiments.rua_infra.adapters import Sai001Adapter, ArenaConfig
from experiments.rua_infra.colab.rollout_miner import seat_cargo_in_bay

state = RuaSystem15Snapshot(tick_seq=10, sim_time_s=0.2, terrain_summary={
    "ahead_max_step_m":0.0, "ahead_min_drop_m":0.0, "slope_deg":0.0, "extero_valid":True})
f = ObservationFrame(seq=1, tick_seq=10, sim_time_s=0.2, wall_ts_ms=1,
                     main_rgb=None, wrist_rgb=None, snapshot=state)
for reason in ("neutral","fault_roadblock","fault_riser_60mm","fault_unclamp"):
    event = WakeupEvent(event_id=1, trigger_kind="OOD_ABSTAIN", reason=reason, frame=f)
    result = System2Planner(mode="deterministic").plan_on_wakeup(event)
    print(reason, result.raw_text, result.completion_tokens_est)
a = Sai001Adapter(arena_config=ArenaConfig(preset="flat"), enable_cameras=False,
                  verify_hashes=False)
try:
    a.reset()
    seat_cargo_in_bay(a)
    a.arena.inject_unclamp_fault(True)
    print("fault before", a.arena.unclamp_fault_active, a.data.time)
    a.send_goal(ActionGoal(skill="pickup_and_clamp",reclamp_only=True))
    print("fault after", a.arena.unclamp_fault_active, a.data.time)
finally:
    a.close()
```

</details>
