# Dollhouse Robotics SuperGPC 深度工程评估报告（面向 Sai_Labs）

- **文档路径**：`Docs/SUPER_GPC_EVALUATION.md`
- **评估日期**：2026-12-23
- **作者**：Sai_Labs 机器人架构研究组（`@supergpc-research`）
- **评估对象**：Dollhouse Robotics **SuperGPC**（开源代码 `DollhouseRobotics/super-gpc`、权重 `dollhouserobotics/G1-25-DOF-GPC`、技术报告与上游论文 `SuperMimic` / `GPC`）
- **本机与算力基线**：本地 AMD Ryzen AI Max+ 395（Strix Halo，Win11 + WSL2，仅运行仿真与 `ort` CPU ONNX 推理，不做本地 RL 训练）+ Google Colab（当前余额约 **`2,417 CU`**，可用 `T4 / L4 / A100-40GB`）

---

## 执行摘要与核心裁决（TL;DR）

**SuperGPC** 是 Dollhouse Robotics 在 **MJLab（MuJoCo Warp）** 上对 **GPC（Generative Pretrained Controllers，`arXiv:2606.29148`，SIGGRAPH 2026）** 与 **SuperMimic（单可微世界模型全身跟踪，`arXiv:2610.28480`，CoRL Oral）** 的工程融合实现。它将传统需要多卡集群跑约 8.5 天的人形机器人“运动跟踪离散化 $\rightarrow$ 自回归运动基座先验 $\rightarrow$ 轻量级任务适配器（CoLA）”三阶段训练流程，压缩到了 **单张消费级 RTX 5090 上约 30 小时（`16.8h + 12.2h + 0.77h`）**，并以 **Apache-2.0** 协议开源了训练代码与 **Unitree G1（25-DoF）** 的预训练 ONNX 权重。

但站在 Sai_Labs 的真实代码库（`Bevy_Sim2Sim` Bevy `0.20.1` + C++ Jolt `5.6.0` 土方微世界、`Goose V0.3R3` 冻结 `458-D -> 18-D` 四技能感知 PPO 小脑，以及 `ADR_RUA_ARCHITECTURE.md` / `Docs/rua_v2_neo.md` 三层 RUA 架构与“优先复用、不新增数据与训练预算”原则）视角，**SuperGPC 并不是一套可跨形态通吃的“免数据通用小脑”，而是一套高度依赖 56 小时人类动捕（BONES-SEED）且当前完全盲视（无地形高程外感知）的人形运动先验蒸馏管线**。

### 三条产品/技术线明确裁决与优先级排序

| 优先级 | 赛道 | 评估结论 | Colab CU 预算 | 工程周期 | 一句话核心依据 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **P0（当前主线）** | **Track B — Goose V0.3R3（18-DoF 双足鸟主线）** | **明确否决替换（No-Go on Replacement）**<br>保留现有 4 技能感知 PPO 小脑；仅在研究待办中**选择性借鉴（Selective-Adopt）**其训练卫生经验与 SuperMimic 短视界可微动力学思想 | **`0 CU`**（维持现状）<br>*（若未来选做 4-Teacher 单前向蒸馏仅需 `25–60 CU`）* | **`0 天`** | 零鸟类 56h 动捕、SuperGPC 纯平地盲视丢失 `17×11` 土方/台阶外感知、随机 Token 采样破坏 `HiWET` 确定性上身 6-DoF 喙部毫米级抓取与静音喙安全硬约束，且 CPU 推理开销放大约 `80×`。 |
| **P1（远期新形态）** | **Track C — 未来 Erectus / Gorilla 与 RUA 融合** | **按形态分化采纳（Selective-Adopt）**：<br>• **Erectus（直立类人）**：条件性采纳（作为 Layer 1 小脑底座 + CoLA 映射 `SkillRegistry`）<br>• **Gorilla（指节行走灵长类）**：否决 56h GPT 先验，仅采纳小规模美术片段 + SuperMimic/AMP | • CoLA 微调：**`30–60 CU`/技能**<br>• Erectus 全流程重训：**`700–1,200 CU`**<br>• Gorilla（AMP+PPO）：**`150–300 CU`** | **`2–3 周`**<br>（待 RUA V2 闭环验收后） | GPC 严格属于 **Layer 1（50 Hz 连续运动小脑）**，绝不能越界充当 System 1.5/2；Erectus 可借力人类动捕先验获得高拟真角色待机/步态，但必须补齐 `17×11` 高程感知、商用合规动捕与 `SAFE_HOLD` 零温确定性门控；Gorilla 缺乏 56h 四足指节动捕。 |
| **P2（低成本沙盒）** | **Track A — `Bevy_Sim2Sim` 中的 G1 人形场景** | **低优可选预研（Selective-Adopt / Deferred PoC）**<br>绝不可零代码直替现有 ONNX，但可写薄适配层复用现成 Apache-2.0 权重做 0 训练成本人形 NPC 验证 | **`0 CU`**<br>（直接复用 HF 预训练 ONNX，本机 395 CPU 推理） | • Rapier 旧桩验证：**`2–3 人天`**<br>• 迁入 Jolt 5.6.0 沙盒：**`5–7 人天`** | `Bevy_Sim2Sim` 现有 G1 为 `43` 关节 USD（`HomiePolicy` `516->15` / `AgilePolicy` `80+LSTM->12`，均带 SHA-256 锁死且跑在 Rapier 诊断场景），与 `G1-25-DOF-GPC` 全身 25 关节契约完全不同；但写 ~400 行 Rust 关节重映射与锁腕适配层即可零算力体验。 |

---

## 1. 信息源核查与事实透明度声明

本报告严格基于以下一手公开源与本地只读代码库交叉核查撰写，绝不伪造未公开算子或实测数字：

1. **官方技术博文**：Dollhouse Robotics, *"SuperGPC: training a humanoid autoregressive motion policy fast, on one GPU"*（`dollhouserobots.com/posts/super-gpc`，2026 年 11 月）。
2. **开源训练仓库**：`github.com/DollhouseRobotics/super-gpc`（Apache-2.0，基于 `MJLab` + `MuJoCo Warp`，面向 Dollhouse 定制 27 执行器 G1 及通用 G1 配置）与配套清洗清单 `bones-seed-tpose-trims`。
3. **开源模型仓库**：`huggingface.co/dollhouserobotics/G1-25-DOF-GPC`（Apache-2.0，包含 Stage 1 Tracker、Stage 2 Generative Prior、Joystick CoLA 与 Get-down CoLA 的检查点、`config.json` 与导出 ONNX）。
4. **上游核心论文**：
   - **GPC**：Yi Shi, Yifeng Jiang, Chen Tessler, Xue Bin Peng（SFU & NVIDIA）, *"GPC: Large-Scale Generative Pretraining for Transferable Motor Control"*, SIGGRAPH 2026, `arXiv:2606.29148`。
   - **SuperMimic**：Qiayuan Liao, Yiyang Shao, Junfeng Long, Kevin Zakka, Roberto Horowitz, Pieter Abbeel, Koushil Sreenath（UC Berkeley）, *"SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model"*, CoRL Oral, `arXiv:2610.28480`。
5. **本地 Sai_Labs 代码与架构真值（只读核查）**：
   - 架构与协议：`README.md`、`Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/ADR_RUA_ARCHITECTURE.md`、`V3_ABI_SPEC.md`、`Docs/rua.md`、`Docs/rua_v2_neo.md`、`Docs/rua_v2_related_work.md`。
   - Rust 仿真与推理栈：`Bevy_Sim2Sim/Cargo.toml`（Bevy `=0.20.1`、`ort = 2.0.0-rc.13` `api-26`、Rapier `=0.35.3` + C++ Jolt `5.6.0` `crates/modules/jolt_physics`）、`crates/modules/robot/src/g1/{contract,definition,policy,agile}.rs`、`crates/modules/robot/src/goose/v3_policy.rs`。
   - Goose V3 训练与算力收据：`experiments/goose_v03_ppo/v3/common/ppo_v3.py`、`Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/{wave8_a100_pack_summary,wave9_l4_pack_summary}.json`。

> **核查边界声明（未直接拉取二进制文件项）**：本次评估未向本地工作区下载 `dollhouserobotics/G1-25-DOF-GPC` 仓库内的原始二进制 `.onnx` 权重文件，因此未用 Netron 逐字节读取其内部 ONNX 输入/输出张量精确命名（如输入名是 `obs` 还是 `proprio_history`）以及其随机采样算子（Nucleus Sampling 是否固化在图内或由外部/温度参数控制）；同时，Dollhouse 官方未发布在 AMD Ryzen AI Max+ 395 上的实测延迟表，下文第 2.4 节中的 Strix Halo 395 推理耗时基于**已核实的网络精确超参数（3 层、宽 1024、8 头、单步 4 Token 自回归）严格按参数量与 FLOPs 推导**，并对照本地 `ort` 实测基线给出保守区间。

---

## 2. SuperGPC 架构深度拆解（Architecture Breakdown）

### 2.1 三阶段流水线与单卡 30 小时加速本质

原始 SIGGRAPH **GPC（`arXiv:2606.29148`）** 提出了将大语言模型“大规模离散 Token 自回归预训练 + 参数高效微调”引入物理角色控制的范式，但其 Stage 1 采用无模型 PPO 在数百小时动捕上联合训练 FSQ 量化器与跟踪器，计算代价极高（多卡集群数天至数周）。**SuperGPC** 的核心工程贡献是将 **SuperMimic（`arXiv:2610.28480`）** 的单可微世界模型（Differentiable World Model）折叠进 GPC 的 Stage 1，并对 Stage 2 与 Stage 3 进行了单卡吞吐与稀疏奖励重构：

```mermaid
flowchart LR
    subgraph S1["Stage 1: SuperMimic 跟踪器 + FSQ 离散化 (~16.8h @ 1x RTX 5090)"]
        Ref["未来参考动捕片段<br>(56h BONES-SEED)"] --> Enc["Reference Encoder<br>(部署时丢弃)"]
        Prop1["本体观测 s_t"] --> Enc
        Enc --> FSQ["FSQ 离散瓶颈<br>16 标量 × 7 级<br>(每步分为 4 个运动 Token)"]
        FSQ --> Dec["Sensor-Conditioned<br>Action Decoder"]
        Prop1 --> Dec
        Dec --> Act1["25/27-D 关节 PD 目标"]
        Act1 <-->|"短视界想象展开 + BPTT 解析梯度"| WM["可微刚体/接触动力学世界模型<br>(由 MJWarp 真实交互在线拟合)"]
    end

    subgraph S2["Stage 2: 自回归运动基座先验 (~12.2h @ 1x RTX 5090)"]
        Hist["最近 ~10 帧本体滑动窗口"] --> GPT["因果 Transformer 先验<br>Width=1024, Layers=3, Heads=8"]
        GPT -->|"单 20ms 控制步内<br>串行自回归生成 4 个 Token"| Codes["4 个分组 FSQ Token<br>t1 -> t2 -> t3 -> t4"]
        Codes --> FrozenDec["冻结的 Stage 1<br>Action Decoder"]
    end

    subgraph S3["Stage 3: CoLA 任务适配器 (~46min @ 1x RTX 5090)"]
        Cmd["任务指令<br>(Joystick 速度/朝向/注视<br>或 Get-down 躺倒指令)"] --> FiLM["FiLM 特征线性调制 +<br>DoRA 低秩权重分解 (<1% 参数)"]
        FiLM -.->|"注入冻结的 Stage 2 GPT"| GPT
        FrozenDec -->|"MJWarp 200Hz 物理 / 50Hz PPO"| TaskOut["下游任务关节目标"]
    end
```

各阶段单卡加速前后对比（数据源：`dollhouserobots.com/posts/super-gpc`）：

| 训练阶段 | 传统多卡基线耗时 | SuperGPC（单张 RTX 5090） | 加速比 / 关键加速机制 |
| :--- | :--- | :--- | :--- |
| **Stage 1（Motion Tracker + FSQ）** | `~132 小时`（4× GPU，约 `528 GPU-h`） | **`~16.8 小时`** | 墙钟 **`~7.9×`**（算力约 `31×`）：用 SuperMimic 可微世界模型短视界 BPTT 解析梯度替代高方差无模型 PPO，辅以 CQ 配方（接触奖励、策略 EMA、探针采样）。 |
| **Stage 2（Autoregressive Prior）** | `~260 GPU-h`（4× GPU 并行） | **`~12.2 小时`** | 算力 **`~21×`**（墙钟 `5.3×`）：冻结 Stage 1 重新采集专家 Rollout，在分组 FSQ Token 上以交叉熵训练 3 层宽 1024 Transformer。 |
| **Stage 3（CoLA 下游任务微调）** | `~6.1 小时`（Joystick 基线） | **`~46 分钟（0.77 h）`** | 墙钟 **`~8×`**：冻结基座先验与解码器，仅用 PPO + 改进稀疏奖励训练 **CoLA（DoRA + FiLM）** 适配器。 |
| **全流程合计** | **约 8.5 天（~203+ 墙钟小时）** | **约 29.8 小时（单卡 5090）** | 单张高端消费卡 1.25 天跑通完整人形运动基座。 |

### 2.2 核心模块数学与工程机制

1. **FSQ 离散运动词表（`16 scalars × 7 levels` $\rightarrow$ `4 tokens / 20 ms`）**：
   - 摒弃易发生码本坍缩（Codebook Collapse）和需要额外承诺损失（Commitment Loss）的 VQ-VAE，采用无查表（Look-up-free）的 **有限标量量化（FSQ）**：将 Stage 1 编码器输出的连续隐向量直接逐维量化为 **16 个标量，每个标量取 7 个离散等级**（隐式组合空间 $7^{16} \approx 3.32 \times 10^{13}$）。
   - 为了供 Stage 2 自回归建模，这 16 个离散标量被均匀切分为 **4 个分组 Token**（每组 4 个 7 级标量，单个分组位置词表大小 $7^4 = 2,401$）。
2. **步内自回归（Intra-Step Autoregression）而非跨回合长文本 KV Cache**：
   - 这是评估推理开销时最关键的工程细节：SuperGPC **不像大语言模型那样跨数千步维护无限增长的历史文本 KV Cache**。
   - 在每一个 **`50 Hz`（`20 ms`）** 控制周期内，Stage 2 Transformer（**`width = 1024, layers = 3, heads = 8`**）以固定的近期本体观测窗口（如最近 **`10` 帧本体传感器状态**）作为前缀上下文，**在当前 `20 ms` 周期内部自回归执行 4 步解码**（$t_1 \rightarrow t_2 \rightarrow t_3 \rightarrow t_4$，采用 Nucleus Sampling 核采样），拼回 16 维 FSQ 向量后交给冻结的 Stage 1 `Action Decoder` 一次性输出全部关节目标。
3. **CoLA（Conditioned Low-Rank Adaptation = DoRA + FiLM）任务控制头**：
   - 源自 GPC 论文（`arXiv:2606.29148`），将权重分解低秩适配（**DoRA**）与按任务指令驱动的特征级线性调制（**FiLM**）结合，新增参数量 **不足基座模型的 `1%`**。
   - 已发布的两个代表性适配器：
     - **`Joystick CoLA`**：接收平面速度、朝向角（Facing）以及闲置注视方向（Idle Gaze / Look Control）指令，驱动自然行走、转向与站立环顾。
     - **`Get-down CoLA`**：结合 `bones-floor` 地面片段的对抗运动先验（AMP）、骨盆高度奖励与地面冲击惩罚，使机器人能从任意姿态顺滑安全地躺倒在地面（背部着地）。
   - 由于底层 3 层 Transformer 与 Action Decoder 完全冻结，运行时可以在内存中零拷贝热切换或混合多个轻量 CoLA 权重。

### 2.3 观测/动作接口与仿真频率对齐

- **物理与策略频率**：底层物理引擎（MuJoCo / MJWarp / Miniverse）运行在 **`200 Hz`（`dt = 5 ms`）**，策略控制循环运行在 **`50 Hz`（`dt = 20 ms`，每步 4 个物理子步）**。这与 `Bevy_Sim2Sim` 当前基于 C++ Jolt `5.6.0` 的 `200 Hz` 微世界物理 + `50 Hz` 策略节拍 **100% 一致**（也与 Goose V3 在 MuJoCo/Rapier 下的 `50 Hz` 策略节拍 `V3_POLICY_DT = 0.020 s` 完全相同）。
- **观测空间（纯盲视本体 + 任务条件）**：
  - 本体历史帧（`src/tracking/mdp/observations.py`）：根节点姿态/投影重力、根节点角速度、全部受控关节相对位置 `qpos`、关节角速度 `qvel` 及上一步动作历史（Stage 2 使用约 10 帧滑窗）。
  - 任务条件输入（仅 CoLA 模式）：Joystick 速度/朝向矢量与闲置注视目标。
  - **外感知输入（Exteroception）**：**`0 维`（完全无高程图、无激光雷达/深度相机输入）**。
- **动作空间（`25-DoF` vs `27-Actuator` 差异核查）**：
  - **`dollhouserobotics/G1-25-DOF-GPC`（HuggingFace 公开权重）**：针对精简腕部自由度后的 **25-DoF Unitree G1**（`12` 腿部 + `3` 腰部 `yaw/roll/pitch` + `2 × 5` 手臂，锁死冗余腕部/手部自由度），输出 25 维关节位置 PD 目标。
  - **`DollhouseRobotics/super-gpc`（GitHub 主分支默认机器人）**：针对 Dollhouse 定制的 **27 执行器 G1**（在 25-DoF 躯干四肢基础上额外增加了 **2-DoF 主动颈部/头部关节 `neck_yaw / neck_pitch`**，用于支撑 `Joystick CoLA` 中的独立注视控制 `look controls`）。

### 2.4 ONNX 导出与 AMD Strix Halo 395 CPU 推理延迟核算

SuperGPC 原生支持在每次保存检查点时自动导出 **ONNX 计算图**，并与 PyTorch 原生推理做数值等价校验后发布至 Miniverse 运行时。针对 Sai_Labs 本机 **AMD Ryzen AI Max+ 395（16 核 Zen 5，AVX-512 / VNNI）+ Rust `ort = 2.0.0-rc.13` CPU Execution Provider**，参数量与单步延迟严格核算如下：

| 对比维度 | Goose V3 现有感知 PPO 小脑（单个技能 ONNX） | SuperGPC（Stage 2 3L-1024D Prior + CoLA + Decoder ONNX） | 倍率与工程影响 |
| :--- | :--- | :--- | :--- |
| **主干结构** | `458-D` $\rightarrow$ MLP `(512, 384, 256)` 或轻量 `17×11` Conv2D + MLP $\rightarrow$ `18-D`（单次确定性前向） | 3 层 Transformer（`d=1024, heads=8, FFN=4096`）**单步串行跑 4 次 Token 解码** + MLP Action Decoder | 自回归串行 4 步 vs 单次前向 |
| **参数规模与体积** | **`~0.45M–0.65M` 参数**（单个 FP32 ONNX 约 `1.8–2.6 MB`） | **`~38M–42M` 参数**（每层 Transformer 约 `12.6M`；FP32 ONNX 约 `150–170 MB`） | 参数与内存体积放大 **`~75×–85×`** |
| **每 20 ms 步计算量** | **`< 0.002 GFLOPs`** | • 带步内 KV 缓存（10 帧预填充 + 3 步单 Token）：**`~0.55 GFLOPs`**<br>• 无缓存朴素展开 4 次（序列长 `10..13`）：**`~1.10 GFLOPs`** | 算力开销放大 **`~300×–550×`** |
| **AMD 395 CPU `ort` 单步耗时（`OMP=1..2`）** | **`~0.03–0.08 ms`**（本机实测微秒级，占 20 ms 预算 `< 0.4%`） | **`~0.8–2.5 ms`（推导区间）**（Zen 5 单/双线程 AVX-512 FP32；INT8 量化可压至 `~0.4–1.0 ms`） | 单角色完全满足 `20 ms` 实时预算（占 `4%–12.5%`），但多角色扩展受限 |

**CPU 部署两项隐性工程陷阱**：
1. **线程争用约束**：`Bevy_Sim2Sim` 严格要求 `OMP_NUM_THREADS=1`（防止 `ort` 线程池与 Bevy 渲染线程、C++ Jolt `200 Hz` 微世界物理及 GPU 土壤颗粒管线抢核抖动）。在单线程 `intra_threads = 1` 下，单个 SuperGPC 角色约占 `1.5–2.5 ms` / `20 ms`；若按 `Docs/rua_v2_neo.md` 物理沙盒愿景同场运行 **8–10 个 NPC**，仅小脑 CPU 推理就会吞掉 **`12–25 ms`**，直接击穿 60 FPS（`16.6 ms`）帧预算！而现有 Goose V3 式轻量 PPO 小脑同场跑 16 个角色总耗时仍 `< 1.2 ms`。
2. **ONNX 图内随机核采样（Nucleus Sampling）与确定性回放冲突**：`Bevy_Sim2Sim` 现有的 `HomiePolicy` 与 `AgilePolicy` 均强制校验静态张量维度与 100% 确定性输出（用于 Sim2Sim 回归门禁）。SuperGPC 的 Stage 2 依赖 `top-p` 随机核采样产生生动待机微动，接入 Rust `ort` 时需确认导出图是否包含外部 `seed/temperature` 输入或 `Multinomial / RandomUniformLike` 算子，且在安全保持（`SAFE_HOLD`）期间必须能强制切回 `temperature = 0` 贪心解码。

---

## 3. 56 小时数据瓶颈与地形外感知缺口深度剖析（The 56-Hour Data Bottleneck）

这是决定 SuperGPC 能否迁移至 **Goose V0.3R3** 及未来 **Gorilla / Erectus** 的生死线。

### 3.1 哪些数据真正开源，哪些数据缺失/受限？

1. **未随库分发的核心资产**：`DollhouseRobotics/super-gpc` **并未包含也无权分发** 训练 Stage 1 与 Stage 2 所用的 **56 小时（约 `142,000` 条片段）重定向运动数据集**。
2. **上游数据源与许可证壁垒**：
   - 该 56 小时语料主要来自 Bones Studio 发布的 **`BONES-SEED`**（仓库内调用 `bones-15h-basic`、`bones-advanced`、`bones-floor` 三个子集）。
   - `BONES-SEED` 采用限制性专有协议（**`bones-seed-license`**）：**严禁二次分发原始或重定向后的动作文件**，且在 Hugging Face 上实行资格准入审批（仅限符合条件的学术机构或获批初创团队申请 `HF_TOKEN` 下载后，在本地运行 `uv run gpc-prepare-motions --source data/src --output data/motions` 生成训练数据）。
   - 同理，学术界常用的 `AMASS` 数据集受限于 **SMPL 非商业学术许可**。若 Sai_Labs 未来面向商业游戏/创作者平台（`Docs/rua_v2_neo.md`）发布基于此类语料训练的模型权重，存在明确的商业授权合规风险（相比之下，纯物理奖励从零训练的 PPO 小脑权重 100% 归属自研、零第三方动捕版权污染）。
3. **Dollhouse 开源的清洗清单反而揭示了自回归先验的脆弱性**：
   - Dollhouse 开源了 `bones-seed-tpose-trims`（从 774 条片段开头裁掉约 19 分钟演员校准 T-pose）与 `docs/removed-shaking-motions.csv`（剔除抽搐坏片）。
   - **极具警示意义的工程事实**：在 56 小时数据中仅仅混入 **19 分钟（占比仅 `0.56%`！）** 的演员开场校准 T-pose，就导致 G1 在实机/仿真部署时**随机自发漂移回双手平举的 T-pose**！同时作者明确指出，若数据集中常规行走比例过高，自回归先验就会丧失地面起身/躺倒能力，必须极其精细地手工配平各类别动作时长。

### 3.2 跨形态鸿沟：为什么 56h 人类动捕救不了 Goose 与 Gorilla？

| 机器人形态 | 自由度与运动学特征 | 人类动捕（BONES-SEED / AMASS）可迁移度 | 56h 数据获取难度与物理失真点 |
| :--- | :--- | :---: | :--- |
| **Unitree G1 / 未来 Erectus（直立类人）** | `25–29 DoF` 标准双足人形（双腿 12 + 腰 3 + 双臂 10–14，重心高、双臂摆动配平、倒地靠双手撑地起身） | **高（`80%–95%`）** | 骨骼拓扑同构，可直接用骨骼重定向（IK Retargeting），但仍受限于商业动捕版权与**纯平地假设**。 |
| **Goose V0.3R3（18-DoF 双足鸟类主线）** | **上身 6-DoF 串联鸟颈+鸟头+夹持喙**（无双臂！`beak_input_rotor` 转动惯量仅 `4.08e-4 kg·m²`）+ **下身 12-DoF 反关节/趾行式双腿**（标准重心 `0.326 m`，深蹲 `0.145 m`，前倾俯仰 `+0.65 rad` 靠臀部后移配平使喙尖贴地 `8 mm`） | **零（`0%`）** | **物理拓扑完全异构**：<br>1. 人类无 6 轴长颈与喙，人类弯腰捡物靠脊柱+双臂，鸟类靠深蹲+躯干前倾+三节颈链伸展；<br>2. **倒地恢复致命冲突**：人类动捕的地面起身 100% 依赖**双臂/双手推地支撑**，而无臂双足鸟必须靠腿部折叠蓄力与颈部配重完成无手鲤鱼打挺/滚翻起身（Goose V3 `Auto-HoST StandUp` 已靠纯 RL 攻克 `76.25%` 盲测恢复率）。强行映射人类动捕只会产生自碰撞或悬空无效轨迹。 |
| **未来 Gorilla（指节行走灵长类）** | 前肢长且粗壮、上身质量占比极高、**四足指节支撑行走（Knuckle-Walking）$\leftrightarrow$ 双足站立捶胸/搬运多模态切换** | **极低（`< 20%`）** | 人类动捕仅能覆盖大猩猩偶发的短时双足直立，完全缺失其核心的**前肢指节承重步态、四足奔跑接触时序与高重心前倾动力学**。强行喂人类动捕会把大猩猩训成滑稽的“穿猩猩皮的直立人”。 |

### 3.3 能否用现有 RL Rollout / 程序化步态 / 轨迹优化合成 56h 数据？是否本末倒置？

针对“我们能不能不用动捕，自己为 Goose / Gorilla 生成 56 小时动作数据来喂 SuperGPC？”这一核心问题，从信息论与控制工程给出诚实回答：**能跑通代码，但工程上完全本末倒置（Defeats the Purpose）。**

1. **为什么人形机器人需要 GPC？**
   因为 25–29 DoF 人形机器人从零跑无先验 PPO 极易收敛出“弯膝碎步、双臂僵直乱甩”的反直觉机械步态；GPC 的全部价值在于**把人类演员天然具备的 56–600 小时生物运动流形（Biological Motion Manifold）压缩进 FSQ + GPT 先验**，作为下游 RL 的“拟真度正则化器”。
2. **用程序化/轨迹优化（CPG / Trajectory Optimization）凑 56 小时**：
   - 程序化正弦步态（CPG）流形秩极低（仅 2–3 维参数空间），拿 `40M` 参数的 Transformer 去拟合 56 小时正弦波变体，等价于用大炮背诵乘法表，且根本编不出复杂地形踏步与任意姿态倒地恢复。
   - 若用接触隐式轨迹优化（Contact-Implicit TO / Crocoddyl / MJPC）为 18-DoF 鸟类离线求解 `142,000` 条涵盖打滑、深蹲探喙、鹅卵石与 360° 跌倒起身的物理可行轨迹，其调参工作量与接触求解脆弱性**远超直接用 MJWarp 训练 PPO 策略本身**。
3. **用现有 RL 策略（如 Goose V3 的 4 个 PPO 技能）采样 56 小时 Rollout 再训 SuperGPC**：
   - **信息论死结**：学生模型的运动多样性上限严格受限于 4 个教师 PPO 策略的混合分布——**Stage 2 自回归先验不会凭空涌现出第 5 种生物动作**。
   - **收益为负的代价置换**：我们已经拥有了 4 个确定性、单步 `< 0.08 ms`、总体积 `< 10 MB` 的 PPO 专家策略；耗费数百 Colab CU 将它们先量化为 7 级离散 FSQ、再蒸馏进 `40M` 参数的 4 步自回归 Transformer，除了把 CPU 推理延迟放大 `80×`、引入离散量化精度损失与随机采样漂移风险外，**零新增物理能力**。
   - **真正合理的替代方案**：如果未来确实需要将多个 PPO 专家合成为单一网络，直接使用 **多教师单前向策略蒸馏（Multi-Teacher DAgger / Modulated MLP）** 即可——事实上，我们本地 `experiments/goose_v03_ppo/v3/common/ppo_v3.py`（第 134–166 行）**已经原生实现了 `multi_teacher_ckpt_paths`（4 路教师并行 DAgger 蒸馏）**，训出的学生依然是 `< 2M` 参数的单次前向确定性网络！

### 3.4 地形外感知核查：纯盲视平地 vs Goose V3 `17×11` 局部高程扫描

- **核查结论**：`DollhouseRobotics/super-gpc` 与 `dollhouserobotics/G1-25-DOF-GPC` **全链路均为纯本体盲视（Blind Flat-Ground Proprioception）**，不含任何局部高程扫描或视觉深度输入。尽管原始 SIGGRAPH GPC 论文在图形学仿真中展示过用 CoLA 结合局部航点/障碍物坐标做跨越，但：
  1. SuperGPC 开源发布的 G1 权重与 MJLab 任务管线仅针对平地运动与平地躺倒（`bones-floor`）；
  2. **更深层的结构瓶颈**：如果 Stage 1 的 FSQ 码本（`16×7`）和 Stage 2 先验完全在**平地人类动捕**上训练并**冻结**，其离散动作词表内根本没有编码“高抬腿跨上 12 cm 台阶”、“跨越推土机挖出的深沟”或“在 `0.28 m` 低矮横梁下压低机身至 `0.15 m` 潜行”的关节协同基元！下游仅靠 `< 1%` 参数的 CoLA 在冻结平地码本上做线性调制，无法突破底层解码器的动作支撑集。
- **对比 Sai_Labs 主线需求**：`Bevy_Sim2Sim` 的 `jolt_playground` 与 `windpass_earthworks` 核心卖点正是**推土机实时开挖沟槽、堆筑土埂、台阶/沟壑/斜坡障碍场与鹅卵石地面**。Goose V3 的 `458-D` ABI 中专门划出 `188` 维（`1-D extero_valid` + `187-D 17×11` 机身航向对齐高程图，沟壑记 `-1.0 m` 并自动过滤头顶横梁碰撞组 `V3_TERRAIN_OVERHANG_GROUP = 4`），配合 `foothold_conv2d` 落脚点编码器与向上层 System 1.5 输出的 4 维地形摘要（`ahead_max_step_m, ahead_min_drop_m, slope_deg, extero_valid`），这是盲视 SuperGPC 完全无法替代的。

---

## 4. 三条赛道对 Sai_Labs 的直接工程价值评估

### 4.1 Track A — `Bevy_Sim2Sim` 中的 G1 人形场景：能否直接换入 `G1-25-DOF-GPC` ONNX？

通过逐行核查 `Bevy_Sim2Sim/src/main.rs` 与 `crates/modules/robot/src/g1/{contract,definition,policy,agile}.rs`，结论非常明确：**不能直接替换（Drop-in Replace）现有 ONNX 文件，但可以作为独立的低成本新 Policy Adapter 接入。**

#### `Bevy_Sim2Sim` 现有 G1 与 `G1-25-DOF-GPC` 契约逐项对比表

| 契约维度 | `Bevy_Sim2Sim` 现有 G1（`HomiePolicy` / `AgilePolicy`） | Dollhouse `G1-25-DOF-GPC`（及 `super-gpc` 27-DoF） | 兼容性判定与改造工作量 |
| :--- | :--- | :--- | :--- |
| **物理引擎与场景状态** | 跑在 **Rapier3D `0.35.3`** 历史诊断场景（`--scene g1_*_diagnostic / g1_task_lab`，需开 `dev_tools` feature）；**尚未接入 C++ Jolt `5.6.0` 土方主场景** | 训练于 **MuJoCo Warp（MJLab）`200 Hz` 物理 / `50 Hz` 策略** | 若仅在 Rapier 旧场景跑需调 PD；若要进 `jolt_playground` 需先在 `jolt_physics` 中补齐 G1 铰接体构建器。 |
| **USD 拓扑与关节总数** | SHA-256 锁死 `arena_g1_usd_v1`（`53` 刚体、`52` 关节、**`43` 个旋转自由度**：12 腿 + 3 腰 + 2×7 臂 + 2×7 三指灵巧手；**无颈部自由度**） | • `G1-25-DOF-GPC`：**`25` 个全身关节**（12 腿 + 3 腰 + 2×5 臂，无手部 14 轴，锁死每侧 2 个腕轴）<br>• `super-gpc` 主库：**`27` 个执行器**（多出定制 **2-DoF 颈部**） | **关节数与顺序均不匹配**：必须使用 `G1-25-DOF-GPC`（避开 USD 不存在的 2 轴颈部），并在 Rust 侧写 `25 <-> 43` 索引映射（其余 4 个腕轴 + 14 个手指关节恒定锁零或由夹爪逻辑独立控制）。 |
| **上下身控制权划分** | • `HomiePolicy`：仅输出 **`15-D` 下半身+腰**（上身 28 轴由外部任务 IK/轨迹给定）<br>• `AgilePolicy`：仅输出 **`12-D` 纯双腿**（且采用左右腿交错索引 `INPUT_INDICES`） | **输出全部 `25-D` 全身关节目标**（双臂由运动先验驱动做自然摆臂与躺倒缓冲） | **控制权冲突**：若跑科学站“持箱行走”任务，GPC 会接管双臂导致无法按原脚本端箱；但它非常适合做**空手自然行走、环顾、躺倒展示的全身 NPC**。 |
| **观测张量与 SHA-256 门禁** | • `HomiePolicy`：`[1, 516]`（`6×86` 帧，绑定 `STAND_SHA256 / WALK_SHA256`）<br>• `AgilePolicy`：`[1, 80]` + LSTM `h_in/c_in [1,1,256]`（绑定 `MODEL_SHA256`） | MJLab 约 10 帧本体观测滑窗 + Joystick/Gaze 条件输入（含步内 4-Token 自回归图） | 现有 `g1/policy.rs` 硬编码校验旧权重 SHA-256 与 `[1, 516]->[1, 15]` 形状，直接替换文件会立即触发 `RobotError` 停机，必须新建独立 `g1/gpc_policy.rs`。 |

**Track A 实用建议**：遵循 `Docs/rua_v2_neo.md`“优先复用现成权重、零训练预算”原则，**`G1-25-DOF-GPC` 是目前开源界 Apache-2.0 许可下拟真度极高且完全免费的 G1 全身控制器**。当前不要打断 Goose 主线；待未来需要在 `Bevy_Sim2Sim` 沙盒中加入“可由玩家或 RUA 用摇杆指挥自然走动的人形角色”时，花 **2–3 天（Rapier）或 5–7 天（迁移 G1 至 Jolt 5.6.0）** 编写约 400 行 Rust `G1GpcPolicy` 适配层，即可 **0 CU** 落地。

---

### 4.2 Track B — Goose V0.3R3（当前活跃主线）：替换还是留用并择优借鉴？

**明确结论：坚决保留现有 Goose V3 四技能感知 PPO 小脑（`standup_v3` / `locomotion_v3` / `run_v3` / `loco_manip_wbc_v3`）及 `V3_ABI_VERSION = 3` 冻结契约，绝不替换为 SuperGPC。**

除第 3 节所述的“零 56h 鸟类动捕”与“缺失 `17×11` 土方高程外感知”两项一票否决项外，本地代码核查还揭示了三项深层工程原因：

1. **不能破坏 `loco_manip_wbc_v3` 的上身 6-DoF 确定性解析 IK 与硬件安全包络**：
   - 在 `ADR_RUA_ARCHITECTURE.md` §6.7 与 `V3_ABI_SPEC.md` §4–§6.7 中，我们已经正式废弃了脆弱的端到端抓取策略，确立了 **`HOMIE + FALCON + HiWET` 解耦全身架构**：上身 6 轴（颈+头+喙 `targets[0:6]`）完全忽略 RL 噪声，由 **`50 Hz` 阻尼最小二乘雅可比 IK + 重力前馈 + KMP 支撑多边形防倾覆限幅 + 静音喙门控（`cmd[beak]==0 -> targets[5]=0.0 rad`）** 100% 确定性解算；下身 12 轴由感知 PPO 负责深蹲（`0.145–0.340 m`）、前倾（`+0.65 rad`）与 `0..6 N` 喙部负载抗扰。
   - 正是靠这套确定性解耦，Goose V3 才打通了毫米级纯摩擦抓箱（容忍 `3.6 mm` 物理底切）、起身 `50 ms` 内头喙接触力 `< 5.0 N` 以及站立稳态全 18 轴 ROM 误差 `< 0.001 rad`。若换成 SuperGPC 的 7 级粗粒度 FSQ 量化 + 核采样自回归先验，末端喙尖会产生厘米级量化抖动，直接摧毁纯摩擦抓箱与静音喙硬约束。
2. **现有 `v3_policy.rs` N-Skill 路由外壳已极为成熟且零额外算力开销**：
   - `Bevy_Sim2Sim/crates/modules/robot/src/goose/v3_policy.rs`（6,203 行已通过 283 项测试的 Rust 生产代码）已完整实现了 `OMNI_TO_LOCO` 相位免疫动量桥、`SPRINT_GATHER / RUN_DECEL` 疾跑蓄力与刹停状态机、`STANDUP_UNFOLD` 颈部顺滑展开与陡坡（`> 6°`）驻留保护。4 个独立 ONNX 总内存不足 `10 MB`，每帧只激活 1 个（`< 0.08 ms`），故障域完全隔离（改进 `run` 绝不会污染已认证的 `standup`）。
3. **可从 SuperGPC / SuperMimic 择优吸纳的两项具体技术点（留作后续优化储备）**：
   - **借鉴点 1 — 技能独立隔离优于盲目混训（印证 V3 设计）**：SuperGPC 博文中“平地行走过多会淹没地面恢复能力、0.56% T-pose 污染全局先验”的踩坑实录，反向证明了我们将 `standup_v3.onnx` 作为最高优先级独立抢占技能隔离训练是完全正确的工程决策。若未来确实希望把 `walk + run + omni_squat` 三个平地/地形移动技能合并以消除手工切换桥，**应直接使用 `ppo_v3.py` 已内置的 4-Teacher DAgger 单前向蒸馏（蒸馏进同一个 `foothold_conv2d` 网络）**，而非引入 4-Token 自回归 GPT。
   - **借鉴点 2 — SuperMimic 短视界可微世界模型（`arXiv:2610.28480`）辅助降低 Colab CU 消耗**：当前 Goose V3 在 Colab A100/L4 上跑一轮 3 任务并行训练包约耗时 `2.6–2.9 小时`（见 `wave8_a100_pack_summary.json` 与 `wave9_l4_pack_summary.json`），且陡台阶/梅花桩/沟壑盲测仍有提升空间。未来若启动 V4 训练波次，可参考 SuperMimic 在 MJWarp 中在线拟合轻量接触动力学代理模型、用 `H=8..16` 短视界解析梯度辅助 PPO Value/Policy 更新，有望缩短训练迭代耗时（但需注意台阶边缘非连续多点接触 `multiccd` 下解析梯度的高方差边界，不宜完全抛弃 PPO）。

---

### 4.3 Track C — 未来 Gorilla / Erectus 形态与 RUA 三层架构的契合与冲突

当 Sai_Labs 未来扩展 **Erectus（直立类人）** 与 **Gorilla（灵长类）** 新机身时，必须将 GPC 式架构严格放进 `ADR_RUA_ARCHITECTURE.md` 与 `Docs/rua.md` 的第一性原理三层坐标系中审视：

```mermaid
flowchart TD
    L3["Layer 3 · RUA 大脑 (事件唤醒 System 2)<br>长程语义规划、玩家改令重规划<br>下发异步 ActionGoal (航点 / 姿态 / 末端抓取目标)"]
    L2["Layer 2 · System 1.5 中脑战术网关 (5-20 Hz 单次前向)<br>消费相机帧 + 定长状态 JSON + 4D 地形摘要<br>输出：技能/CoLA 路由、DerateLevel 降档、CancelGoal、保形 OOD/Abstain"]
    L1_Goose["Layer 1A · Goose / Gorilla 小脑 (50 Hz)<br>多技能感知 PPO + HiWET 确定性上身 IK<br>(无 56h 人类动捕形态的最优解)"]
    L1_Erectus["Layer 1B · Erectus 类人小脑候选 (50 Hz)<br>冻结 GPC 运动先验 + 多组轻量 CoLA 适配器<br>+ 上身操作掩码 + 确定性安全限幅外壳"]

    L3 -->|"SendGoal / CancelGoal"| L2
    L2 -->|"5-20 Hz 技能选择 + 速度/力矩降档 + 0.5s 租约"| L1_Goose
    L2 -->|"5-20 Hz CoLA 槽位切换 + FiLM 条件 + 温度门控"| L1_Erectus
    L1_Goose -->|"23+4 键定长状态 JSON"| L2
    L1_Erectus -->|"统一状态摘要 JSON"| L2
```

#### 契合点（Where It Fits）
1. **严格的层级归属（仅限 Layer 1 小脑）**：尽管 GPC 使用了因果 Transformer 与 DoRA，但它的词表是 `20 ms` 关节运动编码，不具备语义理解、物体恒常性或校准后的保形风险概率（`Docs/rua.md`）。因此它**绝对不能**替代 `5–20 Hz` 的单次前向 System 1.5 中脑，更不能替代事件唤醒的 RUA System 2 大脑；它只能作为 **Layer 1（50 Hz 物理小脑）** 的一种类人实现方式。
2. **`CoLA 适配器` 与 `SkillRegistry` 天然同构**：对于 **Erectus（直立类人）**，GPC 的“1 个冻结运动先验底座 + $N$ 个 `< 1%` 参数的 CoLA 任务头（`walk_cola`, `crouch_cola`, `getdown_cola`, `gaze_cola`）”可以 **1:1 映射进我们现有的 `SkillRegistry` 协议**！上层 RUA 与 System 1.5 无需感知底层是切换了独立的 PPO ONNX 还是切换了 CoLA LoRA 权重，`ActionGoal`、`cmd_lease_timeout_s = 0.5 s` 看门狗与 `export_system15_state()` 公共接口可 **100% 复用**。对物理沙盒游戏体验而言，Erectus 还能借此获得纯 PPO 很难调出来的自然人类待机微动、转头注视与顺滑步态过渡。

#### 三大架构冲突与必修补丁（Where It Clashes & Required Fixes）
1. **冲突 1 — 核采样随机性 vs `SAFE_HOLD / DerateLevel` 确定性安全契约**：
   - *冲突*：在沟槽边缘、携物暂停或通信租约超时进入 `SAFE_HOLD` / `DerateLevel.HOLD` 时，GPC 步内 `top-p` 随机采样产生的拟人重心晃动可能导致角色失足跌入土方深沟。
   - *必修补丁*：将采样温度 `temperature` 与 `DerateLevel` 硬件绑定——`NORMAL` 允许低温度自然微动，`CAUTIOUS / CRAWL` 线性收紧温度，`HOLD / SAFE_HOLD` 强制 `temperature = 0.0`（确定性 Argmax）并叠加本地关节变化率限幅（Slew Clamp）与独立确定性 `StandUp` 最高抢占。
2. **冲突 2 — 全身耦合 Token vs 精确末端操作（Loco-Manipulation）**：
   - *冲突*：GPC 的 16 维 FSQ 同时编码双腿与双臂，下肢步态波动会耦合扰动手臂末端位置，难以满足 `Docs/rua_v2_neo.md` 中“精确夹取小物件入舱并锁紧”的毫米级要求。
   - *必修补丁*：对需要持物操作的 Erectus CoLA，应沿用 Goose V3 `loco_manip_wbc_v3` 的成功经验——**下肢+腰部由 GPC/CoLA 平衡并做负载随机化（FALCON），上肢手臂在抓取阶段切入确定性解析/阻尼 IK（HiWET）并反馈可达性与支撑裕度**。
3. **冲突 3 — Erectus 与 Gorilla 必须分轨**：
   - **Erectus**：待解决商用合规人类动捕（如自采/购买免版税光学动捕或使用商业友好子集，避免直接分发受限的 `BONES-SEED` 权重）并在 Stage 1 / CoLA 中拼入 `17×11` 高程外感知分支后，SuperGPC 路线具有高性价比。
   - **Gorilla**：放弃“凑齐 56 小时大猩猩动捕训 GPT 先验”的幻想；最佳路径是由美术在 Blender/Godot 制作 **`15–30 分钟` 高质量核心关键帧片段（指节四足走、双足站立、攀爬、转身）**，用 **AMP（对抗运动先验）或 SuperMimic 跟踪奖励 + 感知 PPO** 直接训练紧凑的 `SkillRegistry` 策略组。

---

## 5. 具体可行性、Colab CU 算力账单与工程成本估算

### 5.1 硬件换算基准（RTX 5090 $\rightarrow$ Google Colab `2,417 CU`）

- **本地已核实算力收据**（`wave8_a100_pack_summary.json` / `wave9_l4_pack_summary.json`）：
  - Colab `A100-SXM4-40GB`（费率约 `13–15 CU/h`）：单次打包并行跑完 3 个 Goose V3 MJWarp PPO 技能耗时 `9,507 s`（`2.64 h`），显存峰值 `16.46 GB`，单轮仅消耗约 **`35–40 CU`**。
  - Colab `L4-24GB`（费率约 `4.5–5.0 CU/h`）：单次打包并行跑完 3 个技能耗时 `10,545 s`（`2.93 h`），显存峰值 `14.38 GB`，单轮仅消耗约 **`13–15 CU`**。
  - Colab `T4-16GB`（费率约 `1.9–2.0 CU/h`）：无原生 BF16 Tensor Core 且显存仅 16 GB，跑 MJWarp 大批量仿真 + `1024` 宽 Transformer 极易瓶颈或 OOM，仅适合轻量推理/冒烟测试。
- **SuperGPC 单卡 30h 换算至 Colab**：
  - Dollhouse 使用的 **RTX 5090（32 GB GDDR7）** 在单卡 MJWarp 物理吞吐 + PyTorch BF16 小网络高频迭代上约为 **Colab `A100-SXM4-40GB` 的 `1.4×–1.8×`**（约为 **Colab `L4` 的 `3.5×–4.5×`**）。
  - 因此，SuperGPC 从零跑通 **1 次** 完整三阶段（`Stage 1 + Stage 2 + CoLA`）：
    - 在 **Colab `A100-40GB`** 上需 **`~45–55 GPU 小时`**（需跨 `3–5` 个 Colab 会话断点续训），单次耗费 **`~600–825 CU`**；若计入新机身调参、地形感知改造与 2–3 轮返工，总耗费达 **`1,500–2,200 CU`**（直接烧掉当前 `2,417 CU` 余额的 **`62%–91%`**！）。
    - 在 **Colab `L4-24GB`** 上需 **`~110–135 GPU 小时`**（连续挂机 `5+ 天`），单次耗费 **`~500–675 CU`**，时间成本过高。
  - 反之，若**仅在已有冻结 GPC 基座上训练 1 个新 CoLA 任务适配器**（RTX 5090 约 `46 分钟`）：在 Colab `A100` 上仅需 **`~1.2–1.6 小时`（`~16–24 CU`）**，在 `L4` 上约 **`~3–3.5 小时`（`~15–18 CU`）**，非常便宜！

### 5.2 全方案成本收益与裁决总表

| 方案选项 | 动作内容 | 预估 Colab CU 消耗（占 `2,417 CU` 比例） | 工程人天投入 | 风险等级 | 最终建议 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Track A1（G1 薄适配沙盒 PoC）** | 下载 `G1-25-DOF-GPC` 现成 Apache-2.0 ONNX，在 `Bevy_Sim2Sim` 新增 `g1/gpc_policy.rs` 做 `25<->43` 关节映射与本机 395 CPU `ort` 推理验证 | **`0 CU`（`0%`）** | `2–3 人天`（Rapier）<br>`5–7 人天`（迁入 Jolt 5.6.0） | 低 | **Selective-Adopt（P2 延后可选）**<br>零算力成本，待主线交付后按需做人形 NPC 演示 |
| **Track B1（Goose 全面换用 SuperGPC）** | 为 18-DoF Goose 构造 56h 合成动作库，重训 Stage 1 + Stage 2 + CoLA 替代现有 4 个 V3 PPO 技能 | **`1,500–2,200+ CU`（`62%–91%+`）** | `4–6+ 周` | **极高**（丢失高程感知、破坏纯摩擦抓箱、违反不建数据集原则） | **No-Go（坚决否决）** |
| **Track B2（Goose 维持 V3 4-Skill PPO 主线）** | 保持现有冻结 `458-D -> 18-D` 4 技能 `SkillRegistry` + `HiWET` 上身确定性 IK；按 `rua_v2_neo.md` 推进中脑游戏闭环 | **`0 CU`（`0%`）** | `0 天` | 零 | **Go（P0 立即执行）** |
| **Track B3（Goose 可选多师单前向蒸馏 / SuperMimic 预研）** | 仅在未来确需合并移动技能或压降 V4 训练时间时，启用 `ppo_v3.py` 内置 `multi_teacher_ckpt_paths` 或短视界可微动力学预研 | • 4-Teacher 单前向蒸馏：**`25–60 CU`（`1%–2.5%`）**<br>• SuperMimic 预研：**`80–150 CU`（`3%–6%`）** | `2–3 人天`（蒸馏）<br>`1–2 周`（SuperMimic） | 低–中 | **Selective-Adopt（研究储备，当前不阻塞主线）** |
| **Track C1（未来 Erectus 类人形态）** | 基于合规人类动捕 + 扩展高程外感知训练/微调 GPC Layer 1 底座，用 CoLA 对接 RUA `SkillRegistry` + `SAFE_HOLD` 零温门控 | • 复用开源类人基座训 CoLA：**`30–60 CU`/技能**<br>• 自定义机身全量重训：**`700–1,200 CU`（`29%–50%`）** | `2–3 周` | 中（需先厘清商用动捕版权与高程注入） | **Selective-Adopt（P1 远期类人首选路线）** |
| **Track C2（未来 Gorilla 灵长类形态）** | 放弃 56h GPT 先验；采用 `15–30 min` 美术关键帧动画 + AMP/SuperMimic + `17×11` 感知 PPO + `SkillRegistry` | **`150–300 CU`（`6%–12%`）** | `2–3 周` | 中低 | **No-Go（对 56h GPC） / Go（对小样本 AMP+感知 PPO）** |

---

## 6. 给 Sai_Labs 的最终行动路线图（Actionable Takeaways）

1. **当下（0 干扰保护主线）**：不对 `Goose V0.3R3` 的 `458-D -> 18-D` 冻结 ABI、`v3_policy.rs` 四技能路由及 `Docs/rua_v2_neo.md` 中脑游戏闭环计划做任何架构摇摆；不消耗宝贵的 `2,417 Colab CU` 去为非人形鸟类构造合成动捕集或复现 30 小时 GPC 预训练。
2. **短期低成本验证窗口（若需激活 G1 人形展示）**：如需在 `Bevy_Sim2Sim` 展示高拟真双足人形移动，严禁修改现有带 SHA-256 锁定的 `HomiePolicy / AgilePolicy`，而应直接拉取 Apache-2.0 的 `dollhouserobotics/G1-25-DOF-GPC` ONNX 权重，在独立模块中实现 `25-DoF -> 43-DoF（锁腕与手）` 关节映射并在 Strix Halo 395 CPU 上实测 `ort` 单线程耗时与核采样确定性开关（预期 `0 CU`、`1–2.5 ms/tick`）。
3. **中长期新机身立项准则（形态决定先验架构）**：
   - **有同构人类动捕的直立类人角色（Erectus）** $\rightarrow$ 适合采用 **SuperGPC（Stage 1 可微跟踪 + Stage 2 运动先验 + Stage 3 CoLA 对接 RUA `SkillRegistry`）**，但立项前必须先锁定商用无污染动捕源并补齐地形高程输入与 `SAFE_HOLD` 零温门控。
   - **无同构人类动捕的异构生物/机械角色（Goose、Gorilla、多足/轮腿）** $\rightarrow$ 坚持 **感知 PPO（`17×11` 高程扫描）+ 确定性解析上身/末端 IK（`HiWET`）+ 少量美术关键帧 AMP / SuperMimic 短视界加速**，拒绝为凑齐 56 小时预训练语料而制造伪需求。
