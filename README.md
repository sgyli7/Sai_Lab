# Sai_Lab

Sai_Lab 汇集三个独立的机器人 Sim2Sim 工程，覆盖 MicroDuck、Unitree G1、轮式变体和 Sai Robot 的仿真、控制与训练。

> [!IMPORTANT]
> **架构方向切换（2026-12-16）：** Sai Lab 已正式弃用遥操作 / 模仿学习 **VLA** 作为主线方向，全面转向 **RUA（Streaming Generalist Brain，Astra 6.3 / Skydive 范式）+ Goose V3 Perceptive PPO Cerebellum** 架构（上层 `~5–15 Hz` RUA 输出语义意图、局部航点/偏航、蹲高 `target_com_height`、`upper_6dof` 与模式请求；下层 `50 Hz` 策略 / `100 Hz` 隐式 PD 物理 + `17×11` 局部 2.5D 高程扫描 + 自动 HoST 起身小脑吸收地形反射、平衡、跌倒恢复与硬件安全边界）。详见 [ADR_RUA_ARCHITECTURE.md](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/ADR_RUA_ARCHITECTURE.md) 与 [V3_ABI_SPEC.md](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/V3_ABI_SPEC.md)。历史 G1 VLA 实录与 `experiments/goose_v02_vla` 仅作为只读历史档案保留。

| 目录 | 工程 | 说明 |
| --- | --- | --- |
| [Bevy_Sim2Sim](Bevy_Sim2Sim/README.md) | MuJoCo → Bevy / Rapier | Rust 工程、单世界 50 Hz 原生物理、科学站、G1 本地视觉任务与 MicroDuck 诊断。完整行为仍在验收。 |
| [Godot_Sim2Sim](Godot_Sim2Sim/README.md) | MuJoCo ↔ Godot/Jolt | MicroDuck、轮滑版和 Sai Robot 的场景、控制与训练。 |
| [Unity_Sim2Sim](Unity_Sim2Sim/README.md) | Unity/团结引擎 + MuJoCo 原生 | MicroDuck 的原生物理运行、ONNX 策略与场景实现。 |

三个工程分别维护依赖、运行命令和验收。克隆后进入对应目录，按各自 README 操作。

## Goose V0.3R3 280 V3（100 Hz 隐式 PD / 50 Hz 感知小脑 & 3C + RUA 交互框架）

![Goose V0.3R3 V3 Wave 10 四技能实测集锦（崎岖鹅卵石疾跑、粗糙大平地大步前进、深蹲俯仰、纯摩擦抓箱与仰卧起身）](Bevy_Sim2Sim/docs/media/goose_v03r3_v3_wave10_showcase.gif)

统一 `458-D -> 18-D`（50 Hz 策略 / 100 Hz `implicit_kd` 物理 + `17×11` 局部 2.5D 高程扫描 + RUA/System 1.5 外层协议）V3 小脑与 MicroDuck 对齐的 **3C 定制 GLFW 零冲突遥操作**（`v3/runtime/{dual_runner.py,teleop.py}`）已完成阶段收尾并封版：

- **4 项已晋级 V3 认证策略**（[release/manifest.json](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/release/manifest.json)）：
  - **`standup_v3.onnx`**（`host_v3_s11/best_actor.onnx`）：240 轮 100 Hz CPU 盲测恢复率 **`76.25%` (`183/240`)**、10 s 稳态保持 `75.83%`、功能通过 `65.42%`（`complex_8 = 70.0%`）、严格通过 `22.92%`（`hold_rom_ok = 99.17%`、`void_fell = 10.0%`）。
  - **`locomotion_v3.onnx`**（`walk_v3_s15/best_actor.onnx`）：`open_rough_flat` **`4/4 (100%)`** 全程存活（均走 **`4.070 m`**、`3.00 steps/s`、跨步推进 **`118.64 mm`**、`foot_sep_x = 206.68 mm`），`W` 前进跨步 `121–124 mm`、`dynamic_perturb PERC` 8 s 存活，`std (48)` 获首例 `walk_v3` 严格通过（`standup_clutter_heavy_perceptive rom=0.00045`）。
  - **`run_v3.onnx`**（`run_v3_s9/best_actor.onnx`）：`rough_cobbles` **`4/4 (100%)`** 功能通过（零地形穿模）、`smooth_aerial` **`28/28 (100%)`** 存活、`open_rough_flat` `12/12`（`0.79–0.81 m/s`）、`std (48)` 存活 `33/48 (68.8%)` / 功能通过 `17/48 (35.4%)`；16 相位松手 `W` 刹车 **`128/128` 存活且 `mode="stand"` `0/64` 扑倒**（`0.354–0.443 s` 停稳、`end_up >= 0.999`）。
  - **`loco_manip_wbc_v3.onnx`**（`loco_manip_wbc_v3_s6/best_loco_manip_wbc_v3.onnx`）：`100%` 无死区全向移动（`S` 后退 `-0.272/-0.282 m/s`、`Q/E` 横移 `±0.246..0.322 m/s`，全部跑满 `4.00 s`）、`deep_squat_pitch_sweep` **`2/2` 严格通过**（`rom=0.0003`）、Suite A 平均位移 `0.968 m`（`83.3%` 存活）；Suite B 纯摩擦抓取在 CPU (`standard__heavy_hot__00` @ `10.42 s`) 与 GPU (`standard__light_cold__00` @ `8.11 s`) 均实现真实成功抓取（`fg_ok = 83.33%`）。
- **N-Skill 全向联动与 3C 操控**：`DualPolicyCerebellumRunner` 自动发现全部 4 个技能槽——`W` / `W+A` / `W+D` 保持 `locomotion` 大跨步前进转向；`S` / `Q` / `E` 与 `C` 伏地蹲自动路由至 `loco_manip`（带速度+高度+倾角相位免疫动量桥平滑切回 `locomotion`）；`Shift+W` 衔接 `run` 并在松手后循环时钟站立刹车；`F` / 自动摔倒严格抢占 `standup`。右侧配备 MicroDuck 对齐的可点击 HUD Action Dock（`C` 蹲/起、`7` 站立保持、`G` 抓取/放置、`J` 开关喙、`F` 紧急起身、`X` 推倒、`B` 盲/感知切换、`R` 重置、`P` 暂停）。
- **如实记录的当前局限**：`walk_v3_s15` 单模型在陡坡/台阶/梅花桩/沟壑盲测仍为 `0/2`；`run_v3_s9` 在 `std (48)` 上 `strict_pass=0/48`（中位 `max_target_delta=0.1665 rad > 0.15` 且陡坡/沟壑 `0/4`）；`loco_manip_wbc_v3_s6` 纯摩擦抓箱已打通 `standard`（CPU/GPU 各 `1/24`），`place=0/24` 且 `blue/red=0/8`（`red` 前缘 `0–4 mm` 斜唇低于下喙 `3.6 mm` 物理底切极限）。

```powershell
# Win11 本机一键启动 V3 四技能 3C 零冲突交互预览
C:\Users\sgyli\DGX-Restore-20261213\.venvs\sailab-sim312\Scripts\python.exe -m experiments.goose_v03_ppo.v3.runtime.teleop --tile open_rough_flat
```

[V3 发布清单 manifest.json](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/release/manifest.json) · [RUA 架构决策 ADR](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/ADR_RUA_ARCHITECTURE.md) · [V3 ABI 与外层协议规范](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/V3_ABI_SPEC.md) · [V3 3C 遥操作源码](experiments/goose_v03_ppo/v3/runtime/teleop.py)

## Goose V0.3R3 280 V2（200 Hz 历史基线归档）

![Goose V0.3R3 3C 零冲突自定义 GLFW 交互演示（行走、组合键转弯、疾跑、刹车停步与伏地蹲，14 秒原速节选）](Bevy_Sim2Sim/docs/media/goose_v03r3_3c_teleop_demo_14s.gif)

![Goose V0.3R3 鸟腿动态奔跑独立 CPU 200 Hz 盲测通过（235/240，10 秒原速节选）](Bevy_Sim2Sim/docs/media/goose_v03r3_run_verified_10s.gif)

2026-12-12 阶段进展：统一 `266-D -> 18-D`（50 Hz 策略 / 200 Hz 官方 CPU MuJoCo 3.15.0 + FP64 36V `Drive`）V2 PPO 链路与面向高仿真游戏的 **3C（Camera + Control + Character）定制 GLFW 零冲突 MuJoCo 遥操作**已合入 `experiments/goose_v03_ppo/v2/`：

- **`locomotion_run.onnx`（已通过盲测）**：独立 CPU 200 Hz 盲测 **`235/240 (97.9%)`**（12/12 格 `>= 18/20`），8/8 前代速度对比 **`0.7751 >= 0.7241 m/s`**，Speed Sweep `0.70 m/s` `4/4`、`0.80 m/s` `4/4`，`vaulting_count = 0`。
- **`brood_squat`（已通过）**：`96/96` 伏地蹲立模型已接入统一状态机。
- **3C 零冲突定制 GLFW 遥操作（已通过 3 级自验收）**：完全脱离 `mujoco.viewer`（AST 强制零默认快捷键冲突），原生支持 `W/S` 前后、`A/D` 左右转、`Q/E` 左右平移、`Shift+W` 疾跑、全组合键（`W+A/D/Q/E` 等）、对立键互消、失焦防粘键、`C` 蹲、`方向键+I/K/H` 头颈、`B/F/X/G/V/F1/Space/R/Esc`，临界阻尼低通追尾相机，与多模型 4-tick 限速平滑切换（39.6s 全连招无头回放 `falls=0`、`p99=1.48 ms`；本机实窗启动 `rc=0`）。
- **仍在 Colab 推进的在研项（可热替换）**：`walk` 稳健步态 `stage1_stately_v7`、`standup` 四向 `v17`（Option A）、以及 `pickup` 抓取（在反事实隐式阻尼植物 `CF_IMPLICIT_KD` 上已完成 `7/7 [BC-CHECK]`；冻结 200 Hz 植物上 `beak_input_rotor` `max|eig| = 2.9399` 的离散极点审计见报告）。

[Goose V0.3R3 PPO V2 详细文档与验收收据](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v2/README.md) · [`beak_input_rotor` 200 Hz 稳定性审计](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v2/BEAK_200HZ_INSTABILITY_REPORT.md) · [3C 遥操作源码](experiments/goose_v03_ppo/v2/runtime/teleop.py)

## Bevy 当前进展

![G1 中文操作入口重置后真实搬箱并松手，12 秒两段原速开发回归](Bevy_Sim2Sim/docs/media/g1_science_station_controls_box_release_12s.gif)

2026-10-05 新片：旧 Qwen 请求在途时停止、重置，新回合实际持箱行走、放入容器并松手；独立检查为 1.99 米搬运、2.76 秒放稳。这里节选 5 秒行走和 7 秒释放，两段原速、中间一次直接切镜。此开发回归不替代下面的冻结成绩。

![G1 科学站视觉搬运并松手，12 秒两段原速开发诊断](Bevy_Sim2Sim/docs/media/g1_science_station_box_release_12s.gif)

![G1 科学站持箱行走，12 秒原速开发诊断](Bevy_Sim2Sim/docs/media/g1_science_station_box_carry_12s.gif)

![G1 在源任务近似场景搬箱、行走和释放，12 秒原速开发诊断](Bevy_Sim2Sim/docs/media/g1_source_box_carry_12s.gif)

主页录像均已按 URI 风格重新录制。G1 保留官方银灰外壳和深色关节，科学站使用蓝／黄橙／暖白配色；风格只作用于主窗口，VLA 相机和控制合同保持原样。实现与验证见 [G1 展示渲染](Bevy_Sim2Sim/docs/g1_uri_presentation.md)。

G1 已有科学站持箱行走约 **1.99 米**、放入容器并松手的实际样例，主页 12 秒 GIF 为原速节选。2026-10-05 完整重跑冻结的五组位置 × 两个种子：**T1 3/10、T2 2/10，均未达到 8/10**。T1 执行 5,580 次积分和 10 次原配 N1.7；T2 执行 12,925 次积分、40 次原配 N1.6 和 18 次本地 Qwen。全部二十段原速录像、成功与失败轨迹已分别审计，旧 1/10 测试保留为历史记录。固定任务中文入口、启动／停止／重置与会话资源回收已实现，使用范围和实际证据见 [阶段记录](Bevy_Sim2Sim/docs/g1_milestone.md#2026-10-05-冻结十例与操作入口) 与 [中文操作入口](Bevy_Sim2Sim/docs/g1_station_session.md)。**变化恢复、地形、连续全程 1× 与完整许可链仍有缺项，整体尚未验收。**

- **工程基础**：一个 Rapier 世界，默认 50 Hz、每 Tick 一次积分；G1 与 MicroDuck 保留独立合同；实时开发窗口使用独立工作线程执行物理和 CPU ONNX 推理。
- **科学站与显示**：当前场景为 `windpass_compound_v7`，支持固定机位、跟随相机、静态文字烘焙，以及腿式／轮式机器人的原生位姿显示。
- **性能**：2026-09-30 在 NVIDIA GB10、Linux / Vulkan、1080p 原画质的开发诊断中，FIFO 平均约 60 FPS，不锁帧约 150–157 FPS；新增主线程纯计算预算可先按 10 ms 规划。完整条件和帧节奏限制见 [Bevy 性能进展](Bevy_Sim2Sim/README.md#性能进展)。
- **验收状态**：工程、渲染与诊断链路已合入主干。旧 ONNX 的 60/60 重放仍会失稳；G1 诊断链路按阶段合入；正式成功率、恢复与地形验收仍缺，MicroDuck 完整 BAM、源接触等价、新技能与正式游戏循环继续推进。

[Bevy 运行说明](Bevy_Sim2Sim/README.md#快速开始) · [实施计划](Bevy_Sim2Sim/docs/implementation_plan.md) · [开发交接](Bevy_Sim2Sim/docs/handoff.md) · [CPU CI](https://github.com/sgyli7/Sai_Lab/actions/workflows/bevy_sim2sim_cpu.yml)

## 快速进入工程

```bash
git clone https://github.com/sgyli7/Sai_Lab.git
cd Sai_Lab/Bevy_Sim2Sim
# 也可选择 Sai_Lab/Godot_Sim2Sim 或 Sai_Lab/Unity_Sim2Sim

# Bevy 科学站预览；需要 Rust 1.98 和可用的图形桌面
cargo run --locked --release -- --scene science_station_preview --robot none
```

## 来源与许可

Godot 工程保留原 `Robot_Godot_Sim2Sim` 的提交历史、[LICENSE](Godot_Sim2Sim/LICENSE) 和 [NOTICE](Godot_Sim2Sim/NOTICE)。Unity 工程从 [MicroDuck-Unity-Sim2Sim](https://github.com/sgyli7/MicroDuck-Unity-Sim2Sim) 导入并保留其提交历史；其 [NOTICE](Unity_Sim2Sim/NOTICE) 说明 MicroDuck 3D 模型及衍生网格的非商业许可限制。使用或分发前请分别查看各目录的许可文件。

Bevy 自研 Rust 包在 [Cargo.toml](Bevy_Sim2Sim/Cargo.toml) 中声明 Apache-2.0；Rapier 源码与字体保留各自的第三方许可。MicroDuck 模型仍须遵守上游模型许可，详见 [Bevy 来源与许可](Bevy_Sim2Sim/README.md#来源与许可)。

## 迁移期间的开发

已有任务如果还在旧的 `Robot_Godot_Sim2Sim` 本地检出目录工作，请先把自己的改动提交到独立分支，再同步新的 `main`。不要在有未提交改动时直接切换到迁移后的 `main`；文件路径已经整体移动，Git 可能需要人工处理冲突。新的 Bevy、Godot、Unity 改动分别放在 `Bevy_Sim2Sim/`、`Godot_Sim2Sim/`、`Unity_Sim2Sim/`。原 GitHub 仓库地址会重定向到 `Sai_Lab`，但建议将本地 `origin` 更新为新地址。
