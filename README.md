[![Sai Lab · Goose V0.3R3 V3 感知小脑、RUA 架构与多引擎科学站](Bevy_Sim2Sim/docs/media/sai_lab_cover.png)](Bevy_Sim2Sim/docs/media/sai_lab_cover.png)

<p align="center">
  <a href="#goose-v3"><b>Goose V3 小脑</b></a> · <a href="#rua"><b>RUA 架构</b></a> · <a href="#engines"><b>三引擎工程</b></a> · <a href="#quick-start"><b>快速开始</b></a> · <a href="#archive"><b>历史归档</b></a>
</p>

**Sai Lab** 多引擎具身 Sim2Sim 实验室。以 **RUA 流式通用大脑 + 感知 PPO 小脑（50 Hz 策略 / 200 Hz Jolt 5.6.0 物理）**为核心，横跨 **Bevy 0.20.1 + C++ Jolt 5.6.0**、MuJoCo、Godot/Jolt 与 Unity 原生物理，为双足机器人、工程机具与统一土方世界提供控制、3C 交互与仿真验收。

<a id="goose-v3"></a>

## Goose V0.3R3 · V3 感知小脑

<p><a href="Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/release/manifest.json"><img src="Bevy_Sim2Sim/docs/media/goose_v3_card.jpg" alt="Goose V3 · 458-D -> 18-D，50 Hz 策略 / 200 Hz Jolt 5.6.0 物理，17×11 局部 2.5D 高程扫描，4 项认证技能。"></a></p>

**Goose V3** 将行走、疾跑、全向蹲控抓取与跌倒恢复收束进同一套冻结的 `458-D → 18-D` 感知小脑契约（`50 Hz` 策略 / `200 Hz` C++ Jolt 5.6.0 原生物理 / `17×11` 局部 2.5D 高程扫描，MuJoCo `100 Hz implicit_kd` 训练基线不变）。运行时内置 **`N-Skill` 路由、卡滞退困反射（含 `[0.70, 0.92)` 死角修复）、坡道/台阶奔跑自动平滑降档 `Walk`（Gate 8）以及前进↔后退制动桥（Gate 9）**，并已通过全部 **9 项 Jolt 200 Hz Sim2Sim 门禁与 5 项全量严苛测试（`HARD=true`）**。

| 技能 | 最新认证与实测亮点 | 认证权重 |
| --- | --- | --- |
| **StandUp (`r3e_s42/u240`)** | Jolt 200 Hz 百次折腿倒地 **`86.0%`**（`flat=100%`, `step_edge=100%`, `soft_soil=96%`, `slope_15deg=48%`），`dead=0%`, `loop=0%`, `flatRF=0`，中位恢复 `3.16 s` | [`standup_v3.onnx`](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/standup/standup_v3.onnx) |
| **Locomotion (`r3h_s42/u200`)** | Jolt 12–16° 上下坡 **`10/10 (100%)`** · 4 级 8–11 cm 台阶 **`8/10 (80%)`**（H 5/5, L 3/5）· 15/20 cm 单空隙感知 **`90%`** vs 盲走 `35%` · 平地步幅 `0.165 m` (`0.43–0.44 m/s`) | [`locomotion_v3.onnx`](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/locomotion/locomotion_v3.onnx) |
| **Run (`run_v3_s9/u267`)** | 平地冲刺 `mean 0.87–0.89 m/s` / `peak 1.88–1.92 m/s` · 松键制动 **`0/64` 扑倒** · **Gate 8 坡道/台阶自动降档 `Walk` 零摔倒** | [`run_v3.onnx`](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/run/run_v3.onnx) |
| **WBC (`wbc_v3_s6/u679`)** | **Gate 9 后退全家族 `16/16` PASS**（持续 10 s `S` / `W→S` / `Run→S` / `S+A/D` / 8° 坡 / `S→W`）· 深蹲俯仰严格通过 | [`loco_manip_wbc_v3.onnx`](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/wbc/loco_manip_wbc_v3.onnx) |

![Goose V3 四技能实测集锦：鹅卵石疾跑、粗糙大平地行走、深蹲俯仰、纯摩擦抓箱与起身恢复](Bevy_Sim2Sim/docs/media/goose_v03r3_v3_wave10_showcase.gif)

[**Jolt 200 Hz 验收报告 (`HARD=true`) →**](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/infra/jolt_torture_suite_report.json) · [9 项 Sim2Sim 门禁 (`G1–G9 ALL=true`)](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/infra/m1_jolt_4skill_sim2sim_gate.json) · [发布清单 `manifest.json`](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/release/manifest.json) · [Python 3C 源码](experiments/goose_v03_ppo/v3/runtime/teleop.py)

> **当前真实边界与下一里程碑（如实披露）**：
> 1. **Goose 专项短板**：`slope_15deg` 随机折腿倒地恢复率为 `48% (12/25)`；4 级台阶 Light 变体 `3/5`（Heavy `5/5`）；连续双空隙开环直行偶发轻微右偏（`dyaw ≈ -0.26 rad`）；尚未针对**连续随机深坑/车辙/软泥**做专项 Colab PPO 后训练。
> 2. **土方与推土机物理对齐（待完成）**：`jolt_playground` 现已升级 `Bevy 0.20.1`、完成 `Tab` 双向切换、`PBR` 全局日光/阴影与推土机外观/键位对齐，但底层推土机仍为运动学原型且 `soil_xpbd.wgsl` 重叠刷粒会在深推时炸飞粒子并砸出坑洼——下一步将参照 **Earthworks R9（`Jolt 5.7.0` + 三刚体履带/刀臂/刀板 + 净空确认 GPU 土体求解器）** 完整合流物理与土体核心，并配套 Colab 坑洼软泥后训练。
> 3. **抓箱边界**：`wbc_v3_s6` 纯摩擦抓箱已打通 `standard`（`place=0/24`，`red` 前缘斜唇低于下喙 `3.6 mm` 物理底切）。

<a id="rua"></a>

## RUA 分层架构与技术评估

Sai Lab 已正式弃用遥操作 / 模仿学习 **VLA** 主线，全面转向 **RUA（Astra 6.3 / Skydive 流式通用大脑范式）+ 感知 PPO 小脑**三层架构；历史 G1 VLA 与 `experiments/goose_v02_vla` 仅作只读档案保留。

| 层级 | 频率 | 职责与接口 |
| --- | --- | --- |
| **Layer 3 · RUA 大脑** | 事件唤醒 | 语义任务理解、高层规划与长程恢复，通过异步 Action Goal 状态机调度技能 |
| **Layer 2 · System 1.5** | `5–20 Hz` | 单次前向决策与 OOD 盯盘，消费定长 `goose-v3-sys15-v1` 状态与 4 维地形摘要 |
| **Layer 1 · PPO 小脑** | `50 Hz` / `200 Hz` | 吸收地形反射、平衡、自动起身、疾跑降档与硬件安全包络（ROM / 功率 / 温升 / 静音喙） |

[**SuperGPC 深度评估报告 →**](Docs/SUPER_GPC_EVALUATION.md)（Goose 主线 **No-Go 替换**，保留 4-Skill 感知 PPO；Erectus 未来可选择性采纳 CoLA 适配器思路；G1 ONNX 低优沙盒延后） · [RUA 架构决策](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/ADR_RUA_ARCHITECTURE.md) · [V3 ABI 规范](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/V3_ABI_SPEC.md) · [RUA v2 评审](Docs/rua_v2_review.md)

<a id="engines"></a>

## 多引擎科学站与仿真平台

<p><a href="Bevy_Sim2Sim/README.md"><img src="Godot_Sim2Sim/docs/science-station/media/overview.jpg" alt="Windpass 科学站全景（URI 配色，Bevy 与 Godot 双引擎场景）"></a></p>

三个引擎工程独立维护依赖、场景与验收，共享机器人资产与仿真契约。

| 工程 | 物理与渲染栈 | 核心内容 |
| --- | --- | --- |
| [**Bevy_Sim2Sim →**](Bevy_Sim2Sim/README.md) | Rust · **Bevy 0.20.1 / C++ Jolt 5.6.0**（+ Rapier3D 兼容 G1） | `jolt_playground` 统一实验场（Goose V3 + 20t 卡车 + 推土机/GPU 土粒原型）、`windpass_compound_v7` 科学站、9 门禁回归套件 |
| [**Godot_Sim2Sim →**](Godot_Sim2Sim/README.md) | Godot 4.7 / Jolt | MicroDuck、轮滑版与 Sai Robot 场景、维修工坊与控制训练 |
| [**Unity_Sim2Sim →**](Unity_Sim2Sim/README.md) | Unity / 团结引擎 + MuJoCo | MicroDuck 原生物理运行、ONNX 策略与交互场景 |

[Bevy 快速开始](Bevy_Sim2Sim/README.md#快速开始) · [Jolt 补丁说明](Bevy_Sim2Sim/native/jolt_bridge/PATCHES.md) · [实施计划](Bevy_Sim2Sim/docs/implementation_plan.md) · [开发交接](Bevy_Sim2Sim/docs/handoff.md) · [CPU CI](https://github.com/sgyli7/Sai_Lab/actions/workflows/bevy_sim2sim_cpu.yml)

<a id="quick-start"></a>

## 快速开始

在 Win11 本机启动 **Bevy 0.20.1 + Jolt 5.6.0** 统一实验场（含 Goose V3 全部 4 项认证技能、15° 坡/4 级台阶/空隙桥与 20t 卡车）：

```powershell
Set-Location S:\Works\Sai_Labs\Bevy_Sim2Sim
.\target\release\bevy_sim2sim.exe --robot goose --scene jolt_playground
```

```powershell
# 也可直接运行 Python/MuJoCo 3C 预览（自动发现 4 项认证技能）
C:\Users\sgyli\DGX-Restore-20261213\.venvs\sailab-sim312\Scripts\python.exe -m experiments.goose_v03_ppo.v3.runtime.teleop --tile open_rough_flat
```

<details>
<summary><b>统一实验场键位速查与 N-Skill 自动路由</b></summary>

| 按键 / 按钮 | 行为 | 路由技能 / 模式 |
| --- | --- | --- |
| `Tab` | 双向切换 Goose ↔ 推土机 | `Goose3C` / `Bulldozer` |
| `W` / `W+A` / `W+D` | 大跨步前进与转向 | `locomotion` |
| `S` / `Q` / `E` | 无死区倒退与左右横移（带 `LOCO_TO_OMNI` / `OMNI_TO_LOCO` 制动桥） | `loco_manip` |
| `Shift+W` / 松手 | 疾跑（`0.85 m/s`）与循环时钟刹车；坡道/台阶自动降档 `Walk` | `run` → `locomotion` |
| `C` / `7` / `G` | 深蹲 · 站立保持 · 抓取/放置 | `loco_manip` / `locomotion` |
| `F` / `X` / `Shift+X` | 紧急起身 / 浮动铲 · 绊倒 · 击倒测试 | `standup` / `Bulldozer` |
| `M` / `F2` / `F3` | 感知/盲走切换 · 高度图扫描 · 地形刷编辑模式 | 调试 / `FreeEdit` |
| `方向键` / `Space` | 推土机控铲（压/提/偏角）与刹车（不触发暂停） | `Bulldozer` |
| `P` / `R` / `V` / `T` | 暂停 · 重置 · 相机模式 · 切换配色 | 窗口控制 |

</details>

<details>
<summary><b>仓库目录、来源与许可</b></summary>

| 目录 | 说明 |
| --- | --- |
| [Bevy_Sim2Sim](Bevy_Sim2Sim/) | Rust Bevy 0.20.1 工程、C++ Jolt 5.6.0 桥、土体原型、Goose V3 协议与发布清单 |
| [Docs](Docs/) | SuperGPC 评估报告与 RUA / RUA v2 架构文档 |
| [experiments/goose_v03_ppo](experiments/goose_v03_ppo/) | Goose V3 训练、评估与 3C 运行时源码 |
| [experiments/rua_infra](experiments/rua_infra/) | RUA System 1.5 / 2 基础设施、座舱、评审器与评测 |
| [Godot_Sim2Sim](Godot_Sim2Sim/) | Godot / Jolt 多机器人场景、工坊与策略 |
| [Unity_Sim2Sim](Unity_Sim2Sim/) | Unity / 团结引擎与 MuJoCo 原生工程 |

- **许可**：Bevy 自研 Rust 包声明 Apache-2.0（见 [Cargo.toml](Bevy_Sim2Sim/Cargo.toml)）；Godot 与 Unity 子工程保留各自 [LICENSE](Godot_Sim2Sim/LICENSE) / [NOTICE](Godot_Sim2Sim/NOTICE) / [Unity NOTICE](Unity_Sim2Sim/NOTICE)，MicroDuck 网格须遵守上游非商业许可，Rapier 与字体保留第三方许可。
- **迁移说明**：旧 `Robot_Godot_Sim2Sim` 本地检出请先在独立分支保存改动，再切换至新仓库 `main` 并更新 `origin`。

</details>

<a id="archive"></a>

## 历史归档

<p align="center">
  <a href="Bevy_Sim2Sim/docs/goose_v03r3_ppo_v2/README.md"><img width="24%" src="Bevy_Sim2Sim/docs/media/goose_v03r3_3c_teleop_demo_14s.gif" alt="Goose V2 3C 交互演示"></a>
  <a href="Bevy_Sim2Sim/docs/goose_v03r3_ppo_v2/README.md"><img width="24%" src="Bevy_Sim2Sim/docs/media/goose_v03r3_run_verified_10s.gif" alt="Goose V2 200 Hz 奔跑盲测"></a>
  <a href="Bevy_Sim2Sim/docs/g1_milestone.md#2026-10-05-冻结十例与操作入口"><img width="24%" src="Bevy_Sim2Sim/docs/media/g1_science_station_controls_box_release_12s.gif" alt="G1 科学站搬箱与松手"></a>
  <a href="Godot_Sim2Sim/README.md"><img width="24%" src="Godot_Sim2Sim/docs/media/yard-after-overview.png" alt="Godot 维修工坊全景"></a>
</p>

<details>
<summary>V2 200 Hz 基线、G1 冻结记录与历史审计文档</summary>

- **Goose V2（200 Hz 历史基线）**：`locomotion_run.onnx` 独立 CPU 200 Hz 盲测 `235/240 (97.9%)`，`brood_squat` `96/96`。详见 [V2 文档与验收收据](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v2/README.md) · [`beak_input_rotor` 极点审计](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v2/BEAK_200HZ_INSTABILITY_REPORT.md) · [V2 3C 源码](experiments/goose_v03_ppo/v2/runtime/teleop.py)。
- **G1 科学站（URI 展示渲染与历史 VLA 实录）**：持箱行走约 `1.99 m` 并松手回归；2026-10-05 冻结十例为 T1 `3/10`、T2 `2/10`（未达 `8/10`）。详见 [G1 阶段记录](Bevy_Sim2Sim/docs/g1_milestone.md#2026-10-05-冻结十例与操作入口) · [中文操作入口](Bevy_Sim2Sim/docs/g1_station_session.md) · [G1 展示渲染](Bevy_Sim2Sim/docs/g1_uri_presentation.md)。
- **历史视频素材**：[G1 视觉搬运松手](Bevy_Sim2Sim/docs/media/g1_science_station_box_release_12s.gif) · [G1 持箱行走](Bevy_Sim2Sim/docs/media/g1_science_station_box_carry_12s.gif) · [G1 源任务搬箱](Bevy_Sim2Sim/docs/media/g1_source_box_carry_12s.gif)。

</details>
