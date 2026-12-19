[![Sai Lab · Goose V0.3R3 V3 感知小脑、RUA 架构与多引擎科学站](Bevy_Sim2Sim/docs/media/sai_lab_cover.png)](Bevy_Sim2Sim/docs/media/sai_lab_cover.png)

<p align="center">
  <a href="#goose-v3"><b>Goose V3 小脑</b></a> · <a href="#rua"><b>RUA 架构</b></a> · <a href="#engines"><b>三引擎工程</b></a> · <a href="#quick-start"><b>快速开始</b></a> · <a href="#archive"><b>历史归档</b></a>
</p>

**Sai Lab** 多引擎具身 Sim2Sim 实验室。以 **RUA 流式通用大脑 + 100 Hz 感知 PPO 小脑**为核心，横跨 MuJoCo、Bevy/Rapier、Godot/Jolt 与 Unity 原生物理，为双足与轮腿机器人提供统一控制、3C 交互与仿真验收。

<a id="goose-v3"></a>

## Goose V0.3R3 · V3 感知小脑

<p><a href="Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/release/manifest.json"><img src="Bevy_Sim2Sim/docs/media/goose_v3_card.jpg" alt="Goose V3 · 458-D -> 18-D，50 Hz 策略 / 100 Hz 隐式 PD 物理，17×11 局部 2.5D 高程扫描，4 项认证技能。"></a></p>

**Goose V3** 将行走、疾跑、全向蹲控抓取与跌倒恢复收束进同一套 `458-D → 18-D` 感知小脑契约（`50 Hz` 策略 / `100 Hz` `implicit_kd` 物理 / `17×11` 局部 2.5D 高程扫描）。配套 MicroDuck 对齐的零冲突自定义 GLFW **3C 遥操作**支持全键盘组合与 N-Skill 自动路由，并内置相位免疫动量桥，可在前进、后退、横移、深蹲与疾跑间连续无停顿切换。

| 技能 | 实测亮点 | 认证权重 |
| --- | --- | --- |
| **StandUp (`host_v3_s11`)** | 240 轮 blind 恢复 **`76.25%`** · 复杂地形功能通过 **`70.0%`** · 稳态 ROM `99.17%` | [`standup_v3.onnx`](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/standup/standup_v3.onnx) |
| **Locomotion (`walk_v3_s15`)** | 粗糙大平地 **`4/4` 全程 14 s 存活**（均走 `4.07 m`，跨步 `118.6 mm`）· 首例 `strict` 通过 | [`locomotion_v3.onnx`](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/locomotion/locomotion_v3.onnx) |
| **Run (`run_v3_s9`)** | 鹅卵石 **`4/4` 功能通过**（零穿模）· `0.79–0.81 m/s` · 松手刹车 **`0/64` 扑倒** | [`run_v3.onnx`](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/run/run_v3.onnx) |
| **WBC (`wbc_v3_s6`)** | `W/S/Q/E` 无死区全向 · 深蹲俯仰 **`2/2` 严格通过** · CPU/GPU 纯摩擦抓箱突破 | [`loco_manip_wbc_v3.onnx`](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/wbc/loco_manip_wbc_v3.onnx) |

![Goose V3 四技能实测集锦：鹅卵石疾跑、粗糙大平地行走、深蹲俯仰、纯摩擦抓箱与起身恢复](Bevy_Sim2Sim/docs/media/goose_v03r3_v3_wave10_showcase.gif)

[**3C 遥操作源码 →**](experiments/goose_v03_ppo/v3/runtime/teleop.py) · [发布清单 `manifest.json`](Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v3/release/manifest.json) · [RUA 架构决策](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/ADR_RUA_ARCHITECTURE.md) · [V3 ABI 规范](Bevy_Sim2Sim/docs/goose_v03r3_ppo_v3/V3_ABI_SPEC.md)

当前边界：单模型 `walk_v3_s15` 在陡坡/台阶/梅花桩/沟壑盲测仍为 `0/2`；`run_v3_s9` 在 `std (48)` 上 `strict=0/48`；`wbc_v3_s6` 纯摩擦抓箱已打通 `standard`（`place=0/24`，`red` 前缘斜唇低于下喙 `3.6 mm` 物理底切）。

<a id="rua"></a>

## RUA 分层架构

Sai Lab 已正式弃用遥操作 / 模仿学习 **VLA** 主线，全面转向 **RUA（Astra 6.3 / Skydive 流式通用大脑范式）+ 感知 PPO 小脑**三层架构；历史 G1 VLA 与 `experiments/goose_v02_vla` 仅作只读档案保留。

| 层级 | 频率 | 职责与接口 |
| --- | --- | --- |
| **Layer 3 · RUA 大脑** | 事件唤醒 | 语义任务理解、高层规划与长程恢复，通过异步 Action Goal 状态机调度技能 |
| **Layer 2 · System 1.5** | `5–20 Hz` | 单次前向决策与 OOD 盯盘，消费定长 `goose-v3-sys15-v1` 状态与 4 维地形摘要 |
| **Layer 1 · PPO 小脑** | `50 Hz` / `100 Hz` | 吸收地形反射、平衡、自动起身与硬件安全包络（ROM / 功率 / 温升 / 静音喙） |

<a id="engines"></a>

## 多引擎科学站与仿真平台

<p><a href="Bevy_Sim2Sim/README.md"><img src="Godot_Sim2Sim/docs/science-station/media/overview.jpg" alt="Windpass 科学站全景（URI 配色，Bevy 与 Godot 双引擎场景）"></a></p>

三个引擎工程独立维护依赖、场景与验收，共享机器人资产与仿真契约。

| 工程 | 物理与渲染栈 | 核心内容 |
| --- | --- | --- |
| [**Bevy_Sim2Sim →**](Bevy_Sim2Sim/README.md) | Rust · Bevy 0.19 / Rapier3D | 单世界原生物理、`windpass_compound_v7` 科学站、Goose V3 协议对齐、G1 任务诊断 |
| [**Godot_Sim2Sim →**](Godot_Sim2Sim/README.md) | Godot 4.7 / Jolt | MicroDuck、轮滑版与 Sai Robot 场景、维修工坊与控制训练 |
| [**Unity_Sim2Sim →**](Unity_Sim2Sim/README.md) | Unity / 团结引擎 + MuJoCo | MicroDuck 原生物理运行、ONNX 策略与交互场景 |

[Bevy 快速开始](Bevy_Sim2Sim/README.md#快速开始) · [实施计划](Bevy_Sim2Sim/docs/implementation_plan.md) · [开发交接](Bevy_Sim2Sim/docs/handoff.md) · [CPU CI](https://github.com/sgyli7/Sai_Lab/actions/workflows/bevy_sim2sim_cpu.yml)

<a id="quick-start"></a>

## 快速开始

在 Win11 本机直接打开 Goose V3 四技能零冲突 3C 交互窗口，或进入 Bevy 科学站预览：

```powershell
# Goose V3 · 100 Hz 感知小脑 3C 交互预览（自动发现 4 项认证技能）
C:\Users\sgyli\DGX-Restore-20261213\.venvs\sailab-sim312\Scripts\python.exe -m experiments.goose_v03_ppo.v3.runtime.teleop --tile open_rough_flat
```

```bash
# Bevy 科学站预览（需要 Rust 1.98 与图形桌面）
git clone https://github.com/sgyli7/Sai_Lab.git
cd Sai_Lab/Bevy_Sim2Sim
cargo run --locked --release -- --scene science_station_preview --robot none
```

<details>
<summary><b>3C 完整键位速查与 N-Skill 自动路由</b></summary>

| 按键 / 按钮 | 行为 | 路由技能 |
| --- | --- | --- |
| `W` / `W+A` / `W+D` | 大跨步前进与转向 | `locomotion` |
| `S` / `Q` / `E` | 无死区倒退与左右横移（带 `OMNI_TO_LOCO` 动量桥） | `loco_manip` |
| `Shift+W` / 松手 | 疾跑（`0.8 m/s`）与循环时钟站立刹车 | `run` |
| `C` | 伏地蹲 / 起身（右侧 HUD 可点击 `[C] Squat/Rise`） | `loco_manip` |
| `7` / `G` / `J` | 站立保持 · 抓取/放置 · 开关喙 | `locomotion` / `loco_manip` |
| `F` / `X` / `B` | 紧急起身（最高抢占）· 推倒测试 · 盲/感知切换 | `standup` |
| `P` / `R` / `V` / `T` / `[` `]` | 暂停 · 重置 · 相机模式 · 切换地形 | 窗口控制 |

</details>

<details>
<summary><b>仓库目录、来源与许可</b></summary>

| 目录 | 说明 |
| --- | --- |
| [Bevy_Sim2Sim](Bevy_Sim2Sim/) | Rust 仿真工程、Goose V3 协议模块、科学站与发布清单 |
| [Godot_Sim2Sim](Godot_Sim2Sim/) | Godot / Jolt 多机器人场景、工坊与策略 |
| [Unity_Sim2Sim](Unity_Sim2Sim/) | Unity / 团结引擎与 MuJoCo 原生工程 |
| [experiments/goose_v03_ppo](experiments/goose_v03_ppo/) | Goose V3 训练、评估、媒体渲染与 3C 运行时源码 |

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
