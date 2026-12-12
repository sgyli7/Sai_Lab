# Goose V0.3R3 280 — 统一 V2 PPO 技能与 3C 零冲突 MuJoCo 交互控制

本目录归档 **Goose V0.3R3 280** 在统一 `266-D -> 18-D`（`50 Hz` 策略 / `200 Hz` 官方 CPU MuJoCo 3.15.0 + FP64 36V `Drive`）契约下的已认证模型、评测收据、上游 `beak_input_rotor` 物理缺陷审计，以及面向机械高仿真游戏标准的 **3C（Camera + Control + Character）定制 GLFW 零冲突遥操作**实现。

## 1. 当前验收状态总览（诚实口径）

| 技能 / 模块 | 状态 | 验证证据与核心指标 | 产物 |
| --- | --- | --- | --- |
| **`run`（鸟腿真腾空动态奔跑）** | **已通过完整盲测** | 独立 CPU 200 Hz 盲测 **`235/240 (97.9%)`**，12/12 格 `>= 18/20`；8/8 前代对比均值 **`0.7751 >= 0.7241 m/s`**；Speed Sweep `0.70 m/s` `4/4`（`0.7601 m/s`）、`0.80 m/s` `4/4`（`0.8362 m/s`）；零撑杆（`vaulting_count = 0`） | [locomotion_run.onnx](models/run/locomotion_run.onnx) · [run_final_summary.json](run_final_summary.json) |
| **`brood_squat`（伏地蹲立）** | **已通过** | 独立评测 **`96/96`** | [actor.onnx](models/brood_squat/actor.onnx) |
| **3C 零冲突自定义 GLFW 遥操作** | **已通过 3 级自验收** | 独立定制 `GLFW + mjv/mjr`（AST 强制零 `mujoco.viewer` / `launch_passive`）；`pytest 36/36`；39.6s 全连招无头回放 `falls=0`、`quiet_beak_violations=0`、`max_blend_delta=0.0532 rad`、`p99=1.48 ms`；本机 `DISPLAY=:1` 实窗启动 `rc=0` | [goose_v03r3_3c_demo_1x.json](goose_v03r3_3c_demo_1x.json) · [glfw_smoke_display1.json](glfw_smoke_display1.json) · [manifest.json](manifest.json) |
| **`walk`（全向稳健步行 + 5 轴头颈 + 全高停步）** | **在研（可热替换）** | 当前 3C 演示默认使用 `stage2_terrain_v41` 回退权重；为消除原 `5.41 steps/s` 小碎步审美问题，已完成 `0.95 Hz` 正主导有界奖励 `stage1_stately_v7` 代码与本地预检，待 Colab 跑完 `600u` + Stage 2 地形微调并盲测替换 | `experiments/goose_v03_ppo/v2/walk/` |
| **`standup`（四向护头起身）** | **在研（可热替换）** | 当前 3C 演示默认使用 `ppo_4dir_noninv_v16` 回退权重；已修复 `qadr17` + 边界 `FastWorld` + 正主导 PPO 精调（`colab_polish.py`），待 Colab 完成 `v17` 与 Option A 16 格盲测 | `experiments/goose_v03_ppo/v2/standup/` |
| **`pickup`（三色货物抓取搬运）** | **在研（`CF_IMPLICIT_KD`）** | 冻结 200 Hz 植物上 `beak_input_rotor` 存在显式 `kd` 离散不稳定极点（`max\|eig\| = 2.9399`，见报告）；已在隐式阻尼反事实植物 `CF_IMPLICIT_KD`（`max\|eig\| = 0.4954`）上通过 `7/7 [BC-CHECK]` 与 4 阶段本地预检（`iter12_v50_bc_ready`），待 Colab 跑完 `500u` PPO + 12 格盲测 | [BEAK_200HZ_INSTABILITY_REPORT.md](BEAK_200HZ_INSTABILITY_REPORT.md) · `experiments/goose_v03_ppo/v2/pickup/` |

## 2. 3C 交互控制键位与快速启动

- **严禁使用 `mujoco.viewer`**：`experiments/goose_v03_ppo/v2/runtime/teleop.py` 完全基于自定义 `GLFW + mjv_updateScene / mjr_render / mjr_overlay` 接管键鼠与镜头，**零 MuJoCo 默认热键冲突**。
- **核心键位（全支持组合键与对立键互消、失焦自动清键）**：
  - `W` / `S`：前进 / 后退
  - `A` / `D`：左转 / 右转（Turn）
  - `Q` / `E`：左平移 / 右平移（Strafe）
  - `Shift + W`：加速疾跑（无缝切换 `locomotion_run.onnx`，松手平稳刹车回全高站立）
  - 组合键示例：`W+A`（前走左拐）、`W+D`（前走右拐）、`W+Q/E`、`S+A/D`、`Shift+W+A/D`
  - 技能与镜头：`C` 伏地蹲/自动起身、`方向键 + I/K` 5 轴头颈（`H` 回中）、`B` 安全护栏张嘴、`F` 摔倒起身、`X` 测试推倒、`G` 抓取/放下（配合 `--cargo` 与 `--cf-implicit-beak-kd`）、`V` 切换相机模式（追尾 / 自由环绕 / 近景检视）、`F1` 帮助面板、`Space` 暂停、`R` 重置、`Esc` 退出

```bash
# 需配置 PYTHONPATH 包含 Sai_Lab 及 Goose V0.3R3 MuJoCo 3.15.0 运行覆盖层
# 另需外部非 Git 资产：Bevy_Sim2Sim/artifacts/goose_v03r3_280_handoff_20261130 (1.5 GB 硬件模型包)
# 以及 runtime_overlays (goose_source007_plane315_001 与 upstream315)，可从迁移备份盘一键解压恢复。
OMP_NUM_THREADS=1 python -m experiments.goose_v03_ppo.v2.runtime.teleop

# 无头确定性连招回放并导出 1x HUD 演示视频
OMP_NUM_THREADS=1 python -m experiments.goose_v03_ppo.v2.runtime.teleop \
  --headless --script combo --out-json /tmp/3c_combo.json --record-mp4 /tmp/3c_combo.mp4
```

## 3. 上游物理审计

完整 18 轴 `mj_fullM` 200 Hz 离散特征值分析与反事实验证见：
- [BEAK_200HZ_INSTABILITY_REPORT.md](BEAK_200HZ_INSTABILITY_REPORT.md)
- [beak_pole_audit.json](beak_pole_audit.json)
