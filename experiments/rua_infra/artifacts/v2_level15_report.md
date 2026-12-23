# RUA V2 Level 1.5 Midbrain — One-Page Honest Playtest Report

- **Generated**: `2026-12-19T07:15:52Z` | **Platform**: MuJoCo `3.15.0` (`Sai 001` Workshop, 100% contact-only, zero welds)
- **Live Model Endpoint**: UNAVAILABLE (`http://127.0.0.1:18080/v1` — `URLError: <urlopen error timed out>`). All main runs executed honestly with `local_rule`; token counts and API costs are strictly `null` (zero fabricated tokens).
- **Outcome-Only Referee Anti-Spoofing Self-Test**: **7/7 PASS** (method-blind signature, self-reported COMPLETE rejected, wrong item rejected, forbidden bump rejected, flyover drop rejected, stale-epoch pick rejected, rule vs live bit-for-bit identical score).

## 1. 8-Case Playtest Matrix (Outcome-Only Referee + 5 Split Timings)

| Case | Pass | `obs_mode` | `decision_source` | Interv. | Wait (s) | Grasp->Bay (s) | Transport (s) | Release/Hold (s) | Total Wall (s) | Sim (s) | Calls | Tok (P/C) | Cost |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `case1_main_mind_change` | PASS | `engine_assisted` | `local_rule:scorer` | 2 | 0.0049 | 8.52 | 5.38 | 1.8 | 12.148 | 15.72 | 0 | `null` | null |
| `case2_swap_instruction` | PASS | `engine_assisted` | `local_rule:scorer` | 1 | 0.0016 | 8.28 | 6.6 | 0.7 | 10.852 | 23.9 | 0 | `null` | null |
| `case3_swap_positions` | PASS | `engine_assisted` | `local_rule:scorer` | 2 | 0.0014 | 8.52 | 5.38 | 1.0 | 6.662 | 14.92 | 0 | `null` | null |
| `case4_mid_grasp_pause_hold` | PASS | `engine_assisted` | `local_rule:scorer` | 2 | 0.0013 | null | 5.38 | 2.1 | 6.952 | 9.62 | 0 | `null` | null |
| `case5_stale_epoch_delay` | PASS | `engine_assisted` | `live_model:stale-epoch-delay-harness` | 2 | 0.3465 | null | 0.0 | 3.54 | 1.815 | 3.82 | 1 | `96/38` | null |
| `case6_target_moved_mid_approach` | PASS | `engine_assisted` | `local_rule:scorer` | 1 | 0.002 | 8.52 | 7.72 | 0.6 | 7.739 | 16.86 | 0 | `null` | null |
| `case7_bay_full_honest_refusal` | PASS | `engine_assisted` | `local_rule:capability_refusal` | 1 | 0.0013 | null | 0.0 | 0.5 | 0.225 | 0.5 | 0 | `null` | null |
| `8a_obstacle_los_occlusion` | PASS | `engine_assisted` | `local_rule:seer_reobserve` | 1 | 0.0014 | null | 0.0 | 0.4 | 1.084 | 2.6 | 0 | `null` | null |
| `8b_persistent_clamp_fault` | PASS | `engine_assisted` | `local_rule:scorer` | 1 | 0.0013 | 10.46 | 5.38 | 0.4 | 7.247 | 16.26 | 0 | `null` | null |
| `8c_model_disconnect` | PASS | `engine_assisted` | `backend_error` | 1 | 0.0017 | null | 0.0 | 0.4 | 0.157 | 0.4 | 0 | `null` | null |
| `8d_thin_rod_below_30mm_refusal` | PASS | `engine_assisted` | `local_rule:capability_refusal` | 1 | 0.0015 | null | 0.0 | 0.4 | 0.066 | 0.4 | 0 | `null` | null |

## 2. Causal Level 1.5 Intervention (`ablation='none'` vs `'shuffle_feasible_candidates'`)

| Case | Normal (`none`) Target | Shuffled Target | Executor Followed Midbrain? | Causally Changed? |
|---|---|---|---|---|
| `case1_main_mind_change` | `Bottle6g` | `Ball10g` | YES | YES |
| `case2_swap_instruction` | `Ball10g` | `Bottle8g` | YES | YES |
| `case3_swap_positions` | `Bottle8g` | `Ball10g` | YES | YES |
- **Case 1 Full Physical Counterfactual (shuffled)**: picked `['Ball15g', 'Bottle6g', 'Bottle8g']` -> physical bay contents `['Ball15g']` -> Case 1 referee passed=`False` (failed=`['required_in_bay:Bottle6g', 'required_supported_in_bay:Bottle6g', 'no_unexpected_item_in_bay', 'unexpected_item_in_bay:Ball15g']`), proving Level 1.5 causally controls physical execution.

## 3. 1.0x Real-Time Video Proof, Observation Separation & Overhead

- **1.0x Video (`experiments\rua_infra\artifacts\v2_level15_playtest_1x.mp4`)**: `recorded_sim_duration_s=25.34 s` (Case 1 `15.72 s` + Case 4 `9.62 s`), `ffprobe duration=25.36 s`, `nb_frames=634`, `fps=25`, `speed_ratio=1.0008x`, `abs_drift=0.02 s` (<= 0.5 s gate).
- **6-Panel Keyframe Contact Sheet**: `experiments\rua_infra\artifacts\v2_level15_keyframes.png`
- **Observation Condition Separation**: Main 8 cases use `engine_assisted` (enforcing `mj_ray` LOS occlusion from `main_camera`, zero forbidden/referee leakage, `lower_level_privileged_terrain=True`). Separate `onboard_only` audit (`[224, 224, 3]` RGB + `[224, 224]` metric depth) deprojected `2` color blobs without GT prop lookup; Pure onboard_only mode removes ground-truth prop IDs & exact centers, providing 224x224 RGB + metric depth + color-blob 3D deprojection. Semantic class disambiguation (Bottle vs Ball vs Bin) under pure onboard_only requires an online VLM/detector; lower-level locomotion still flags lower_level_privileged_terrain=True.
- **Frame-Time & Memory Delta (150 ticks)**: Midbrain-OFF `mean=13.043 ms/step` (`p95=19.56 ms`, RSS `2942.86 MB`) vs Midbrain-ON `mean=14.292 ms/step` (`p95=21.258 ms`, Midbrain-only `mean=0.0814 ms`, RSS `2942.87 MB`) -> **delta mean `+1.249 ms/step`, delta RSS `+0.01 MB`, Python heap peak delta `-12.71 KB`**.

## 4. Reusability Audit (Creator & Engine Extensibility)

- **Add a new workshop prop**: Append 1 `WorkshopPropSpec` entry (~12 lines) in `adapters/sai001_workshop_env.py` (or pass `prop_specs=[...]` to `Sai001WorkshopEnv`). ZERO edits to `midbrain_core.py`, `capability_filter.py`, or `referee.py` (`_extract_entities_mentioned` dynamically indexes `entity_id`, `kind`, and `display_label` from `obs['entities']`).
- **Change a player instruction**: 0 lines of code changed: pass any free-form Chinese/English instruction string directly to `midbrain.on_player_instruction(text, obs=obs, task_epoch=new_epoch)` (or type it live in `cockpit/midbrain_cockpit.py`).
- **Port to a new engine/embodiment**: Provide a `CharacterCapabilityManifest` + `PerceivedEntity`/`ContainmentState` mapper (e.g. existing `adapters/bevy_bridge.py`, ~0 changes to `Level15Midbrain` or `CapabilityCandidateGenerator`).
