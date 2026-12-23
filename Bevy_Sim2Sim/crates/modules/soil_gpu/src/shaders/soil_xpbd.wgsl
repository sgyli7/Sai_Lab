// M3 Bevy 0.20.1 / wgpu 30 GPU XPBD loose-grain compute solver.
//
// Layout contracts:
//   - `Grain` is exactly 144 B (9 x vec4), matching `soil_sim_minigame::GpuGrainState`.
//   - `GrainVisualInstance` is exactly 32 B (2 x vec4), matching
//     `rendering_minigame::soil_visual::GrainVisualInstance` for zero-copy GPU instancing.
//   - `feedback_outbox` fits strictly inside < 4 KB (64-word header + up to 112 deposits).
//   - Uses 7 storage buffers (<= WebGPU baseline limit of 8).

const FIXED_POINT_SCALE: f32 = 4096.0;
const HASH_BUCKETS: u32 = 131072u; // 2^17
const HASH_MASK: u32 = 131071u;
const HASH_CELL_INV: f32 = 8.0; // 0.125 m bucket width
const MAX_NEIGHBORS: u32 = 12u;
const MAX_TOOLS: u32 = 8u;
const TERRAIN_GRID_SIZE: i32 = 384;
const DEPOSIT_HEADER_WORDS: u32 = 64u;
const DEPOSIT_STRIDE_WORDS: u32 = 8u;

struct ToolBody {
    edge: vec4f,     // xyz tool origin/edge at t1, w active (1.0 / 0.0)
    right: vec4f,    // xyz axis, w restitution
    up: vec4f,       // xyz axis, w friction
    front: vec4f,    // xyz axis, w kind (1.0=dozer blade, 2.0=box/plate, 3.0=robot capsule/box)
    motion: vec4f,   // xyz macro displacement (t1 - t0), w track tread velocity
    size: vec4f,     // half_x, height_or_half_y, half_z, compliance_or_pressure_pa
    prev_rot: vec4f, // xyzw quaternion rotating curr frame to prev frame
}

struct Params {
    limits: vec4u,   // [grain_capacity, max_deposits, substeps, tool_count]
    step: vec4f,     // [dt_sub, dt_macro, compliance, relaxation]
    terrain: vec4f,  // [origin_x, origin_z, cell_size, grid_size_f]
    misc: vec4f,     // [substep_index_f, gravity_mps2, max_speed_mps, deposit_dwell_s]
    tools: array<ToolBody, 8>,
}

struct Grain {
    p: vec4f,      // xyz world pos (m), w radius (m); w <= 0 => inactive slot
    v: vec4f,      // xyz vel (m/s), w mass (kg)
    start: vec4f,  // xyz substep start pos, w substep flag
    spin: vec4f,   // xyz angvel (rad/s), w spin angle (rad)
    tag: vec4u,    // [generation, material_id, still_ticks, contacts]
    law: vec4f,    // [static_mu, kinetic_mu, rolling_mu, cohesion]
    aux: vec4f,    // [age_s, wetness, floor_impulse, nearest_tool_clearance]
    burial: vec4f, // [cap_depression, support_rise, tool_contact, accum_path]
    still: vec4f,  // [ref_x, ref_gap_y, ref_z, dwell_s]
}

struct GrainVisualInstance {
    pos_radius: vec4f, // [x, y, z, radius_m]
    color_mat: vec4f,  // [r, g, b, visual_mat_id (0=dirt, 1=sand, 2=clay, 3=gravel)]
}

@group(0) @binding(0) var<uniform> cfg: Params;
@group(0) @binding(1) var<storage, read_write> grains_in: array<Grain>;
@group(0) @binding(2) var<storage, read_write> grains_out: array<Grain>;
@group(0) @binding(3) var<storage, read_write> hash_head: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> hash_next: array<u32>;
@group(0) @binding(5) var<storage, read> heightfield: array<f32>;
@group(0) @binding(6) var<storage, read_write> feedback_outbox: array<atomic<i32>>;
@group(0) @binding(7) var<storage, read_write> instances_out: array<GrainVisualInstance>;

fn live(g: Grain) -> bool {
    return g.p.w > 0.0;
}

fn rest_radius(g: Grain) -> f32 {
    return max(0.005, g.p.w - g.burial.x);
}

fn cell_coord(p: vec3f) -> vec3i {
    return vec3i(floor(p * HASH_CELL_INV));
}

fn hash_cell(c: vec3i) -> u32 {
    let h = u32(c.x) * 73856093u ^ u32(c.y) * 19349663u ^ u32(c.z) * 83492791u;
    return h & HASH_MASK;
}

fn sample_hf_cell(ix: i32, iz: i32) -> f32 {
    let cx = clamp(ix, 0, TERRAIN_GRID_SIZE - 1);
    let cz = clamp(iz, 0, TERRAIN_GRID_SIZE - 1);
    return heightfield[u32(cz * TERRAIN_GRID_SIZE + cx)];
}

fn sample_height(p: vec3f) -> f32 {
    let origin = cfg.terrain.xy;
    let inv_cell = 1.0 / max(1.0e-5, cfg.terrain.z);
    let max_coord = cfg.terrain.w - 1.001;
    let fx = clamp((p.x - origin.x) * inv_cell - 0.5, 0.0, max_coord);
    let fz = clamp((p.z - origin.y) * inv_cell - 0.5, 0.0, max_coord);
    let x0 = i32(floor(fx));
    let z0 = i32(floor(fz));
    let tx = fx - f32(x0);
    let tz = fz - f32(z0);
    let h00 = sample_hf_cell(x0, z0);
    let h10 = sample_hf_cell(x0 + 1, z0);
    let h01 = sample_hf_cell(x0, z0 + 1);
    let h11 = sample_hf_cell(x0 + 1, z0 + 1);
    let hx0 = mix(h00, h10, tx);
    let hx1 = mix(h01, h11, tx);
    return mix(hx0, hx1, tz);
}

fn sample_normal(p: vec3f) -> vec3f {
    let e = max(0.05, cfg.terrain.z * 0.5);
    let hx0 = sample_height(p - vec3f(e, 0.0, 0.0));
    let hx1 = sample_height(p + vec3f(e, 0.0, 0.0));
    let hz0 = sample_height(p - vec3f(0.0, 0.0, e));
    let hz1 = sample_height(p + vec3f(0.0, 0.0, e));
    return normalize(vec3f(hx0 - hx1, 2.0 * e, hz0 - hz1));
}

fn mat_restitution(mat_id: u32) -> f32 {
    // soil_sim material ids: 0=dirt, 2=clay, 3=sand, 4=gravel (1 treated as sand fallback).
    if mat_id == 4u {
        return 0.22; // gravel
    } else if mat_id == 3u || mat_id == 1u {
        return 0.10; // sand
    } else if mat_id == 2u {
        return 0.02; // clay
    }
    return 0.04; // dirt
}

fn visual_color_and_id(mat_id: u32) -> vec4f {
    // Match `rendering_minigame::soil_visual::GrainVisualInstance`:
    //   0.0 = dirt, 1.0 = sand, 2.0 = clay, 3.0 = gravel.
    if mat_id == 4u {
        return vec4f(0.596, 0.529, 0.463, 3.0);
    } else if mat_id == 3u || mat_id == 1u {
        return vec4f(0.843, 0.706, 0.490, 1.0);
    } else if mat_id == 2u {
        return vec4f(0.612, 0.353, 0.259, 2.0);
    }
    return vec4f(0.651, 0.443, 0.275, 0.0);
}

fn add_impulse_pair(tool_idx: u32, impulse: vec3f, torque: vec3f) {
    let base = 4u + tool_idx * 6u;
    let ji = vec3i(round(clamp(impulse, vec3f(-500.0), vec3f(500.0)) * FIXED_POINT_SCALE));
    let ti = vec3i(round(clamp(torque, vec3f(-500.0), vec3f(500.0)) * FIXED_POINT_SCALE));
    atomicAdd(&feedback_outbox[base + 0u], ji.x);
    atomicAdd(&feedback_outbox[base + 1u], ji.y);
    atomicAdd(&feedback_outbox[base + 2u], ji.z);
    atomicAdd(&feedback_outbox[base + 3u], ti.x);
    atomicAdd(&feedback_outbox[base + 4u], ti.y);
    atomicAdd(&feedback_outbox[base + 5u], ti.z);
}

fn quat_rotate(v: vec3f, q: vec4f) -> vec3f {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

fn tool_rotation_at(t: ToolBody, h: f32) -> vec4f {
    return normalize(mix(t.prev_rot, vec4f(0.0, 0.0, 0.0, 1.0), clamp(h, 0.0, 1.0)));
}

fn tool_closest_offset(t: ToolBody, world_p: vec3f, h: f32) -> vec3f {
    let q = tool_rotation_at(t, h);
    let q_inv = vec4f(-q.xyz, q.w);
    let rel = quat_rotate(world_p - t.edge.xyz + t.motion.xyz * (1.0 - clamp(h, 0.0, 1.0)), q_inv);
    var local_p = vec3f(dot(t.right.xyz, rel), dot(t.up.xyz, rel), dot(t.front.xyz, rel));
    if t.front.w == 1.0 {
        // Parabolic bulldozer moldboard curvature matching dirtTown `soil.wgsl`.
        let y_clamped = clamp(local_p.y, 0.0, t.size.y);
        local_p.z -= 0.144 * y_clamped * (y_clamped - t.size.y);
    }
    let lo = vec3f(-t.size.x, select(-t.size.y, 0.0, t.front.w == 1.0), -t.size.z);
    let hi = vec3f(t.size.x, t.size.y, t.size.z);
    var offset = local_p - clamp(local_p, lo, hi);
    if dot(offset, offset) < 1.0e-12 {
        // Inside tool volume: eject outward along front face (blade) or upward (box).
        if t.front.w == 1.0 {
            offset.z = select(-0.001, 0.001, local_p.z >= 0.0);
        } else {
            offset.y = 0.001;
        }
    }
    return quat_rotate(t.right.xyz * offset.x + t.up.xyz * offset.y + t.front.xyz * offset.z, q);
}

@compute @workgroup_size(64)
fn clear_hash(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i < HASH_BUCKETS {
        atomicStore(&hash_head[i], 0u);
    }
}

@compute @workgroup_size(64)
fn predict_and_hash(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= cfg.limits.x {
        return;
    }
    var g = grains_in[i];
    if !live(g) {
        return;
    }
    let dt = cfg.step.x;
    let sub = cfg.misc.x;
    if sub <= 0.5 {
        g.aux.z = 0.0;
        g.aux.w = 10.0;
        g.burial.z = 0.0;
        g.burial.w = 0.0;
    }
    g.start = vec4f(g.p.xyz, sub + 1.0);
    if g.tag.z < 4u {
        g.v.y -= cfg.misc.y * dt;
        g.p = vec4f(g.p.xyz + g.v.xyz * dt, g.p.w);
    }
    grains_in[i] = g;
    let b = hash_cell(cell_coord(g.p.xyz));
    hash_next[i] = atomicExchange(&hash_head[b], i + 1u);
}

@compute @workgroup_size(64)
fn xpbd_solve(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= cfg.limits.x {
        return;
    }
    var g = grains_in[i];
    if !live(g) {
        grains_out[i] = g;
        return;
    }
    let dt = cfg.step.x;
    let sub_h = (cfg.misc.x + 1.0) / f32(max(1u, cfg.limits.z));
    let iw_i = 1.0 / max(0.001, g.v.w);
    let alpha = cfg.step.z / max(1.0e-12, dt * dt);
    let relax = cfg.step.w;
    let tool_count = min(cfg.limits.w, MAX_TOOLS);

    // Check wake conditions for sleeping grains (terrain excavation OR tool proximity).
    let was_sleeping = g.tag.z >= 4u;
    var awake = !was_sleeping;
    if was_sleeping {
        let gap_bed = abs(g.p.y - rest_radius(g) - sample_height(g.p.xyz));
        if gap_bed >= 0.008 {
            awake = true;
        }
        for (var t = 0u; t < tool_count; t++) {
            let tool = cfg.tools[t];
            if tool.edge.w <= 0.0 {
                continue;
            }
            let off = tool_closest_offset(tool, g.p.xyz, sub_h);
            let d = length(off);
            g.aux.w = min(g.aux.w, d);
            if d < g.p.w + 0.015 {
                awake = true;
            }
        }
    }

    var p = g.p.xyz;
    var spin = g.spin.xyz;
    var corr = vec3f(0.0);
    var torque_spin = vec3f(0.0);
    var contact_count = 0u;

    if awake {
        if was_sleeping {
            g.tag.z = 0u;
        }
        let base_cell = cell_coord(p);
        var neighbor_idx: array<u32, 12>;
        var neighbor_pen: array<f32, 12>;
        var kept = 0u;

        for (var dz = -1; dz <= 1; dz++) {
            for (var dy = -1; dy <= 1; dy++) {
                for (var dx = -1; dx <= 1; dx++) {
                    let b = hash_cell(base_cell + vec3i(dx, dy, dz));
                    var m = atomicLoad(&hash_head[b]);
                    var guard = 0u;
                    while m != 0u && guard < 64u {
                        guard += 1u;
                        let j = m - 1u;
                        m = hash_next[j];
                        if j == i {
                            continue;
                        }
                        let o = grains_in[j];
                        if !live(o) {
                            continue;
                        }
                        let d_vec = p - o.p.xyz;
                        let span = g.p.w + o.p.w;
                        let reach = span + 0.008;
                        let d2 = dot(d_vec, d_vec);
                        if d2 >= reach * reach {
                            continue;
                        }
                        let pen = span - sqrt(max(1.0e-12, d2));
                        if kept < MAX_NEIGHBORS {
                            neighbor_idx[kept] = j;
                            neighbor_pen[kept] = pen;
                            kept += 1u;
                        } else {
                            var worst = 0u;
                            for (var k = 1u; k < MAX_NEIGHBORS; k++) {
                                if neighbor_pen[k] < neighbor_pen[worst] {
                                    worst = k;
                                }
                            }
                            if pen > neighbor_pen[worst] {
                                neighbor_idx[worst] = j;
                                neighbor_pen[worst] = pen;
                            }
                        }
                    }
                }
            }
        }

        contact_count = kept;
        for (var k = 0u; k < kept; k++) {
            let o = grains_in[neighbor_idx[k]];
            let d_vec = p - o.p.xyz;
            let dist = max(1.0e-6, length(d_vec));
            let dir = d_vec / dist;
            let span = g.p.w + o.p.w;
            let gap = dist - span;
            let iw_j = 1.0 / max(0.001, o.v.w);
            let w_sum = iw_i + iw_j;

            if gap < 0.0 {
                let dl = (-gap) / (w_sum + alpha) * relax;
                corr += iw_i * dir * dl;
                let rel_step = (p - g.start.xyz) - (o.p.xyz - o.start.xyz);
                let tang = rel_step - dir * dot(rel_step, dir);
                let t_len = length(tang);
                if t_len > 1.0e-6 {
                    let mu_s = min(g.law.x, o.law.x);
                    let mu_k = min(g.law.y, o.law.y);
                    let max_t = max(0.0, dl * w_sum);
                    let shear_mag = select(min(t_len, mu_k * max_t), t_len, t_len < mu_s * max_t);
                    let shear = (tang / t_len) * shear_mag * 0.25;
                    corr -= iw_i * (shear / w_sum);
                    torque_spin += cross(dir, shear) * (iw_i / w_sum) / max(0.01, g.p.w * dt);
                }
            } else {
                let cohesion = min(g.law.w, o.law.w) * (1.0 + min(g.aux.y, o.aux.y) * 0.35);
                let min_r = min(g.p.w, o.p.w);
                if cohesion > 0.0 && gap < 0.08 * min_r {
                    let pull = min(0.0005, cohesion * 0.00015 * dt * dt);
                    corr -= dir * pull;
                }
            }
        }

        let norm_relax = 1.0 / max(1.0, f32(contact_count) * 0.35);
        p += corr * norm_relax;
        spin += torque_spin * norm_relax;

        // Swept dynamic tool/blade/robot contacts + fixed-point 4096 reaction impulse.
        for (var t = 0u; t < tool_count; t++) {
            let tool = cfg.tools[t];
            if tool.edge.w <= 0.0 {
                continue;
            }
            let off = tool_closest_offset(tool, p, sub_h);
            let dist = max(1.0e-5, length(off));
            g.aux.w = min(g.aux.w, dist);
            if dist < g.p.w {
                let normal = off / dist;
                let depth = g.p.w - dist;
                let rel_v = (p - g.start.xyz) - tool.motion.xyz / f32(max(1u, cfg.limits.z));
                let tang = rel_v - normal * dot(rel_v, normal);
                let t_len = length(tang);
                let mu = select(tool.up.w, 0.18 + 0.07 * g.aux.y, tool.front.w == 1.0);
                let friction_push = select(vec3f(0.0), tang * min(0.35, mu * depth / max(t_len, 1.0e-6)), t_len > 1.0e-6);
                let push = normal * depth - friction_push;
                p += push;
                g.burial.z = 1.0;
                g.tag.z = 0u;

                // Reaction impulse on tool is opposite to push applied to grain.
                let j_react = -push * g.v.w / max(1.0e-6, dt);
                let lever = p - tool.edge.xyz;
                add_impulse_pair(t, j_react, cross(lever, j_react));
            }
        }

        // Heightfield surface contact with Coulomb friction (no spontaneous bounce).
        let r_rest = rest_radius(g);
        let floor_h = sample_height(p) + r_rest;
        if p.y < floor_h {
            let pen = floor_h - p.y;
            let n = sample_normal(p);
            let drift = p.xz - g.start.xz;
            let d_len = length(drift);
            if d_len > 1.0e-6 {
                let max_s = max(0.0, pen);
                let f_frac = select(min(1.0, g.law.y * max_s / d_len), 1.0, d_len < g.law.x * max_s);
                p.x -= drift.x * f_frac * 0.6;
                p.z -= drift.y * f_frac * 0.6;
            }
            p.y = sample_height(p) + r_rest;
            g.aux.z += g.v.w * min(pen, 0.005) / max(1.0e-6, dt);
            spin *= max(0.0, 1.0 - dt * 4.0 * g.law.z);
        }
    }

    let s_len = length(spin);
    if s_len > 36.0 {
        spin *= 36.0 / s_len;
    }
    g.p = vec4f(p, g.p.w);
    g.spin = vec4f(spin, g.spin.w);
    g.tag.w = contact_count;
    grains_out[i] = g;
}

@compute @workgroup_size(64)
fn velocity_and_restitution(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= cfg.limits.x {
        return;
    }
    var g = grains_out[i];
    if !live(g) {
        grains_in[i] = g;
        return;
    }
    let dt = cfg.step.x;
    var v = (g.p.xyz - g.start.xyz) / max(1.0e-6, dt);
    let r_rest = rest_radius(g);
    let floor_h = sample_height(g.p.xyz) + r_rest;

    // Clean ground impact restitution differentiated by soil material (Dirt/Sand/Clay/Gravel).
    if g.burial.z == 0.0 && g.tag.w == 0u && g.p.y <= floor_h + 0.001 {
        let n = sample_normal(g.p.xyz);
        let v_in = dot(g.v.xyz, n);
        if v_in < -19.62 * dt {
            let e = mat_restitution(g.tag.y);
            let target_vn = -v_in * e;
            let cur_vn = dot(v, n);
            if target_vn > cur_vn {
                v += n * (target_vn - cur_vn);
            }
        }
    }

    let speed = length(v);
    if speed > cfg.misc.z {
        v *= cfg.misc.z / speed;
    }
    if g.p.y <= floor_h + 0.001 && length(v) < 0.038 {
        v = vec3f(0.0);
    }
    g.spin.w += length(g.spin.xyz) * dt;
    g.burial.w += length(g.p.xyz - g.start.xyz);
    g.v = vec4f(v, g.v.w);
    g.p = vec4f(clamp(g.p.xyz, vec3f(-23.85, -3.0, -23.85), vec3f(23.85, 23.0, 23.85)), g.p.w);
    grains_in[i] = g;
}

@compute @workgroup_size(64)
fn report_and_emit_instances(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= cfg.limits.x {
        return;
    }
    var g = grains_in[i];
    if !live(g) {
        instances_out[i] = GrainVisualInstance(vec4f(0.0), vec4f(0.0));
        return;
    }
    let pos = g.p.xyz;
    let r_rest = rest_radius(g);
    let gap = pos.y - r_rest - sample_height(pos);
    let ref_pt = vec3f(pos.x, gap, pos.z);
    let tool_count = min(cfg.limits.w, MAX_TOOLS);
    for (var t = 0u; t < tool_count; t++) {
        let tool = cfg.tools[t];
        if tool.edge.w <= 0.0 {
            continue;
        }
        let d = length(tool_closest_offset(tool, pos, 1.0));
        g.aux.w = min(g.aux.w, d);
    }

    // Residence dwell timer (0.1 s dwell / 2 cm radius / 0.50 m tool clearance).
    let eligible = abs(gap) < 0.008 && g.aux.w > 0.50;
    if !eligible || g.still.w <= 0.0 || distance(ref_pt, g.still.xyz) > 0.02 {
        g.still = vec4f(ref_pt, select(0.0, cfg.step.y, eligible));
    } else {
        g.still.w = min(1.0, g.still.w + cfg.step.y);
    }

    let quiet = g.burial.w < 0.002
        && length(g.v.xyz) < 0.11
        && length(g.spin.xyz) < 3.0
        && g.aux.w > 0.15
        && abs(gap) < 0.008;
    g.tag.z = select(0u, min(g.tag.z + 1u, 255u), quiet);
    if g.tag.z >= 4u {
        g.v = vec4f(0.0, 0.0, 0.0, g.v.w);
    }

    if g.tag.z >= 4u && g.still.w + 1.0e-4 >= cfg.misc.w && eligible {
        let d_idx = atomicAdd(&feedback_outbox[0], 1);
        if u32(d_idx) < cfg.limits.y {
            let k = DEPOSIT_HEADER_WORDS + u32(d_idx) * DEPOSIT_STRIDE_WORDS;
            let vol = 0.00125;
            atomicStore(&feedback_outbox[k + 0u], bitcast<i32>(pos.x));
            atomicStore(&feedback_outbox[k + 1u], bitcast<i32>(pos.y));
            atomicStore(&feedback_outbox[k + 2u], bitcast<i32>(pos.z));
            atomicStore(&feedback_outbox[k + 3u], bitcast<i32>(vol));
            atomicStore(&feedback_outbox[k + 4u], i32(g.tag.y));
            atomicStore(&feedback_outbox[k + 5u], i32(i));
            atomicStore(&feedback_outbox[k + 6u], i32(g.tag.x));
            atomicStore(&feedback_outbox[k + 7u], bitcast<i32>(0.25));
            // Tombstone slot 1-to-1 on handoff so deposited mass never inflates.
            g.p.w = 0.0;
            g.v = vec4f(0.0);
            grains_in[i] = g;
            instances_out[i] = GrainVisualInstance(vec4f(0.0), vec4f(0.0));
            return;
        }
    }

    if g.tag.z < 4u {
        atomicAdd(&feedback_outbox[2], 1);
    }
    grains_in[i] = g;
    // Direct zero-copy GPU visual instance write.
    instances_out[i] = GrainVisualInstance(vec4f(pos, g.p.w), visual_color_and_id(g.tag.y));
}
