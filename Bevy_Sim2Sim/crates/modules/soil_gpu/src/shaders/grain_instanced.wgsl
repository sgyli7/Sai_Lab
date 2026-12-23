// Zero-copy GPU-instanced faceted URI dirt-clod renderer for Bevy 0.20.1 / wgpu 30.
// Reads `instances_out` (32 B `GrainVisualInstance`) directly from `soil_xpbd.wgsl`
// with ZERO CPU grain readback.

struct GrainViewUniform {
    view_proj: mat4x4<f32>,
    sun_dir: vec4f,        // xyz normalized vector toward sun, w intensity
    ambient_sky: vec4f,    // rgb linear sky bounce
    ambient_ground: vec4f, // rgb linear ground bounce
}

struct GrainVisualInstance {
    pos_radius: vec4f, // [x, y, z, radius_m]; radius <= 0.001 => dead slot
    color_mat: vec4f,  // [r, g, b, visual_mat_id] (sRGB colors converted to linear here)
}

@group(0) @binding(0) var<uniform> view_u: GrainViewUniform;
@group(0) @binding(1) var<storage, read> instances: array<GrainVisualInstance>;

struct VsOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) color_lin: vec3f,
    @location(1) normal_w: vec3f,
}

fn srgb_to_linear(c: vec3f) -> vec3f {
    let lo = c / 12.92;
    let hi = pow((c + vec3f(0.055)) / 1.055, vec3f(2.4));
    return select(hi, lo, c <= vec3f(0.04045));
}

fn hash_u32(x: u32) -> f32 {
    var h = x;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return f32(h & 0x00FFFFFFu) / f32(0x01000000u);
}

fn octa_vertex(vid: u32) -> vec3f {
    // 8 triangles (24 vertices), CCW outward winding for right-handed Y-up.
    let px = vec3f(1.0, 0.0, 0.0);
    let nx = vec3f(-1.0, 0.0, 0.0);
    let py = vec3f(0.0, 1.0, 0.0);
    let ny = vec3f(0.0, -1.0, 0.0);
    let pz = vec3f(0.0, 0.0, 1.0);
    let nz = vec3f(0.0, 0.0, -1.0);
    switch vid {
        // Upper hemisphere
        case 0u: { return py; }
        case 1u: { return pz; }
        case 2u: { return px; }
        case 3u: { return py; }
        case 4u: { return px; }
        case 5u: { return nz; }
        case 6u: { return py; }
        case 7u: { return nz; }
        case 8u: { return nx; }
        case 9u: { return py; }
        case 10u: { return nx; }
        case 11u: { return pz; }
        // Lower hemisphere
        case 12u: { return ny; }
        case 13u: { return px; }
        case 14u: { return pz; }
        case 15u: { return ny; }
        case 16u: { return nz; }
        case 17u: { return px; }
        case 18u: { return ny; }
        case 19u: { return nx; }
        case 20u: { return nz; }
        case 21u: { return ny; }
        case 22u: { return pz; }
        default: { return nx; }
    }
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    var out: VsOut;
    let inst = instances[iid];
    let r = inst.pos_radius.w;
    if r <= 0.001 {
        // Degenerate vertex clipped outside NDC so inactive slots cost 0 fragments.
        out.clip_pos = vec4f(2.0, 2.0, 2.0, 1.0);
        out.color_lin = vec3f(0.0);
        out.normal_w = vec3f(0.0, 1.0, 0.0);
        return out;
    }

    // Deterministic clod rotation & subtle non-uniform aspect jitter per slot.
    let yaw = hash_u32(iid * 3u + 1u) * 6.2831853;
    let tilt = (hash_u32(iid * 3u + 2u) - 0.5) * 0.65;
    let squash = 0.78 + 0.34 * hash_u32(iid * 3u + 3u);
    let cy = cos(yaw);
    let sy = sin(yaw);
    let ct = cos(tilt);
    let st = sin(tilt);

    let face_base = (vid / 3u) * 3u;
    let p0 = octa_vertex(face_base + 0u);
    let p1 = octa_vertex(face_base + 1u);
    let p2 = octa_vertex(face_base + 2u);
    let raw_n = normalize(cross(p1 - p0, p2 - p0));

    let v_raw = octa_vertex(vid) * vec3f(1.08, squash, 0.96);
    let v_t = vec3f(v_raw.x, ct * v_raw.y - st * v_raw.z, st * v_raw.y + ct * v_raw.z);
    let v_rot = vec3f(cy * v_t.x + sy * v_t.z, v_t.y, -sy * v_t.x + cy * v_t.z);

    let n_t = vec3f(raw_n.x, ct * raw_n.y - st * raw_n.z, st * raw_n.y + ct * raw_n.z);
    let n_rot = normalize(vec3f(cy * n_t.x + sy * n_t.z, n_t.y, -sy * n_t.x + cy * n_t.z));

    let world_p = inst.pos_radius.xyz + v_rot * r;
    let shade_var = 0.90 + 0.18 * hash_u32(iid * 7u + 5u);
    out.clip_pos = view_u.view_proj * vec4f(world_p, 1.0);
    out.color_lin = srgb_to_linear(clamp(inst.color_mat.rgb, vec3f(0.0), vec3f(1.0))) * shade_var;
    out.normal_w = n_rot;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let n = normalize(in.normal_w);
    let l = normalize(view_u.sun_dir.xyz);
    // Crisp faceted dirt-clod shading matching terrain Lambert relief & cool shadow fill.
    let ndl = max(0.0, dot(n, l));
    let hemi = n.y * 0.5 + 0.5;
    let ambient = mix(view_u.ambient_ground.rgb, view_u.ambient_sky.rgb, hemi);
    let sun_tint = vec3f(1.0, 0.94, 0.84) * (ndl * view_u.sun_dir.w);
    let lit = in.color_lin * (ambient + sun_tint);
    return vec4f(lit, 1.0);
}
