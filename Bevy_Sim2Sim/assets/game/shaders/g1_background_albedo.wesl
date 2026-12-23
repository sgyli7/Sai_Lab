import bevy_pbr::render::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
    forward_io::{VertexOutput, FragmentOutput},
};

struct BackgroundAlbedo {
    tint_and_add: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> albedo: BackgroundAlbedo;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var<uniform> warehouse_color_roughness: vec4<f32>;

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    if warehouse_color_roughness.w > 0.5 {
        let gray = dot(pbr.material.base_color.rgb, vec3(0.3, 0.59, 0.11));
        pbr.material.base_color = vec4(
            mix(pbr.material.base_color.rgb, vec3(gray), warehouse_color_roughness.x)
                * albedo.tint_and_add.rgb,
            pbr.material.base_color.a,
        );
        pbr.material.perceptual_roughness = mix(
            warehouse_color_roughness.y, warehouse_color_roughness.z,
            pbr.material.perceptual_roughness,
        );
    }
    pbr.material.base_color = vec4(
        max(pbr.material.base_color.rgb + albedo.tint_and_add.rgb * albedo.tint_and_add.a, vec3(0.)),
        pbr.material.base_color.a,
    );
    pbr.material.base_color = alpha_discard(pbr.material.flags, pbr.material.alpha_cutoff, pbr.material.base_color);
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
