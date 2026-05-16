//! WGSL shader source strings as `&'static str` constants.
//!
//! Most constants hold a complete WGSL shader passed to `wgpu::Device::create_shader_module`
//! at startup; [`SHADER_COMMON`] is a shared prefix concatenated into [`SHADER`] at compile time.
//! The naming convention mirrors the effect each shader drives.
//!
//! | Constant | Effect |
//! |---|---|
//! | [`SHADER_COMMON`] | Shared vertex shader definitions for the scene |
//! | [`SHADER`] | Scene fragment shader (Phong or toon, feature-gated) |
//! | [`SKY_SHADER`] | Skybox face shader |
//! | [`SKY_DOME_SHADER`] | Hemisphere sky dome shader |
//! | [`COMPASS_SHADER`] | Compass ring, compass arrow, and logo HUD shader |
//! | [`FIRE_SHADER`] | DOOM-fire panel shader |
//! | [`WATER_SHADER`] | Rippling water pool shader |
//! | [`FLAG_SHADER`] | Waving flag shader |
//! | [`PARTICLE_SHADER`] | Billboard particle fountain shader |
//! | [`PERLIN_SHADER`] | Perlin-noise cloud overlay shader |
//! | [`WARP_SHADER`] | Texture-warp ping-pong shader |

/// Shared WGSL declarations prepended to [`SHADER`].
///
/// Defines:
/// - `Camera` uniform (binding 0): `view_proj` matrix
/// - `Light` uniform (binding 1): position, range, diffuse, ambient
/// - Texture (`tex`) and sampler (`smp`) at group 1, bindings 0/1
/// - `VertIn` input struct (positions, normal, color, uv)
/// - `VertOut` interpolated struct (clip position, color, world_pos, normal, uv)
/// - `vs_main` vertex shader: transforms position to clip space, passes through attributes
pub const SHADER_COMMON: &str =
    // language=glsl
    r#"
struct Camera { view_proj: mat4x4<f32> }
struct Light {
    position: vec3<f32>,
    range:    f32,
    diffuse:  vec4<f32>,
    ambient:  vec4<f32>,
}
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> light:  Light;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var smp: sampler;

struct VertIn {
    @location(0) position: vec3<f32>,
    @location(1) normal:   vec3<f32>,
    @location(2) color:    vec4<f32>,
    @location(3) uv:       vec2<f32>,
}
struct VertOut {
    @builtin(position) clip_pos:  vec4<f32>,
    @location(0)       color:     vec4<f32>,
    @location(1)       world_pos: vec3<f32>,
    @location(2)       normal:    vec3<f32>,
    @location(3)       uv:        vec2<f32>,
}

@vertex fn vs_main(in: VertIn) -> VertOut {
    var out: VertOut;
    out.clip_pos  = camera.view_proj * vec4(in.position, 1.0);
    out.color     = in.color;
    out.world_pos = in.position;
    out.normal    = in.normal;
    out.uv        = in.uv;
    return out;
}
"#;

/// Scene fragment shader: Phong-style point-light shading (default, no `toon` feature).
///
/// Concatenates [`SHADER_COMMON`] with a fragment shader that computes:
/// 1. Distance attenuation: `1 - clamp(dist / range, 0, 1)`
/// 2. Lambertian term: `max(dot(N, L), 0)`
/// 3. Final color: `tex_col.rgb * vertex_col.rgb * (ambient + diffuse * N·L * atten)`
#[cfg(not(feature = "toon"))]
pub const SHADER: &str = const_format::concatcp!(
    SHADER_COMMON,
    // language=glsl
    r#"
@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let to_light = light.position - in.world_pos;
    let dist     = length(to_light);
    let atten    = 1.0 - clamp(dist / light.range, 0.0, 1.0);
    let ndotl    = max(dot(normalize(in.normal), normalize(to_light)), 0.0);
    let lit      = light.ambient.rgb + light.diffuse.rgb * (ndotl * atten);
    let tex_col  = textureSample(tex, smp, in.uv);
    return vec4(tex_col.rgb * in.color.rgb * lit, tex_col.a * in.color.a);
}
"#
);

/// Scene fragment shader: toon-shading variant (enabled by `toon` feature flag).
///
/// Concatenates [`SHADER_COMMON`] with a fragment shader that samples a 1-D
/// ramp texture (group 2) at the N·L value to produce discrete shading bands.
/// Adds `ramp_tex`/`ramp_smp` at group 2, bindings 0/1.
#[cfg(feature = "toon")]
pub const SHADER: &str = const_format::concatcp!(
    SHADER_COMMON,
    // language=glsl
    r#"
@group(2) @binding(0) var ramp_tex: texture_2d<f32>;
@group(2) @binding(1) var ramp_smp: sampler;

@fragment fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    let to_light = light.position - in.world_pos;
    let ndotl    = max(dot(normalize(in.normal), normalize(to_light)), 0.0);
    let toon     = textureSample(ramp_tex, ramp_smp, vec2(ndotl, 0.5)).r;
    let lit      = light.ambient.rgb + light.diffuse.rgb * toon;
    let tex_col  = textureSample(tex, smp, in.uv);
    return vec4(tex_col.rgb * in.color.rgb * lit, tex_col.a * in.color.a);
}
"#
);

/// WGSL shader for individual skybox faces.
///
/// Bindings: `Camera` at group 0 binding 0; face texture+sampler at group 1.
/// Vertex shader transforms position with a rotation-only view matrix (no
/// translation, so the sky never moves with the camera).
/// Fragment shader: straight texture sample.
pub const SKY_SHADER: &str =
    // language=glsl
    r#"
struct Camera { view_proj: mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var smp: sampler;

struct VertIn  { @location(0) position: vec3<f32>, @location(3) uv: vec2<f32> }
struct VertOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs_sky(in: VertIn) -> VertOut {
    var out: VertOut;
    out.clip = camera.view_proj * vec4(in.position, 1.0);
    out.uv   = in.uv;
    return out;
}
@fragment fn fs_sky(in: VertOut) -> @location(0) vec4<f32> {
    return textureSample(tex, smp, in.uv);
}
"#;

/// WGSL shader for the procedural hemisphere sky dome.
///
/// No texture - color is computed analytically in the fragment shader.
/// Passes world-space Y to the fragment stage; fragment maps Y to `[0, 1]`
/// over the range `[0, 30]` and lerps from horizon grey-blue to zenith blue.
pub const SKY_DOME_SHADER: &str =
    // language=glsl
    r#"
struct Camera { view_proj: mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;

struct VertIn  { @location(0) position: vec3<f32> }
struct VertOut { @builtin(position) clip: vec4<f32>, @location(0) world_y: f32 }

@vertex fn vs_dome(in: VertIn) -> VertOut {
    var out: VertOut;
    out.clip   = camera.view_proj * vec4(in.position, 1.0);
    out.world_y = in.position.y;
    return out;
}
@fragment fn fs_dome(in: VertOut) -> @location(0) vec4<f32> {
    let t = clamp(in.world_y / 30.0, 0.0, 1.0);
    return vec4(mix(vec3(0.7, 0.75, 0.8), vec3(0.2, 0.5, 0.9), t), 1.0);
}
"#;

/// WGSL shader for the compass HUD (ring, arrow) and logo overlay.
///
/// Simple 2-D textured quad shader with no camera transform (NDC input).
/// Exposes two fragment entry points:
/// - `fs_compass`: straight texture sample (used for compass ring and arrow)
/// - `fs_logo`: texture sample with alpha scaled to `192/255` (semi-transparent logo)
pub const COMPASS_SHADER: &str =
    // language=glsl
    r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;

struct VertIn  { @location(0) pos: vec2<f32>, @location(1) uv: vec2<f32> }
struct VertOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs_compass(in: VertIn) -> VertOut {
    var out: VertOut;
    out.clip = vec4(in.pos, 0.0, 1.0);
    out.uv   = in.uv;
    return out;
}
@fragment fn fs_compass(in: VertOut) -> @location(0) vec4<f32> {
    return textureSample(tex, smp, in.uv);
}
@fragment fn fs_logo(in: VertOut) -> @location(0) vec4<f32> {
    let c = textureSample(tex, smp, in.uv);
    return vec4(c.rgb, c.a * (192.0 / 255.0));
}
"#;

/// WGSL shader for the DOOM-style fire panel.
///
/// Textured world-space quad; the fire texture is uploaded from CPU each frame.
/// Fragment shader: straight texture sample (color mapping done on the CPU side
/// in [`fire::Fire::palette`]).
pub const FIRE_SHADER: &str =
    // language=glsl
    r#"
struct Camera { view_proj: mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var smp: sampler;

struct VertIn {
    @location(0) position: vec3<f32>,
    @location(3) uv:       vec2<f32>,
}
struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0)       uv:       vec2<f32>,
}

@vertex fn vs_fire(in: VertIn) -> VertOut {
    var out: VertOut;
    out.clip_pos = camera.view_proj * vec4(in.position, 1.0);
    out.uv       = in.uv;
    return out;
}

@fragment fn fs_fire(in: VertOut) -> @location(0) vec4<f32> {
    return textureSample(tex, smp, in.uv);
}
"#;

/// WGSL shader for the rippling water pool.
///
/// Uses two textures:
/// - `height_tex` (group 1): greyscale height map updated each frame
/// - `floor_tex` (group 2): static floor texture refracted by the water surface
///
/// Fragment shader computes finite-difference gradients from adjacent height
/// samples (offset 1/128), scales by 3.0 to get a UV displacement, then samples
/// the floor texture at the displaced coordinate. Applies a blue tint
/// `(0.65, 0.82, 1.0)` and 78% opacity.
pub const WATER_SHADER: &str =
    // language=glsl
    r#"
struct Camera { view_proj: mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var height_tex: texture_2d<f32>;
@group(1) @binding(1) var height_smp: sampler;
@group(2) @binding(0) var floor_tex:  texture_2d<f32>;
@group(2) @binding(1) var floor_smp:  sampler;

struct VertIn  { @location(0) position: vec3<f32>, @location(3) uv: vec2<f32> }
struct VertOut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs_water(in: VertIn) -> VertOut {
    var out: VertOut;
    out.clip_pos = camera.view_proj * vec4(in.position, 1.0);
    out.uv = in.uv;
    return out;
}

@fragment fn fs_water(in: VertOut) -> @location(0) vec4<f32> {
    let d  = 1.0 / 128.0;
    let h  = textureSample(height_tex, height_smp, in.uv).r;
    let hx = textureSample(height_tex, height_smp, in.uv + vec2(d, 0.0)).r;
    let hy = textureSample(height_tex, height_smp, in.uv + vec2(0.0, d)).r;
    let disp = vec2(hx - h, hy - h) * 3.0;
    let col = textureSample(floor_tex, floor_smp, in.uv + disp);
    return vec4(col.rgb * vec3(0.65, 0.82, 1.0), 0.78);
}
"#;

/// WGSL shader for the waving flag.
///
/// Bindings: `FlagUniform` at group 0 (view_proj + time); flag texture+sampler at group 1.
///
/// Fragment shader applies a 2-D UV warp driven by `u.time` to simulate waving:
/// - `dx = sin((uv.y * 128 + time*100) * TAU/128) * (10/128)`
/// - `dy = sin((uv.x * 128 + time*100) * TAU/128) * (20/128)`
pub const FLAG_SHADER: &str =
    // language=glsl
    r#"
struct FlagUniform {
    view_proj: mat4x4<f32>,
    time: f32,
}
@group(0) @binding(0) var<uniform> u: FlagUniform;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var smp: sampler;

struct VertIn  { @location(0) position: vec3<f32>, @location(3) uv: vec2<f32> }
struct VertOut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs_flag(in: VertIn) -> VertOut {
    var out: VertOut;
    out.clip_pos = u.view_proj * vec4(in.position, 1.0);
    out.uv = in.uv;
    return out;
}

const TAU: f32 = 6.28318530;

@fragment fn fs_flag(in: VertOut) -> @location(0) vec4<f32> {
    let phase = u.time * 100.0;
    let dx = sin((in.uv.y * 128.0 + phase) * TAU / 128.0) * (10.0 / 128.0);
    let dy = sin((in.uv.x * 128.0 + phase) * TAU / 128.0) * (20.0 / 128.0);
    return textureSample(tex, smp, vec2(in.uv.x + dx, in.uv.y + dy));
}
"#;

/// WGSL shader for billboard particle sprites.
///
/// Each vertex carries position (world-space billboard corner), RGBA color,
/// and UV. Fragment shader multiplies vertex alpha by the sprite texture alpha
/// so the Gaussian-blob sprite shape controls the fade-out at particle edges.
pub const PARTICLE_SHADER: &str =
    // language=glsl
    r#"
struct Camera { view_proj: mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var smp: sampler;

struct VertIn  { @location(0) position: vec3<f32>, @location(1) color: vec4<f32>, @location(2) uv: vec2<f32> }
struct VertOut { @builtin(position) clip: vec4<f32>, @location(0) color: vec4<f32>, @location(1) uv: vec2<f32> }

@vertex fn vs_particle(in: VertIn) -> VertOut {
    var out: VertOut;
    out.clip  = camera.view_proj * vec4(in.position, 1.0);
    out.color = in.color;
    out.uv    = in.uv;
    return out;
}
@fragment fn fs_particle(in: VertOut) -> @location(0) vec4<f32> {
    let t = textureSample(tex, smp, in.uv);
    return vec4(in.color.rgb, in.color.a * t.a);
}
"#;

/// WGSL shader for the Perlin-noise cloud overlay.
///
/// Simple textured world-space quad; the noise texture is regenerated and
/// uploaded from CPU each frame. Fragment shader: straight texture sample
/// (the blue tint and alpha are baked into the CPU-generated pixel data).
pub const PERLIN_SHADER: &str =
    // language=glsl
    r#"
struct Camera { view_proj: mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var smp: sampler;

struct VertIn  { @location(0) position: vec3<f32>, @location(3) uv: vec2<f32> }
struct VertOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs_perlin(in: VertIn) -> VertOut {
    var out: VertOut;
    out.clip = camera.view_proj * vec4(in.position, 1.0);
    out.uv   = in.uv;
    return out;
}
@fragment fn fs_perlin(in: VertOut) -> @location(0) vec4<f32> {
    return textureSample(tex, smp, in.uv);
}
"#;

/// WGSL shader for the texture-warp ping-pong effect.
///
/// Fullscreen (NDC) 2-D quad. Reads the previous warp frame via jittered UV
/// coordinates (set by `make_warp_grid`) to produce a shimmering distortion.
/// The result is written to the other ping-pong texture for the next frame.
pub const WARP_SHADER: &str =
    // language=glsl
    r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;

struct VertIn  { @location(0) pos: vec2<f32>, @location(1) uv: vec2<f32> }
struct VertOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex fn vs_warp(in: VertIn) -> VertOut {
    var out: VertOut;
    out.clip = vec4(in.pos, 0.0, 1.0);
    out.uv = in.uv;
    return out;
}
@fragment fn fs_warp(in: VertOut) -> @location(0) vec4<f32> {
    return textureSample(tex, smp, in.uv);
}
"#;
