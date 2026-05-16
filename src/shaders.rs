pub const SHADER_COMMON: &str = r#"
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

#[cfg(not(feature = "toon"))]
pub const SHADER: &str = const_format::concatcp!(
    SHADER_COMMON,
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

#[cfg(feature = "toon")]
pub const SHADER: &str = const_format::concatcp!(
    SHADER_COMMON,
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

pub const SKY_SHADER: &str = r#"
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

pub const SKY_DOME_SHADER: &str = r#"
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

pub const COMPASS_SHADER: &str = r#"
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

pub const FIRE_SHADER: &str = r#"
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

pub const WATER_SHADER: &str = r#"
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

pub const FLAG_SHADER: &str = r#"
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

pub const PARTICLE_SHADER: &str = r#"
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

pub const PERLIN_SHADER: &str = r#"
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

pub const WARP_SHADER: &str = r#"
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
