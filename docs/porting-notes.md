# Porting Notes: V-Scope to Rust + wgpu

Target stack: Rust, wgpu (WebGPU), winit, glam (or custom math), WGSL shaders.

Overall feasibility: high. The original engine is small, the "hard" parts from 2002
(math from scratch, pipeline setup) are solved problems today.

Rough timeline estimate:
- Demo scene running with feature parity: 2-4 weekends
- Full engine module parity: 2-3 months of evenings

---

## Direct ports (no rethinking needed)

| Original | Rust equivalent | Notes |
|----------|----------------|-------|
| `VECTOR2/3/4`, `MATRIX4`, `QUATERNION` | `glam::Vec2/3/4`, `Mat4`, `Quat` - or thin custom wrappers | Done in a week |
| `AABBOX3`, `AABSPHERE3`, `VIEWCONE`, `PLANE`, `POLYGON3`, `TRIANGLE3` | Pure Rust structs, no GPU dep | Straight translation |
| `LINESEG`, linemath, interpolation, fastassort constants | Pure Rust | `fastmath` intrinsics replaced by compiler auto-vectorisation |
| `CreateQuad*` / `CreateTri*` scene helpers | Same functions, same vertex data | 906-vertex scene ports verbatim |
| `TIMER`, `FPSTIMER` | `std::time::Instant` | `RDTSCTIMER` - skip, not needed |
| `WINDOW` + message pump | `winit::EventLoop` + `Window` | |
| Keyboard input (DirectInput) | `winit::event::KeyboardInput` | |
| Radix sort (`WideFloatRadixSort`) | Rust trait + sort, or `rayon` | `IVSFloatComparable` becomes a trait |
| `DLLIST` | `std::collections::LinkedList` or `Vec` | |
| Build counter (`Versionsverwaltung`) | `build.rs` incrementing a file | Same concept, idiomatic Rust |

---

## Needs rethinking (not hard, just different)

### Fixed-function lighting is gone

D3D9 `SetLight` / `SetMaterial` / `SelectLightingEnabled` have no wgpu equivalent.
All lighting must move into WGSL shaders.

The original light setup in Main.cpp (point light at camera position, diffuse only,
range 10, ambient 0x00202020) translates directly to a uniform buffer:

```wgsl
struct Light {
    position:  vec3<f32>,
    direction: vec3<f32>,
    diffuse:   vec4<f32>,
    range:     f32,
    ambient:   vec4<f32>,
}
```

Write one Phong/diffuse-only fragment shader to start. Toon shading can follow.

### Texture lock/unlock pattern (2D effects)

Fire, water, flag, Perlin noise effects all wrote directly into texture memory via
D3D9 `Lock()` / `Unlock()`. wgpu equivalent:

1. Allocate a CPU-side `Vec<u8>` as the pixel buffer.
2. Run the effect simulation against that buffer each frame (same logic as original).
3. Upload via `queue.write_texture(...)`.

Slightly more verbose, same end result. No staging buffer management needed for
write-only per-frame textures - `write_texture` handles it.

### Vertex buffer update pattern

D3D9 `Lock` / `memcpy` / `Unlock` becomes `queue.write_buffer(...)` or a mapped
staging buffer. For static geometry (the scene) create once and never update.
For dynamic geometry (particles, 2D effects) use `COPY_DST` usage + `write_buffer`.

### Render state machine

D3D9 was stateful: `SetRenderState`, `SetTextureStageState`, `SetTexture`.
wgpu is pipeline-based: each distinct state combination needs a `RenderPipeline`.

For the demo scene, two pipelines cover everything:
- `pipeline_scene`: depth test on, lighting shader, texture bound
- `pipeline_hud`: depth test off, alpha blend, 2D projection

Plan bind groups early - this is where most early wgpu friction comes from.

### Shader language

Original toon shader (`toonshader.vsh`, VS 1.1 assembly) in WGSL:

```wgsl
// Vertex shader - toon/cel shading
@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_normal = normalize((uniforms.normal_matrix * vec4(in.normal, 0.0)).xyz);
    let light_dir    = normalize(uniforms.light_dir);
    let diffuse      = max(dot(world_normal, -light_dir), 0.0);
    out.position     = uniforms.mvp * vec4(in.position, 1.0);
    out.toon_coord   = vec2(diffuse, 0.5);  // 1D lookup into toon ramp texture
    out.color        = uniforms.material_color;
    return out;
}
```

The toon ramp texture (1D gradient) replaces the original `c9` constant color.

---

## Crate recommendations

| Need | Crate |
|------|-------|
| GPU | `wgpu` |
| Window + events | `winit` |
| Math | `glam` (drop-in for Vec/Mat/Quat; SIMD-backed) |
| Image / DDS loading | `image` + `ddsfile` |
| Noise | `noise` (replaces `perlinnoise/`) |

The original `MEMMANAGER` / `MEMMANAGERDYN` - skip entirely. Rust ownership handles this.

---

## Risk areas

**wgpu bind group model** - steepest part of the learning curve. D3D9 was stateful
(`SetTexture(0, tex)`); wgpu requires pre-declared bind group layouts and explicit
`set_bind_group` calls. Expect the first 1-2 weeks to be fighting this. After that,
the pattern becomes mechanical.

**Depth/stencil format** - original used `D3DFMT_D24S8`. wgpu equivalent is
`TextureFormat::Depth24PlusStencil8` (or `Depth32Float` for better portability).

**Coordinate system** - original scene is Y-up, -Z forward (D3D convention). wgpu
follows WebGPU convention: Y-up, -Z forward, NDC Z in [0,1] (not [-1,1] like OpenGL).
Projection matrix must use the wgpu/D3D Z range, not OpenGL's. `glam::Mat4::perspective_rh`
with wgpu clip space is correct.

**Gamma / color space** - wgpu surface format is typically `Bgra8UnormSrgb` on desktop.
The original vertex colors were linear `D3DCOLOR_XRGB`. Apply sRGB awareness in the
swap chain config or the colors will look washed out.
