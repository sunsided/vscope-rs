# vscope-rs

A faithful Rust port of "the new V-Scope" - a real-time 3D demo engine written by
me in C++/DirectX 9 between May 2002 and November 2003 in order to learn 3D game programming.

The original reached build 2199 on its last logged run (2003-11-09) before being
shelved. This project reconstructs it on a modern GPU stack: wgpu (WebGPU), winit,
and WGSL shaders, with no legacy dependencies.

## Screenshots

![Full level overview with skybox](.readme/map-top-skybox.png)

<table>
  <tr>
    <td><img src=".readme/retro-fire.png" alt="DOOM-style fire with billboard particles"/></td>
    <td><img src=".readme/flag-water-perlin.png" alt="Waving flag, rippling water, Perlin-noise ceiling"/></td>
  </tr>
  <tr>
    <td><img src=".readme/different-floor-levels.png" alt="Multi-level corridor geometry"/></td>
    <td><img src=".readme/map-top-skydome.png" alt="Top-down view with gradient skydome"/></td>
  </tr>
</table>

## What it renders

An interior scene of three rooms connected by corridors (906 hard-coded vertices,
matching the original `scene.h::CreateScene()` exactly), with six dynamic effects
running in real time:

| Effect | Implementation |
|--------|---------------|
| DOOM-style fire | 64x64 heat diffusion, CPU-simulated, uploaded to GPU each frame |
| Rippling water pool | 128x128 discrete wave equation, dual height-field buffers |
| Perlin-noise clouds | 128x128 fractal noise (4 octaves), scrolls over time |
| Billboard particles | Up to 400 point-sprite quads, Xorshift32 RNG, Euler physics |
| Waving flag | Sine-wave cloth simulation per vertex |
| Texture-warp panel | UV distortion pre-pass into an off-screen render target |

The scene also has a skybox (toggle between 6-face cube and gradient dome), a
point light tracking the camera, diffuse shading, DXT1/DXT3/DXT5-compressed textures
for floor, walls, and ceiling (loaded directly from the original `.dds` files in the
reference submodules), a HUD compass, and the classic engine logo overlay.

An optional toon/cel-shading mode (`--features toon`) replaces the diffuse pass with
a 1D ramp texture lookup, replicating the `toonshader.vsh` VS 1.1 assembly shader
from the original engine.

## The original engine

The original "the new V-Scope" was a complete redesign of an even older engine,
started from scratch on 2002-05-24. It was built with Visual Studio 2002/2003 and
the DirectX 9 SDK. Key characteristics:

- **Custom math library**: `VECTOR2/3/4`, `MATRIX4`, `QUATERNION` with SSE2 intrinsics
- **Fixed-function lighting**: D3D9 `SetLight` / `SetMaterial`, point light at camera
- **2D effects via texture lock**: Fire, water, flag, Perlin noise all wrote directly
  into D3D9 locked texture memory; the CPU simulation ran against a `Vec<u8>` and the
  result was uploaded each frame
- **Vertex shader**: `toonshader.vsh` (VS 1.1 assembly) for cel shading
- **Build counter**: VB.NET pre-build tool incremented a version header each build
- **Scene**: 906 vertices described entirely in C++ via `CreateQuadXZ/XY/YZ` helpers

The original source lives in the `reference/` submodule (full engine history,
2001-2011) and a second `reference-2/` submodule (SVN snapshot, 2015). Both contain
byte-for-byte identical engine source.

## Porting approach

Rather than using glam or another math crate, the linear algebra types were ported
directly from the original engine's C++ implementation. `Vec2`, `Vec3`, `Vec4`,
`Mat4`, and `Quat` in `src/math/` are faithful translations, including the same
projection matrix conventions and quaternion normalization logic. This ensures numeric
behavior matches the original rather than deferring to a third-party library's choices.

Each 2D effect follows the same pattern as the original:

1. A CPU-side `Vec<u8>` pixel buffer holds the simulation state.
2. The simulation runs each frame (same algorithm as the C++ engine).
3. `queue.write_texture(...)` uploads the result to a `wgpu::Texture`.
4. A full-screen quad or surface mesh samples the texture in WGSL.

All shaders are written in WGSL and live in `src/shaders.rs` as `&'static str`
constants. There are no external shader files at runtime.

## Building and running

```sh
cargo run
```

Requires a system with a wgpu-compatible GPU. On Linux, Vulkan or DX12 back-ends are
used automatically. The window opens at 800x600 and locks the cursor.

To build with toon shading:

```sh
cargo run --features toon
```

To build documentation:

```sh
task doc        # build
task doc:open   # build and open in browser
```

## Controls

| Key / Input | Action |
|-------------|--------|
| W / A / S / D | Move forward / left / backward / right |
| Mouse | Look (yaw and pitch, sensitivity 0.002 rad/pixel) |
| 1 | Toggle sky (6-face skybox / gradient dome) |
| Escape | Quit |

The cursor is locked while the window has focus and released when focus is lost.

## Module overview

```
src/
  main.rs        Entry point: env_logger, winit event loop
  app.rs         ApplicationHandler: window lifecycle, keyboard/mouse dispatch
  renderer.rs    wgpu State: all pipelines, bind groups, render loop
  scene.rs       Procedural geometry (rooms, corridors, 906 vertices)
  shaders.rs     WGSL shader sources as &'static str constants
  camera.rs      First-person camera: yaw/pitch, view matrix, movement
  fire.rs        DOOM-style 64x64 fire simulation
  water.rs       128x128 discrete wave-equation water simulation
  perlin.rs      Fractal Perlin-noise 128x128 texture generator
  particles.rs   Billboard particle system (up to 400 particles)
  math/
    mod.rs       Re-exports: Vec2, Vec3, Vec4, Mat4, Quat
    vec2.rs      2-component float vector
    vec3.rs      3-component float vector
    vec4.rs      4-component float vector
    mat4.rs      4x4 column-major matrix (projection, view, world)
    quat.rs      Unit quaternion for rotation
```

## Tech stack

| Role | Crate |
|------|-------|
| GPU rendering | wgpu 29 |
| Windowing | winit 0.30 |
| Async executor (wgpu init) | pollster |
| GPU data casting | bytemuck |
| Compile-time string formatting | const_format |
| Logging | env_logger, log |
| DDS loading | hand-rolled (no crate): reads DDS header, maps DXT1/3/5 fourcc to `wgpu::TextureFormat`, uploads mip 0 directly |

## Development timeline (original engine)

| Date | Milestone |
|------|-----------|
| 2002-05-24 | Project restart - full redesign from scratch |
| 2002-07-15 | 2D effects: fire, water, flag, PerlinNoise |
| 2003-05-21 | ParticleStorm working |
| 2003-06-22 | DirectX 9 migration |
| 2003-06-25 | 906-vertex test scene, first run at 18 FPS |
| 2003-11-09 | Last logged run, build 2199 |

## Author

Markus Mayer - original C++ engine (2002-2003) and this Rust port.
