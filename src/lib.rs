//! vscope-rs — a real-time 3D scene renderer ported from the original 2002 V-Scope C++ engine.
//!
//! Built on [`wgpu`] for GPU rendering and [`winit`] for windowing. The crate
//! renders an interior multi-room scene with six dynamic effects:
//! DOOM-style fire, a rippling water pool, Perlin-noise cloud overlay,
//! a billboard particle fountain, a waving flag, and a texture-warp panel.
//!
//! # Crate layout
//!
//! | Module | Responsibility |
//! |---|---|
//! | [`math`] | Custom linear-algebra types - `Vec2`, `Vec3`, `Vec4`, `Mat4`, `Quat` |
//! | `camera` (binary) | First-person camera and keyboard/mouse movement |
//! | `app` (binary) | `winit` application handler and input dispatch |
//! | `renderer` (binary) | `wgpu` GPU state, render loop, all pipeline setup |
//! | `scene` (binary) | Procedural geometry generation (rooms, walls, ceiling) |
//! | `shaders` (binary) | WGSL shader source strings as `&'static str` constants |
//! | `fire` (binary) | DOOM-style 64x64 heat-diffusion fire simulation |
//! | `water` (binary) | Discrete wave-equation 128x128 water simulation |
//! | `perlin` (binary) | Fractal Perlin-noise 128x128 texture generator |
//! | `particles` (binary) | Billboard point-sprite particle system (up to 400 particles) |
//!
//! Modules marked "(binary)" are declared in `main.rs` and are not accessible
//! from the library crate. Only the `math` module is re-exported from `lib.rs`.

pub mod math;
