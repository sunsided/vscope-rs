//! Custom linear-algebra module.
//!
//! Provides 2-D, 3-D, and 4-D float vectors, a 4x4 column-major matrix, and
//! a unit quaternion - all ported from the original 2002 V-Scope C++ engine. Designed as a drop-in
//! replacement for the subset of `glam` previously used by this crate; API
//! mirrors glam's naming conventions.
//!
//! # Coordinate conventions
//!
//! - Right-handed coordinate system (+X right, +Y up, -Z into screen).
//! - Matrices are column-major (matches WGSL/OpenGL/Vulkan memory layout).
//! - Angles are always in radians.

pub mod mat4;
pub mod quat;
pub mod vec2;
pub mod vec3;
pub mod vec4;

/// Flat re-export of [`mat4::Mat4`].
#[allow(unused_imports)]
pub use mat4::Mat4;
/// Flat re-export of [`quat::Quat`].
#[allow(unused_imports)]
pub use quat::Quat;
/// Flat re-export of [`vec2::Vec2`].
#[allow(unused_imports)]
pub use vec2::Vec2;
/// Flat re-export of [`vec3::Vec3`].
#[allow(unused_imports)]
pub use vec3::Vec3;
/// Flat re-export of [`vec4::Vec4`].
#[allow(unused_imports)]
pub use vec4::Vec4;
