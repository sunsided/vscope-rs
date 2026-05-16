//! Procedural multi-room scene geometry - faithful port of CreateScene() from
//! the original 2002 V-Scope C++ engine's scene.h.
//!
//! Generates a static 906-vertex mesh split into three draw ranges:
//! - [`FLOOR_RANGE`]: horizontal floor quads (0..255)
//! - [`WALL_RANGE`]: vertical wall quads (255..651)
//! - [`CEILING_RANGE`]: horizontal ceiling quads (651..906)
//!
//! All geometry is built from [`push_quad`] / [`push_tri`] calls that compute
//! face normals automatically via the cross product.

use crate::math::Vec3;

/// Floor Y coordinate.
const FY: f32 = 0.0;
/// Ceiling Y coordinate (full-height rooms).
const CY: f32 = 3.0;
/// Gangway (corridor) ceiling Y coordinate - lower than room ceiling.
const GY: f32 = 2.5;
/// Podest (raised platform) Y coordinate.
const PY: f32 = 1.25;

/// Floor surface color: light grey, fully opaque.
const FLOOR: [f32; 4] = [0.75, 0.75, 0.75, 1.0];
/// Ceiling color: light blue-grey tint, fully opaque.
const CEILING: [f32; 4] = [0.75, 0.75, 0.90, 1.0];
/// Wall color: light pink-grey tint, fully opaque.
const WALL: [f32; 4] = [0.90, 0.75, 0.75, 1.0];

/// Scene geometry vertex.
///
/// `#[repr(C)]` ensures the layout matches the WGSL shader's vertex input:
/// - location 0: `position` (Float32x3, offset 0)
/// - location 1: `normal`   (Float32x3, offset 12)
/// - location 2: `color`    (Float32x4, offset 24)
/// - location 3: `uv`       (Float32x2, offset 40)
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    /// World-space position.
    pub position: [f32; 3],
    /// Face normal (computed per-triangle via cross product).
    pub normal: [f32; 3],
    /// RGBA surface color (constant per surface type).
    pub color: [f32; 4],
    /// Texture coordinates derived from world position.
    pub uv: [f32; 2],
}

/// Packed wgpu vertex attribute descriptors for [`Vertex`].
const ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    0 => Float32x3,  // position
    1 => Float32x3,  // normal
    2 => Float32x4,  // color
    3 => Float32x2,  // uv
];

impl Vertex {
    /// Returns the wgpu vertex buffer layout descriptor for [`Vertex`].
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTRS,
        }
    }
}

/// Vertex index range for floor geometry (255 vertices, 85 triangles).
pub const FLOOR_RANGE: std::ops::Range<u32> = 0..255;
/// Vertex index range for wall geometry (396 vertices, 132 triangles).
pub const WALL_RANGE: std::ops::Range<u32> = 255..651;
/// Vertex index range for ceiling geometry (255 vertices, 85 triangles).
pub const CEILING_RANGE: std::ops::Range<u32> = 651..906;

/// Constructs a [`Vec3`] - shorthand used throughout scene generation.
fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Pushes a quad as two triangles (6 vertices) into `out`.
///
/// Vertices are ordered TL-TR-BL (triangle 1) and TR-BR-BL (triangle 2),
/// which is standard counter-clockwise winding for a front-facing polygon.
/// Normals are computed independently per triangle via the cross product so
/// that slightly skewed quads still have correct per-face shading.
///
/// UV coordinates are derived by calling `uv_fn` on each world-space vertex
/// position, allowing different mappings (XZ, XY, YZ) per surface orientation.
fn push_quad(
    out: &mut Vec<Vertex>,
    tl: Vec3,
    tr: Vec3,
    bl: Vec3,
    br: Vec3,
    uv_fn: fn(Vec3) -> [f32; 2],
    color: [f32; 4],
) {
    let n1 = (tr - tl).cross(bl - tl).normalize_or_zero();
    let n2 = (bl - br).cross(tr - br).normalize_or_zero();
    let n1 = n1.to_array();
    let n2 = n2.to_array();
    out.push(Vertex {
        position: tl.to_array(),
        normal: n1,
        color,
        uv: uv_fn(tl),
    });
    out.push(Vertex {
        position: tr.to_array(),
        normal: n1,
        color,
        uv: uv_fn(tr),
    });
    out.push(Vertex {
        position: bl.to_array(),
        normal: n1,
        color,
        uv: uv_fn(bl),
    });
    out.push(Vertex {
        position: tr.to_array(),
        normal: n2,
        color,
        uv: uv_fn(tr),
    });
    out.push(Vertex {
        position: br.to_array(),
        normal: n2,
        color,
        uv: uv_fn(br),
    });
    out.push(Vertex {
        position: bl.to_array(),
        normal: n2,
        color,
        uv: uv_fn(bl),
    });
}

/// Pushes a single triangle (3 vertices) into `out`.
///
/// Normal is computed as `(right - top).cross(left - top).normalize()`,
/// giving a front-facing normal for CCW winding.
fn push_tri(
    out: &mut Vec<Vertex>,
    top: Vec3,
    right: Vec3,
    left: Vec3,
    uv_fn: fn(Vec3) -> [f32; 2],
    color: [f32; 4],
) {
    let n = (right - top)
        .cross(left - top)
        .normalize_or_zero()
        .to_array();
    out.push(Vertex {
        position: top.to_array(),
        normal: n,
        color,
        uv: uv_fn(top),
    });
    out.push(Vertex {
        position: right.to_array(),
        normal: n,
        color,
        uv: uv_fn(right),
    });
    out.push(Vertex {
        position: left.to_array(),
        normal: n,
        color,
        uv: uv_fn(left),
    });
}

/// UV mapping using world XZ - used for horizontal (floor/ceiling) surfaces.
fn uv_xz(p: Vec3) -> [f32; 2] {
    [p.x, p.z]
}
/// UV mapping using world XY - used for walls facing the Z axis.
fn uv_xy(p: Vec3) -> [f32; 2] {
    [p.x, p.y]
}
/// UV mapping using world ZY - used for walls facing the X axis.
fn uv_yz(p: Vec3) -> [f32; 2] {
    [p.z, p.y]
}

/// Push a horizontal quad (floor/ceiling) using XZ UV mapping.
fn qxz(o: &mut Vec<Vertex>, tl: Vec3, tr: Vec3, bl: Vec3, br: Vec3, c: [f32; 4]) {
    push_quad(o, tl, tr, bl, br, uv_xz, c);
}
/// Push a Z-facing vertical quad using XY UV mapping.
fn qxy(o: &mut Vec<Vertex>, tl: Vec3, tr: Vec3, bl: Vec3, br: Vec3, c: [f32; 4]) {
    push_quad(o, tl, tr, bl, br, uv_xy, c);
}
/// Push an X-facing vertical quad using ZY UV mapping.
fn qyz(o: &mut Vec<Vertex>, tl: Vec3, tr: Vec3, bl: Vec3, br: Vec3, c: [f32; 4]) {
    push_quad(o, tl, tr, bl, br, uv_yz, c);
}
/// Push a horizontal triangle (floor/ceiling gap fill) using XZ UV mapping.
fn txz(o: &mut Vec<Vertex>, top: Vec3, right: Vec3, left: Vec3, c: [f32; 4]) {
    push_tri(o, top, right, left, uv_xz, c);
}

/// Generates the complete static scene mesh - ported from CreateScene() in scene.h.
///
/// Builds exactly 906 vertices in three sections:
/// - Floor (`o[0..255]`): 42 quads + 5 triangles at Y = [`FY`] or [`PY`]
/// - Walls (`o[255..651]`): 66 quads at full height ([`CY`]) or gangway height ([`GY`])
/// - Ceiling (`o[651..906]`): 42 quads + 5 triangles at Y = [`CY`] or [`GY`]
///
/// The scene consists of three main rooms connected by corridors, including a
/// raised podest (platform) in room 3. `debug_assert!` checks verify exact
/// vertex counts at each section boundary.
pub fn generate_scene() -> Vec<Vertex> {
    let mut o: Vec<Vertex> = Vec::with_capacity(906);

    // ---- Floor ----------------------------------------------------------------

    // Room 1
    qxz(
        &mut o,
        v(0., FY, -1.),
        v(2., FY, -1.),
        v(0., FY, -4.),
        v(2., FY, -4.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(2., FY, -1.),
        v(4., FY, -1.),
        v(2., FY, -4.),
        v(4., FY, -4.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(4., FY, -1.),
        v(7., FY, -1.),
        v(4., FY, -4.),
        v(7., FY, -4.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(0., FY, -4.),
        v(2., FY, -4.),
        v(0., FY, -6.),
        v(2., FY, -6.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(2., FY, -4.),
        v(4., FY, -4.),
        v(2., FY, -6.),
        v(4., FY, -6.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(4., FY, -4.),
        v(7., FY, -4.),
        v(4., FY, -6.),
        v(7., FY, -6.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(0., FY, -6.),
        v(2., FY, -6.),
        v(0., FY, -8.),
        v(2., FY, -8.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(2., FY, -6.),
        v(4., FY, -6.),
        v(2., FY, -8.),
        v(4., FY, -8.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(4., FY, -6.),
        v(7., FY, -6.),
        v(4., FY, -8.),
        v(7., FY, -8.),
        FLOOR,
    );
    // Room 3
    qxz(
        &mut o,
        v(6., FY, -14.),
        v(9., FY, -14.),
        v(6., FY, -16.),
        v(9., FY, -16.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(9., FY, -14.),
        v(11., FY, -14.),
        v(9., FY, -16.),
        v(11., FY, -16.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(11., FY, -14.),
        v(14., FY, -14.),
        v(11., FY, -16.),
        v(14., FY, -16.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(6., FY, -16.),
        v(9., FY, -16.),
        v(6., FY, -18.),
        v(9., FY, -18.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(9., FY, -16.),
        v(11., FY, -16.),
        v(9., FY, -18.),
        v(11., FY, -18.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(11., FY, -16.),
        v(14., FY, -16.),
        v(11., FY, -18.),
        v(14., FY, -18.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(6., PY, -18.),
        v(9., PY, -18.),
        v(6., PY, -21.),
        v(9., PY, -21.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(9., PY, -18.),
        v(11., PY, -18.),
        v(9., PY, -21.),
        v(11., PY, -21.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(11., PY, -18.),
        v(14., PY, -18.),
        v(11., PY, -21.),
        v(14., PY, -21.),
        FLOOR,
    );
    // Room 2
    qxz(
        &mut o,
        v(18., FY, 0.),
        v(20., FY, 0.),
        v(18., FY, -2.),
        v(20., FY, -2.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(20., FY, 0.),
        v(23., FY, 0.),
        v(20., FY, -2.),
        v(23., FY, -2.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(23., FY, 0.),
        v(26., FY, 0.),
        v(23., FY, -2.),
        v(26., FY, -2.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(20., FY, -2.),
        v(23., FY, -2.),
        v(20., FY, -6.),
        v(23., FY, -6.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(23., FY, -2.),
        v(26., FY, -2.),
        v(23., FY, -6.),
        v(26., FY, -6.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(20., FY, -6.),
        v(23., FY, -6.),
        v(20., FY, -10.),
        v(23., FY, -10.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(23., FY, -6.),
        v(26., FY, -6.),
        v(23., FY, -10.),
        v(26., FY, -10.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(16., FY, -6.),
        v(20., FY, -6.),
        v(16., FY, -8.),
        v(20., FY, -8.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(16., FY, -8.),
        v(20., FY, -8.),
        v(16., FY, -10.),
        v(20., FY, -10.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(14., FY, -6.),
        v(16., FY, -6.),
        v(14., FY, -7.),
        v(16., FY, -7.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(14., FY, -7.),
        v(16., FY, -7.),
        v(14., FY, -10.),
        v(16., FY, -10.),
        FLOOR,
    );
    // Corridor 1
    qxz(
        &mut o,
        v(7., FY, -4.),
        v(9., FY, -4.),
        v(7., FY, -6.),
        v(9., FY, -6.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(9., FY, -4.),
        v(11., FY, -4.),
        v(9., FY, -6.),
        v(11., FY, -6.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(11., FY, -4.),
        v(13., FY, -4.),
        v(11., FY, -6.),
        v(13., FY, -6.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(13., FY, -4.),
        v(14., FY, -4.),
        v(13., FY, -6.),
        v(14., FY, -6.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(14., FY, -4.),
        v(16., FY, -4.),
        v(14., FY, -6.),
        v(16., FY, -6.),
        FLOOR,
    );
    // Corridor 2
    qxz(
        &mut o,
        v(9., FY, -13.),
        v(11., FY, -13.),
        v(9., FY, -14.),
        v(11., FY, -14.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(9., FY, -11.),
        v(11., FY, -11.),
        v(9., FY, -13.),
        v(11., FY, -13.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(9., FY, -9.),
        v(11., FY, -9.),
        v(9., FY, -11.),
        v(11., FY, -11.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(11., FY, -6.),
        v(13., FY, -7.),
        v(9., FY, -8.),
        v(11., FY, -9.),
        FLOOR,
    );
    qxz(
        &mut o,
        v(13., FY, -6.),
        v(14., FY, -6.),
        v(13., FY, -7.),
        v(14., FY, -7.),
        FLOOR,
    );
    // Corridor 3
    qxz(
        &mut o,
        v(17., FY, 0.),
        v(18., FY, -2.),
        v(15., FY, -2.),
        v(16., FY, -4.),
        FLOOR,
    );
    // Gap fills: corridor 2
    txz(
        &mut o,
        v(9., FY, -8.),
        v(11., FY, -9.),
        v(9., FY, -9.),
        FLOOR,
    );
    txz(
        &mut o,
        v(11., FY, -6.),
        v(13., FY, -6.),
        v(13., FY, -7.),
        FLOOR,
    );
    txz(
        &mut o,
        v(13., FY, -7.),
        v(14., FY, -7.),
        v(14., FY, -8.),
        FLOOR,
    );
    // Gap fills: corridor 3
    txz(
        &mut o,
        v(15., FY, -2.),
        v(16., FY, -4.),
        v(13., FY, -4.),
        FLOOR,
    );
    txz(
        &mut o,
        v(17., FY, 0.),
        v(18., FY, 0.),
        v(18., FY, -2.),
        FLOOR,
    );

    debug_assert_eq!(o.len(), 255, "floor vertex count");

    // ---- Walls ----------------------------------------------------------------

    // Room 1 south (z = -1)
    qxy(
        &mut o,
        v(0., CY, -1.),
        v(2., CY, -1.),
        v(0., FY, -1.),
        v(2., FY, -1.),
        WALL,
    );
    qxy(
        &mut o,
        v(2., CY, -1.),
        v(4., CY, -1.),
        v(2., FY, -1.),
        v(4., FY, -1.),
        WALL,
    );
    qxy(
        &mut o,
        v(4., CY, -1.),
        v(7., CY, -1.),
        v(4., FY, -1.),
        v(7., FY, -1.),
        WALL,
    );
    // Room 1 north (z = -8)
    qxy(
        &mut o,
        v(2., CY, -8.),
        v(0., CY, -8.),
        v(2., FY, -8.),
        v(0., FY, -8.),
        WALL,
    );
    qxy(
        &mut o,
        v(4., CY, -8.),
        v(2., CY, -8.),
        v(4., FY, -8.),
        v(2., FY, -8.),
        WALL,
    );
    qxy(
        &mut o,
        v(7., CY, -8.),
        v(4., CY, -8.),
        v(7., FY, -8.),
        v(4., FY, -8.),
        WALL,
    );
    // Room 1 east (x = 0)
    qyz(
        &mut o,
        v(0., CY, -4.),
        v(0., CY, -1.),
        v(0., FY, -4.),
        v(0., FY, -1.),
        WALL,
    );
    qyz(
        &mut o,
        v(0., CY, -6.),
        v(0., CY, -4.),
        v(0., FY, -6.),
        v(0., FY, -4.),
        WALL,
    );
    qyz(
        &mut o,
        v(0., CY, -8.),
        v(0., CY, -6.),
        v(0., FY, -8.),
        v(0., FY, -6.),
        WALL,
    );
    // Room 1 west (x = 7)
    qyz(
        &mut o,
        v(7., CY, -1.),
        v(7., CY, -4.),
        v(7., FY, -1.),
        v(7., FY, -4.),
        WALL,
    );
    qyz(
        &mut o,
        v(7., CY, -4.),
        v(7., CY, -6.),
        v(7., GY, -4.),
        v(7., GY, -6.),
        WALL,
    );
    qyz(
        &mut o,
        v(7., CY, -6.),
        v(7., CY, -8.),
        v(7., FY, -6.),
        v(7., FY, -8.),
        WALL,
    );
    // Corridor 1 south (z = -4)
    qxy(
        &mut o,
        v(7., GY, -4.),
        v(9., GY, -4.),
        v(7., FY, -4.),
        v(9., FY, -4.),
        WALL,
    );
    qxy(
        &mut o,
        v(9., GY, -4.),
        v(11., GY, -4.),
        v(9., FY, -4.),
        v(11., FY, -4.),
        WALL,
    );
    qxy(
        &mut o,
        v(11., GY, -4.),
        v(13., GY, -4.),
        v(11., FY, -4.),
        v(13., FY, -4.),
        WALL,
    );
    // Corridor 1 north (z = -6)
    qxy(
        &mut o,
        v(9., GY, -6.),
        v(7., GY, -6.),
        v(9., FY, -6.),
        v(7., FY, -6.),
        WALL,
    );
    qxy(
        &mut o,
        v(11., GY, -6.),
        v(9., GY, -6.),
        v(11., FY, -6.),
        v(9., FY, -6.),
        WALL,
    );
    // Room 2 south (z = -14)
    qxy(
        &mut o,
        v(6., CY, -14.),
        v(9., CY, -14.),
        v(6., FY, -14.),
        v(9., FY, -14.),
        WALL,
    );
    qxy(
        &mut o,
        v(9., CY, -14.),
        v(11., CY, -14.),
        v(9., GY, -14.),
        v(11., GY, -14.),
        WALL,
    );
    qxy(
        &mut o,
        v(11., CY, -14.),
        v(14., CY, -14.),
        v(11., FY, -14.),
        v(14., FY, -14.),
        WALL,
    );
    // Room 2 podest north wall
    qxy(
        &mut o,
        v(9., PY, -18.),
        v(6., PY, -18.),
        v(9., FY, -18.),
        v(6., FY, -18.),
        WALL,
    );
    qxy(
        &mut o,
        v(11., PY, -18.),
        v(9., PY, -18.),
        v(11., FY, -18.),
        v(9., FY, -18.),
        WALL,
    );
    qxy(
        &mut o,
        v(14., PY, -18.),
        v(11., PY, -18.),
        v(14., FY, -18.),
        v(11., FY, -18.),
        WALL,
    );
    // Room 2 podest east (x = 6)
    qyz(
        &mut o,
        v(6., PY, -18.),
        v(6., PY, -16.),
        v(6., FY, -18.),
        v(6., FY, -16.),
        WALL,
    );
    qyz(
        &mut o,
        v(6., PY, -16.),
        v(6., PY, -14.),
        v(6., FY, -16.),
        v(6., FY, -14.),
        WALL,
    );
    qyz(
        &mut o,
        v(6., CY, -18.),
        v(6., CY, -16.),
        v(6., PY, -18.),
        v(6., PY, -16.),
        WALL,
    );
    qyz(
        &mut o,
        v(6., CY, -16.),
        v(6., CY, -14.),
        v(6., PY, -16.),
        v(6., PY, -14.),
        WALL,
    );
    qyz(
        &mut o,
        v(6., CY, -21.),
        v(6., CY, -18.),
        v(6., PY, -21.),
        v(6., PY, -18.),
        WALL,
    );
    // Room 2 podest west (x = 14)
    qyz(
        &mut o,
        v(14., PY, -16.),
        v(14., PY, -18.),
        v(14., FY, -16.),
        v(14., FY, -18.),
        WALL,
    );
    qyz(
        &mut o,
        v(14., PY, -14.),
        v(14., PY, -16.),
        v(14., FY, -14.),
        v(14., FY, -16.),
        WALL,
    );
    qyz(
        &mut o,
        v(14., CY, -16.),
        v(14., CY, -18.),
        v(14., PY, -16.),
        v(14., PY, -18.),
        WALL,
    );
    qyz(
        &mut o,
        v(14., CY, -14.),
        v(14., CY, -16.),
        v(14., PY, -14.),
        v(14., PY, -16.),
        WALL,
    );
    qyz(
        &mut o,
        v(14., CY, -18.),
        v(14., CY, -21.),
        v(14., PY, -18.),
        v(14., PY, -21.),
        WALL,
    );
    // Room 2 podest far wall (z = -21)
    qxy(
        &mut o,
        v(9., CY, -21.),
        v(6., CY, -21.),
        v(9., PY, -21.),
        v(6., PY, -21.),
        WALL,
    );
    qxy(
        &mut o,
        v(11., CY, -21.),
        v(9., CY, -21.),
        v(11., PY, -21.),
        v(9., PY, -21.),
        WALL,
    );
    qxy(
        &mut o,
        v(14., CY, -21.),
        v(11., CY, -21.),
        v(14., PY, -21.),
        v(11., PY, -21.),
        WALL,
    );
    // Corridor 2 east (x = 9)
    qyz(
        &mut o,
        v(9., GY, -14.),
        v(9., GY, -13.),
        v(9., FY, -14.),
        v(9., FY, -13.),
        WALL,
    );
    qyz(
        &mut o,
        v(9., GY, -13.),
        v(9., GY, -11.),
        v(9., FY, -13.),
        v(9., FY, -11.),
        WALL,
    );
    qyz(
        &mut o,
        v(9., GY, -11.),
        v(9., GY, -9.),
        v(9., FY, -11.),
        v(9., FY, -9.),
        WALL,
    );
    qyz(
        &mut o,
        v(9., GY, -9.),
        v(9., GY, -8.),
        v(9., FY, -9.),
        v(9., FY, -8.),
        WALL,
    );
    // Corridor 2 west (x = 11)
    qyz(
        &mut o,
        v(11., GY, -13.),
        v(11., GY, -14.),
        v(11., FY, -13.),
        v(11., FY, -14.),
        WALL,
    );
    qyz(
        &mut o,
        v(11., GY, -11.),
        v(11., GY, -13.),
        v(11., FY, -11.),
        v(11., FY, -13.),
        WALL,
    );
    qyz(
        &mut o,
        v(11., GY, -9.),
        v(11., GY, -11.),
        v(11., FY, -9.),
        v(11., FY, -11.),
        WALL,
    );
    // Room 3 pillar
    qxy(
        &mut o,
        v(16., CY, -6.),
        v(20., CY, -6.),
        v(16., FY, -6.),
        v(20., FY, -6.),
        WALL,
    );
    qyz(
        &mut o,
        v(20., CY, -6.),
        v(20., CY, -2.),
        v(20., FY, -6.),
        v(20., FY, -2.),
        WALL,
    );
    qxy(
        &mut o,
        v(20., CY, -2.),
        v(18., CY, -2.),
        v(20., FY, -2.),
        v(18., FY, -2.),
        WALL,
    );
    qyz(
        &mut o,
        v(16., CY, -4.),
        v(16., CY, -6.),
        v(16., FY, -4.),
        v(16., FY, -6.),
        WALL,
    );
    // Room 3 north wall (z = -10)
    qxy(
        &mut o,
        v(16., CY, -10.),
        v(14., CY, -10.),
        v(16., FY, -10.),
        v(14., FY, -10.),
        WALL,
    );
    qxy(
        &mut o,
        v(20., CY, -10.),
        v(16., CY, -10.),
        v(20., FY, -10.),
        v(16., FY, -10.),
        WALL,
    );
    qxy(
        &mut o,
        v(23., CY, -10.),
        v(20., CY, -10.),
        v(23., FY, -10.),
        v(20., FY, -10.),
        WALL,
    );
    qxy(
        &mut o,
        v(26., CY, -10.),
        v(23., CY, -10.),
        v(26., FY, -10.),
        v(23., FY, -10.),
        WALL,
    );
    // Room 3 south wall (z = 0)
    qxy(
        &mut o,
        v(17., CY, 0.),
        v(18., CY, 0.),
        v(17., FY, 0.),
        v(18., FY, 0.),
        WALL,
    );
    qxy(
        &mut o,
        v(18., CY, 0.),
        v(20., CY, 0.),
        v(18., FY, 0.),
        v(20., FY, 0.),
        WALL,
    );
    qxy(
        &mut o,
        v(20., CY, 0.),
        v(23., CY, 0.),
        v(20., FY, 0.),
        v(23., FY, 0.),
        WALL,
    );
    qxy(
        &mut o,
        v(23., CY, 0.),
        v(26., CY, 0.),
        v(23., FY, 0.),
        v(26., FY, 0.),
        WALL,
    );
    // Room 3 east wall (x = 26)
    qyz(
        &mut o,
        v(26., CY, 0.),
        v(26., CY, -2.),
        v(26., FY, 0.),
        v(26., FY, -2.),
        WALL,
    );
    qyz(
        &mut o,
        v(26., CY, -2.),
        v(26., CY, -6.),
        v(26., FY, -2.),
        v(26., FY, -6.),
        WALL,
    );
    qyz(
        &mut o,
        v(26., CY, -6.),
        v(26., CY, -10.),
        v(26., FY, -6.),
        v(26., FY, -10.),
        WALL,
    );
    // Short east wall segment
    qyz(
        &mut o,
        v(14., CY, -10.),
        v(14., CY, -8.),
        v(14., FY, -10.),
        v(14., FY, -8.),
        WALL,
    );
    // Diagonal walls
    qyz(
        &mut o,
        v(18., CY, -2.),
        v(16., CY, -4.),
        v(18., FY, -2.),
        v(16., FY, -4.),
        WALL,
    );
    qyz(
        &mut o,
        v(13., CY, -4.),
        v(15., CY, -2.),
        v(13., FY, -4.),
        v(15., FY, -2.),
        WALL,
    );
    qyz(
        &mut o,
        v(15., CY, -2.),
        v(17., CY, 0.),
        v(15., FY, -2.),
        v(17., FY, 0.),
        WALL,
    );
    qyz(
        &mut o,
        v(9., GY, -8.),
        v(11., GY, -6.),
        v(9., FY, -8.),
        v(11., FY, -6.),
        WALL,
    );
    qyz(
        &mut o,
        v(13., GY, -7.),
        v(11., GY, -9.),
        v(13., FY, -7.),
        v(11., FY, -9.),
        WALL,
    );
    qyz(
        &mut o,
        v(14., CY, -8.),
        v(13., CY, -7.),
        v(14., FY, -8.),
        v(13., FY, -7.),
        WALL,
    );
    qyz(
        &mut o,
        v(13., CY, -7.),
        v(13., CY, -4.),
        v(13., GY, -7.),
        v(13., GY, -4.),
        WALL,
    );

    debug_assert_eq!(o.len(), 651, "wall vertex count");

    // ---- Ceiling --------------------------------------------------------------

    // Room 1
    qxz(
        &mut o,
        v(2., CY, -1.),
        v(0., CY, -1.),
        v(2., CY, -4.),
        v(0., CY, -4.),
        CEILING,
    );
    qxz(
        &mut o,
        v(4., CY, -1.),
        v(2., CY, -1.),
        v(4., CY, -4.),
        v(2., CY, -4.),
        CEILING,
    );
    qxz(
        &mut o,
        v(7., CY, -1.),
        v(4., CY, -1.),
        v(7., CY, -4.),
        v(4., CY, -4.),
        CEILING,
    );
    qxz(
        &mut o,
        v(2., CY, -4.),
        v(0., CY, -4.),
        v(2., CY, -6.),
        v(0., CY, -6.),
        CEILING,
    );
    qxz(
        &mut o,
        v(4., CY, -4.),
        v(2., CY, -4.),
        v(4., CY, -6.),
        v(2., CY, -6.),
        CEILING,
    );
    qxz(
        &mut o,
        v(7., CY, -4.),
        v(4., CY, -4.),
        v(7., CY, -6.),
        v(4., CY, -6.),
        CEILING,
    );
    qxz(
        &mut o,
        v(2., CY, -6.),
        v(0., CY, -6.),
        v(2., CY, -8.),
        v(0., CY, -8.),
        CEILING,
    );
    qxz(
        &mut o,
        v(4., CY, -6.),
        v(2., CY, -6.),
        v(4., CY, -8.),
        v(2., CY, -8.),
        CEILING,
    );
    qxz(
        &mut o,
        v(7., CY, -6.),
        v(4., CY, -6.),
        v(7., CY, -8.),
        v(4., CY, -8.),
        CEILING,
    );
    // Room 2
    qxz(
        &mut o,
        v(20., CY, 0.),
        v(18., CY, 0.),
        v(20., CY, -2.),
        v(18., CY, -2.),
        CEILING,
    );
    qxz(
        &mut o,
        v(23., CY, 0.),
        v(20., CY, 0.),
        v(23., CY, -2.),
        v(20., CY, -2.),
        CEILING,
    );
    qxz(
        &mut o,
        v(26., CY, 0.),
        v(23., CY, 0.),
        v(26., CY, -2.),
        v(23., CY, -2.),
        CEILING,
    );
    qxz(
        &mut o,
        v(23., CY, -2.),
        v(20., CY, -2.),
        v(23., CY, -6.),
        v(20., CY, -6.),
        CEILING,
    );
    qxz(
        &mut o,
        v(26., CY, -2.),
        v(23., CY, -2.),
        v(26., CY, -6.),
        v(23., CY, -6.),
        CEILING,
    );
    qxz(
        &mut o,
        v(23., CY, -6.),
        v(20., CY, -6.),
        v(23., CY, -10.),
        v(20., CY, -10.),
        CEILING,
    );
    qxz(
        &mut o,
        v(26., CY, -6.),
        v(23., CY, -6.),
        v(26., CY, -10.),
        v(23., CY, -10.),
        CEILING,
    );
    qxz(
        &mut o,
        v(20., CY, -6.),
        v(16., CY, -6.),
        v(20., CY, -8.),
        v(16., CY, -8.),
        CEILING,
    );
    qxz(
        &mut o,
        v(20., CY, -8.),
        v(16., CY, -8.),
        v(20., CY, -10.),
        v(16., CY, -10.),
        CEILING,
    );
    qxz(
        &mut o,
        v(16., CY, -6.),
        v(14., CY, -6.),
        v(16., CY, -7.),
        v(14., CY, -7.),
        CEILING,
    );
    qxz(
        &mut o,
        v(16., CY, -7.),
        v(14., CY, -7.),
        v(16., CY, -10.),
        v(14., CY, -10.),
        CEILING,
    );
    // Room 3
    qxz(
        &mut o,
        v(9., CY, -14.),
        v(6., CY, -14.),
        v(9., CY, -16.),
        v(6., CY, -16.),
        CEILING,
    );
    qxz(
        &mut o,
        v(11., CY, -14.),
        v(9., CY, -14.),
        v(11., CY, -16.),
        v(9., CY, -16.),
        CEILING,
    );
    qxz(
        &mut o,
        v(14., CY, -14.),
        v(11., CY, -14.),
        v(14., CY, -16.),
        v(11., CY, -16.),
        CEILING,
    );
    qxz(
        &mut o,
        v(9., CY, -16.),
        v(6., CY, -16.),
        v(9., CY, -18.),
        v(6., CY, -18.),
        CEILING,
    );
    qxz(
        &mut o,
        v(11., CY, -16.),
        v(9., CY, -16.),
        v(11., CY, -18.),
        v(9., CY, -18.),
        CEILING,
    );
    qxz(
        &mut o,
        v(14., CY, -16.),
        v(11., CY, -16.),
        v(14., CY, -18.),
        v(11., CY, -18.),
        CEILING,
    );
    qxz(
        &mut o,
        v(9., CY, -18.),
        v(6., CY, -18.),
        v(9., CY, -21.),
        v(6., CY, -21.),
        CEILING,
    );
    qxz(
        &mut o,
        v(11., CY, -18.),
        v(9., CY, -18.),
        v(11., CY, -21.),
        v(9., CY, -21.),
        CEILING,
    );
    qxz(
        &mut o,
        v(14., CY, -18.),
        v(11., CY, -18.),
        v(14., CY, -21.),
        v(11., CY, -21.),
        CEILING,
    );
    // Corridor 1
    qxz(
        &mut o,
        v(9., GY, -4.),
        v(7., GY, -4.),
        v(9., GY, -6.),
        v(7., GY, -6.),
        CEILING,
    );
    qxz(
        &mut o,
        v(11., GY, -4.),
        v(9., GY, -4.),
        v(11., GY, -6.),
        v(9., GY, -6.),
        CEILING,
    );
    qxz(
        &mut o,
        v(13., GY, -4.),
        v(11., GY, -4.),
        v(13., GY, -6.),
        v(11., GY, -6.),
        CEILING,
    );
    qxz(
        &mut o,
        v(14., CY, -4.),
        v(13., CY, -4.),
        v(14., CY, -6.),
        v(13., CY, -6.),
        CEILING,
    );
    qxz(
        &mut o,
        v(16., CY, -4.),
        v(14., CY, -4.),
        v(16., CY, -6.),
        v(14., CY, -6.),
        CEILING,
    );
    // Corridor 2
    qxz(
        &mut o,
        v(11., GY, -13.),
        v(9., GY, -13.),
        v(11., GY, -14.),
        v(9., GY, -14.),
        CEILING,
    );
    qxz(
        &mut o,
        v(11., GY, -11.),
        v(9., GY, -11.),
        v(11., GY, -13.),
        v(9., GY, -13.),
        CEILING,
    );
    qxz(
        &mut o,
        v(11., GY, -9.),
        v(9., GY, -9.),
        v(11., GY, -11.),
        v(9., GY, -11.),
        CEILING,
    );
    qxz(
        &mut o,
        v(13., GY, -7.),
        v(11., GY, -6.),
        v(11., GY, -9.),
        v(9., GY, -8.),
        CEILING,
    );
    qxz(
        &mut o,
        v(14., CY, -6.),
        v(13., CY, -6.),
        v(14., CY, -7.),
        v(13., CY, -7.),
        CEILING,
    );
    // Corridor 3
    qxz(
        &mut o,
        v(18., CY, -2.),
        v(17., CY, 0.),
        v(16., CY, -4.),
        v(15., CY, -2.),
        CEILING,
    );
    // Gap fills: corridor 2
    txz(
        &mut o,
        v(9., GY, -8.),
        v(9., GY, -9.),
        v(11., GY, -9.),
        CEILING,
    );
    txz(
        &mut o,
        v(11., GY, -6.),
        v(13., GY, -7.),
        v(13., GY, -6.),
        CEILING,
    );
    txz(
        &mut o,
        v(13., CY, -7.),
        v(14., CY, -8.),
        v(14., CY, -7.),
        CEILING,
    );
    // Gap fills: corridor 3
    txz(
        &mut o,
        v(15., CY, -2.),
        v(13., CY, -4.),
        v(16., CY, -4.),
        CEILING,
    );
    txz(
        &mut o,
        v(17., CY, 0.),
        v(18., CY, -2.),
        v(18., CY, 0.),
        CEILING,
    );

    debug_assert_eq!(o.len(), 906, "total vertex count");

    o
}
