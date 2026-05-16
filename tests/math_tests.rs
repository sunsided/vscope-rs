// Integration tests comparing our math against glam.

use vscope_rs::math::Vec2;
use vscope_rs::math::Vec3;
use vscope_rs::math::Vec4;

#[test]
fn vec2_arithmetic() {
    let a = Vec2::new(1.0, 2.0);
    let b = Vec2::new(3.0, 4.0);
    let sum = a + b;
    assert_eq!(sum.x, 4.0);
    assert_eq!(sum.y, 6.0);
    assert_eq!((a - b).x, -2.0);
    assert_eq!((a * 2.0).y, 4.0);
    assert_eq!((b / 2.0).x, 1.5);
}

#[test]
fn vec2_dot_length_normalize() {
    let a = Vec2::new(3.0, 4.0);
    assert!((a.length() - 5.0).abs() < 1e-6);
    assert!((a.dot(Vec2::new(1.0, 0.0)) - 3.0).abs() < 1e-6);
    let n = a.normalize();
    assert!((n.length() - 1.0).abs() < 1e-6);
}

#[test]
fn vec3_arithmetic() {
    let a = Vec3::new(1.0, 2.0, 3.0);
    let b = Vec3::new(4.0, 5.0, 6.0);
    let g_a = glam::Vec3::new(1.0, 2.0, 3.0);
    let g_b = glam::Vec3::new(4.0, 5.0, 6.0);
    let sum = a + b;
    let g_sum = g_a + g_b;
    assert_eq!(sum.x, g_sum.x);
    assert_eq!(sum.y, g_sum.y);
    assert_eq!(sum.z, g_sum.z);
    let diff = a - b;
    let g_diff = g_a - g_b;
    assert_eq!(diff.x, g_diff.x);
    let scaled = a * 3.0;
    assert_eq!(scaled.x, 3.0);
    assert_eq!((-a).y, -2.0);
}

#[test]
fn vec3_dot_cross() {
    let a = Vec3::new(1.0, 0.0, 0.0);
    let b = Vec3::new(0.0, 1.0, 0.0);
    let g_a = glam::Vec3::X;
    let g_b = glam::Vec3::Y;
    assert!((a.dot(b) - g_a.dot(g_b)).abs() < 1e-6);
    let c = a.cross(b);
    let g_c = g_a.cross(g_b);
    assert!((c.x - g_c.x).abs() < 1e-6);
    assert!((c.y - g_c.y).abs() < 1e-6);
    assert!((c.z - g_c.z).abs() < 1e-6);
}

#[test]
fn vec3_normalize() {
    let v = Vec3::new(3.0, 4.0, 0.0);
    let g_v = glam::Vec3::new(3.0, 4.0, 0.0);
    let n = v.normalize();
    let g_n = g_v.normalize();
    assert!((n.x - g_n.x).abs() < 1e-6);
    assert!((n.y - g_n.y).abs() < 1e-6);
    assert!((n.z - g_n.z).abs() < 1e-6);
    let zero = Vec3::ZERO.normalize_or_zero();
    assert_eq!(zero.x, 0.0);
}

#[test]
fn vec3_constants() {
    assert_eq!(Vec3::Y.x, 0.0);
    assert_eq!(Vec3::Y.y, 1.0);
    assert_eq!(Vec3::Y.z, 0.0);
    assert_eq!(Vec3::X.x, 1.0);
    assert_eq!(Vec3::Z.z, 1.0);
}

#[test]
fn vec3_lerp_minmax() {
    let a = Vec3::new(0.0, 0.0, 0.0);
    let b = Vec3::new(10.0, 10.0, 10.0);
    let mid = a.lerp(b, 0.5);
    assert!((mid.x - 5.0).abs() < 1e-6);
    let mn = Vec3::new(1.0, 5.0, 3.0).min(Vec3::new(4.0, 2.0, 6.0));
    assert_eq!(mn.x, 1.0); assert_eq!(mn.y, 2.0); assert_eq!(mn.z, 3.0);
}

#[test]
fn vec3_catmull_rom() {
    let p0 = Vec3::new(-1.0, 0.0, 0.0);
    let p1 = Vec3::new(0.0, 0.0, 0.0);
    let p2 = Vec3::new(1.0, 0.0, 0.0);
    let p3 = Vec3::new(2.0, 0.0, 0.0);
    let result = Vec3::catmull_rom(p0, p1, p2, p3, 0.5);
    // On a straight line, catmull_rom at t=0.5 should be midpoint of p1..p2
    assert!((result.x - 0.5).abs() < 1e-5);
}

#[test]
fn vec4_arithmetic() {
    let a = Vec4::new(1.0, 2.0, 3.0, 4.0);
    let b = Vec4::new(5.0, 6.0, 7.0, 8.0);
    let sum = a + b;
    assert_eq!(sum.x, 6.0); assert_eq!(sum.w, 12.0);
    assert_eq!((a * 2.0).z, 6.0);
    assert_eq!((-a).y, -2.0);
}

#[test]
fn vec4_constants() {
    assert_eq!(Vec4::W.x, 0.0);
    assert_eq!(Vec4::W.w, 1.0);
}
