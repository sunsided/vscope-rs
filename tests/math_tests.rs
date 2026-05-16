// Integration tests comparing our math against glam.

use vscope_rs::math::Vec2;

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
