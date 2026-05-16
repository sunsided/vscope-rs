// Integration tests comparing our math against glam.

use vscope_rs::math::Mat4;
use vscope_rs::math::Quat;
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
    assert_eq!(mn.x, 1.0);
    assert_eq!(mn.y, 2.0);
    assert_eq!(mn.z, 3.0);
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
    assert_eq!(sum.x, 6.0);
    assert_eq!(sum.w, 12.0);
    assert_eq!((a * 2.0).z, 6.0);
    assert_eq!((-a).y, -2.0);
}

#[test]
fn vec4_constants() {
    assert_eq!(Vec4::W.x, 0.0);
    assert_eq!(Vec4::W.w, 1.0);
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}
fn mat_near(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> bool {
    a.iter()
        .zip(b.iter())
        .all(|(ac, bc)| ac.iter().zip(bc.iter()).all(|(x, y)| near(*x, *y)))
}

#[test]
fn mat4_identity_and_from_cols() {
    let id = Mat4::identity();
    let arr = id.to_cols_array_2d();
    assert_eq!(arr[0], [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(arr[3], [0.0, 0.0, 0.0, 1.0]);

    let m = Mat4::from_cols(
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 3.0, 0.0),
        Vec4::new(4.0, 5.0, 6.0, 1.0),
    );
    assert_eq!(m.x_axis(), Vec4::new(1.0, 0.0, 0.0, 0.0));
    assert_eq!(m.w_axis(), Vec4::new(4.0, 5.0, 6.0, 1.0));
    assert_eq!(m.get_location(), Vec3::new(4.0, 5.0, 6.0));
    assert!(!m.is_identity());
    assert!(Mat4::identity().is_identity());
}

#[test]
fn mat4_multiply_vs_glam() {
    let a = Mat4::from_cols(
        Vec4::new(1.0, 2.0, 3.0, 4.0),
        Vec4::new(5.0, 6.0, 7.0, 8.0),
        Vec4::new(9.0, 10.0, 11.0, 12.0),
        Vec4::new(13.0, 14.0, 15.0, 16.0),
    );
    let b = Mat4::from_cols(
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 3.0, 0.0),
        Vec4::new(1.0, 1.0, 1.0, 1.0),
    );
    let g_a = glam::Mat4::from_cols(
        glam::Vec4::new(1.0, 2.0, 3.0, 4.0),
        glam::Vec4::new(5.0, 6.0, 7.0, 8.0),
        glam::Vec4::new(9.0, 10.0, 11.0, 12.0),
        glam::Vec4::new(13.0, 14.0, 15.0, 16.0),
    );
    let g_b = glam::Mat4::from_cols(
        glam::Vec4::new(1.0, 0.0, 0.0, 0.0),
        glam::Vec4::new(0.0, 2.0, 0.0, 0.0),
        glam::Vec4::new(0.0, 0.0, 3.0, 0.0),
        glam::Vec4::new(1.0, 1.0, 1.0, 1.0),
    );
    let prod = (a * b).to_cols_array_2d();
    let g_prod = (g_a * g_b).to_cols_array_2d();
    assert!(
        mat_near(&prod, &g_prod),
        "multiply mismatch:\n{:?}\n{:?}",
        prod,
        g_prod
    );
}

#[test]
fn mat4_look_at_rh_vs_glam() {
    let eye = Vec3::new(1.0, 2.0, 3.0);
    let center = Vec3::new(0.0, 0.0, 0.0);
    let up = Vec3::new(0.0, 1.0, 0.0);
    let m = Mat4::look_at_rh(eye, center, up).to_cols_array_2d();
    let g = glam::Mat4::look_at_rh(
        glam::Vec3::new(1.0, 2.0, 3.0),
        glam::Vec3::ZERO,
        glam::Vec3::Y,
    )
    .to_cols_array_2d();
    assert!(mat_near(&m, &g), "look_at_rh mismatch:\n{:?}\n{:?}", m, g);
}

#[test]
fn mat4_perspective_rh_vs_glam() {
    let fov = std::f32::consts::FRAC_PI_2;
    let aspect = 16.0 / 9.0;
    let m = Mat4::perspective_rh(fov, aspect, 0.1, 200.0).to_cols_array_2d();
    let g = glam::Mat4::perspective_rh(fov, aspect, 0.1, 200.0).to_cols_array_2d();
    assert!(
        mat_near(&m, &g),
        "perspective_rh mismatch:\n{:?}\n{:?}",
        m,
        g
    );
}

#[test]
fn mat4_inverse_vs_glam() {
    let m = Mat4::from_rows(
        1.0, 2.0, 0.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 1.0, 4.0, 0.0, 0.0, 0.0, 1.0,
    );
    // Same matrix in glam column-major order:
    // Row-major [1,2,0,0, 0,1,3,0, 0,0,1,4, 0,0,0,1]
    // -> cols[0]=[1,0,0,0] cols[1]=[2,1,0,0] cols[2]=[0,3,1,0] cols[3]=[0,0,4,1]
    let g_m = glam::Mat4::from_cols(
        glam::Vec4::new(1.0, 0.0, 0.0, 0.0),
        glam::Vec4::new(2.0, 1.0, 0.0, 0.0),
        glam::Vec4::new(0.0, 3.0, 1.0, 0.0),
        glam::Vec4::new(0.0, 0.0, 4.0, 1.0),
    );
    let inv = m.inverse().unwrap().to_cols_array_2d();
    let g_inv = g_m.inverse().to_cols_array_2d();
    assert!(
        mat_near(&inv, &g_inv),
        "inverse mismatch:\n{:?}\n{:?}",
        inv,
        g_inv
    );
}

#[test]
fn mat4_transpose_vs_glam() {
    let m = Mat4::from_cols(
        Vec4::new(1.0, 2.0, 3.0, 4.0),
        Vec4::new(5.0, 6.0, 7.0, 8.0),
        Vec4::new(9.0, 10.0, 11.0, 12.0),
        Vec4::new(13.0, 14.0, 15.0, 16.0),
    );
    let g_m = glam::Mat4::from_cols(
        glam::Vec4::new(1.0, 2.0, 3.0, 4.0),
        glam::Vec4::new(5.0, 6.0, 7.0, 8.0),
        glam::Vec4::new(9.0, 10.0, 11.0, 12.0),
        glam::Vec4::new(13.0, 14.0, 15.0, 16.0),
    );
    let t = m.transpose().to_cols_array_2d();
    let g_t = g_m.transpose().to_cols_array_2d();
    assert!(mat_near(&t, &g_t));
}

#[test]
fn mat4_rotation_vs_glam() {
    let angle = std::f32::consts::FRAC_PI_4;
    let rx = Mat4::from_rotation_x(angle).to_cols_array_2d();
    let g_rx = glam::Mat4::from_rotation_x(angle).to_cols_array_2d();
    assert!(mat_near(&rx, &g_rx), "rotate_x mismatch");

    let ry = Mat4::from_rotation_y(angle).to_cols_array_2d();
    let g_ry = glam::Mat4::from_rotation_y(angle).to_cols_array_2d();
    assert!(mat_near(&ry, &g_ry), "rotate_y mismatch");

    let rz = Mat4::from_rotation_z(angle).to_cols_array_2d();
    let g_rz = glam::Mat4::from_rotation_z(angle).to_cols_array_2d();
    assert!(mat_near(&rz, &g_rz), "rotate_z mismatch");
}

fn quat_near(a: Quat, bx: f32, by: f32, bz: f32, bw: f32) -> bool {
    near(a.x, bx) && near(a.y, by) && near(a.z, bz) && near(a.w, bw)
}

#[test]
fn quat_identity_normalize() {
    let id = Quat::IDENTITY;
    assert_eq!(id.x, 0.0);
    assert_eq!(id.w, 1.0);
    let q = Quat::new(1.0, 2.0, 3.0, 4.0);
    let n = q.normalize();
    assert!(near(n.length(), 1.0));
}

#[test]
fn quat_multiply_vs_glam() {
    let q1 = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_4);
    let q2 = Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_4);
    let prod = q1 * q2;
    let g1 = glam::Quat::from_axis_angle(glam::Vec3::Y, std::f32::consts::FRAC_PI_4);
    let g2 = glam::Quat::from_axis_angle(glam::Vec3::X, std::f32::consts::FRAC_PI_4);
    let g_prod = g1 * g2;
    assert!(
        quat_near(prod, g_prod.x, g_prod.y, g_prod.z, g_prod.w),
        "quat mul mismatch: {:?} vs {:?}",
        prod,
        g_prod
    );
}

#[test]
fn quat_conjugate_inverse() {
    let q = Quat::from_axis_angle(Vec3::Z, 1.0).normalize();
    let conj = q.conjugate();
    let prod = q * conj;
    assert!(near(prod.x, 0.0) && near(prod.y, 0.0) && near(prod.z, 0.0) && near(prod.w, 1.0));
    let inv = q.inverse();
    let id = q * inv;
    assert!(near(id.w, 1.0));
}

#[test]
fn quat_slerp_vs_glam() {
    let q1 = Quat::from_axis_angle(Vec3::Y, 0.0).normalize();
    let q2 = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2).normalize();
    let mid = q1.slerp(q2, 0.5);
    let g1 = glam::Quat::from_axis_angle(glam::Vec3::Y, 0.0);
    let g2 = glam::Quat::from_axis_angle(glam::Vec3::Y, std::f32::consts::FRAC_PI_2);
    let g_mid = g1.slerp(g2, 0.5);
    assert!(
        near(mid.x, g_mid.x)
            && near(mid.y, g_mid.y)
            && near(mid.z, g_mid.z)
            && near(mid.w.abs(), g_mid.w.abs()),
        "slerp mismatch: {:?} vs {:?}",
        mid,
        g_mid
    );
}

#[test]
fn quat_to_mat4_vs_glam() {
    let q = Quat::from_axis_angle(Vec3::new(1.0, 1.0, 0.0).normalize(), 1.2).normalize();
    let g_q = glam::Quat::from_axis_angle(glam::Vec3::new(1.0, 1.0, 0.0).normalize(), 1.2);
    let m = q.to_mat4().to_cols_array_2d();
    let g_m = glam::Mat4::from_quat(g_q).to_cols_array_2d();
    assert!(
        mat_near(&m, &g_m),
        "quat->mat4 mismatch:\n{:?}\n{:?}",
        m,
        g_m
    );
}
