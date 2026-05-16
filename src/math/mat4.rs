use crate::math::{Vec3, Vec4};
use std::ops::{Add, Mul, MulAssign, Neg, Sub};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    /// Column-major storage: `cols[c][r]` is column `c`, row `r`.
    pub cols: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::identity()
    }
}

impl Mat4 {
    pub fn identity() -> Self {
        Self {
            cols: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn zero() -> Self {
        Self {
            cols: [[0.0; 4]; 4],
        }
    }

    pub fn from_cols(x: Vec4, y: Vec4, z: Vec4, w: Vec4) -> Self {
        Self {
            cols: [x.to_array(), y.to_array(), z.to_array(), w.to_array()],
        }
    }

    /// Construct from 16 floats in row-major order.
    #[allow(clippy::too_many_arguments)]
    pub fn from_rows(
        r00: f32,
        r01: f32,
        r02: f32,
        r03: f32,
        r10: f32,
        r11: f32,
        r12: f32,
        r13: f32,
        r20: f32,
        r21: f32,
        r22: f32,
        r23: f32,
        r30: f32,
        r31: f32,
        r32: f32,
        r33: f32,
    ) -> Self {
        Self {
            cols: [
                [r00, r10, r20, r30],
                [r01, r11, r21, r31],
                [r02, r12, r22, r32],
                [r03, r13, r23, r33],
            ],
        }
    }

    pub fn x_axis(self) -> Vec4 {
        Vec4::from_array(self.cols[0])
    }
    pub fn y_axis(self) -> Vec4 {
        Vec4::from_array(self.cols[1])
    }
    pub fn z_axis(self) -> Vec4 {
        Vec4::from_array(self.cols[2])
    }
    pub fn w_axis(self) -> Vec4 {
        Vec4::from_array(self.cols[3])
    }

    pub fn to_cols_array_2d(self) -> [[f32; 4]; 4] {
        self.cols
    }

    pub fn get_location(self) -> Vec3 {
        Vec3::new(self.cols[3][0], self.cols[3][1], self.cols[3][2])
    }

    pub fn is_identity(self) -> bool {
        self == Self::identity()
    }

    pub fn add_mat(self, rhs: Self) -> Self {
        let mut r = self;
        for c in 0..4 {
            for row in 0..4 {
                r.cols[c][row] += rhs.cols[c][row];
            }
        }
        r
    }
    pub fn sub_mat(self, rhs: Self) -> Self {
        let mut r = self;
        for c in 0..4 {
            for row in 0..4 {
                r.cols[c][row] -= rhs.cols[c][row];
            }
        }
        r
    }
    pub fn scale_f(self, f: f32) -> Self {
        let mut r = self;
        for c in 0..4 {
            for row in 0..4 {
                r.cols[c][row] *= f;
            }
        }
        r
    }

    pub fn mul_mat4(self, rhs: Self) -> Self {
        let mut result = Self::zero();
        for c in 0..4 {
            for r in 0..4 {
                result.cols[c][r] = (0..4).map(|k| self.cols[k][r] * rhs.cols[c][k]).sum();
            }
        }
        result
    }

    pub fn mul_vec4(self, v: Vec4) -> Vec4 {
        Vec4::new(
            self.cols[0][0] * v.x
                + self.cols[1][0] * v.y
                + self.cols[2][0] * v.z
                + self.cols[3][0] * v.w,
            self.cols[0][1] * v.x
                + self.cols[1][1] * v.y
                + self.cols[2][1] * v.z
                + self.cols[3][1] * v.w,
            self.cols[0][2] * v.x
                + self.cols[1][2] * v.y
                + self.cols[2][2] * v.z
                + self.cols[3][2] * v.w,
            self.cols[0][3] * v.x
                + self.cols[1][3] * v.y
                + self.cols[2][3] * v.z
                + self.cols[3][3] * v.w,
        )
    }

    /// Right-handed look-at (matches glam::Mat4::look_at_rh).
    pub fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Self {
        let f = (center - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Self {
            cols: [
                [s.x, u.x, -f.x, 0.0],
                [s.y, u.y, -f.y, 0.0],
                [s.z, u.z, -f.z, 0.0],
                [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
            ],
        }
    }

    /// Left-handed look-at.
    pub fn look_at_lh(eye: Vec3, center: Vec3, up: Vec3) -> Self {
        let f = (center - eye).normalize();
        let s = up.cross(f).normalize();
        let u = f.cross(s);
        Self {
            cols: [
                [s.x, u.x, f.x, 0.0],
                [s.y, u.y, f.y, 0.0],
                [s.z, u.z, f.z, 0.0],
                [-s.dot(eye), -u.dot(eye), -f.dot(eye), 1.0],
            ],
        }
    }

    /// Right-handed perspective, depth [near=0, far=1] (wgpu/Vulkan).
    pub fn perspective_rh(fov_y_radians: f32, aspect: f32, near: f32, far: f32) -> Self {
        let (sin_fov, cos_fov) = (0.5 * fov_y_radians).sin_cos();
        let h = cos_fov / sin_fov;
        let w = h / aspect;
        let r = far / (near - far);
        Self {
            cols: [
                [w, 0.0, 0.0, 0.0],
                [0.0, h, 0.0, 0.0],
                [0.0, 0.0, r, -1.0],
                [0.0, 0.0, r * near, 0.0],
            ],
        }
    }

    /// Left-handed perspective (ported from reference Projection()).
    pub fn perspective_lh(fov: f32, aspect: f32, near: f32, far: f32) -> Self {
        let (s, c) = (fov * 0.5).sin_cos();
        if s.abs() < 1e-8 || (far - near).abs() < 1e-8 {
            return Self::zero();
        }
        let cot = c / s;
        let q = far / (far - near);
        Self {
            cols: [
                [cot / aspect, 0.0, 0.0, 0.0],
                [0.0, cot, 0.0, 0.0],
                [0.0, 0.0, q, 1.0],
                [0.0, 0.0, -q * near, 0.0],
            ],
        }
    }

    pub fn from_scale(sx: f32, sy: f32, sz: f32) -> Self {
        Self {
            cols: [
                [sx, 0.0, 0.0, 0.0],
                [0.0, sy, 0.0, 0.0],
                [0.0, 0.0, sz, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn from_translation(x: f32, y: f32, z: f32) -> Self {
        Self {
            cols: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [x, y, z, 1.0],
            ],
        }
    }

    pub fn from_rotation_x(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self {
            cols: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, c, s, 0.0],
                [0.0, -s, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn from_rotation_y(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self {
            cols: [
                [c, 0.0, -s, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [s, 0.0, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn from_rotation_z(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self {
            cols: [
                [c, s, 0.0, 0.0],
                [-s, c, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        let n = axis.normalize();
        let (x, y, z) = (n.x, n.y, n.z);
        Self {
            cols: [
                [t * x * x + c, t * x * y + s * z, t * x * z - s * y, 0.0],
                [t * x * y - s * z, t * y * y + c, t * y * z + s * x, 0.0],
                [t * x * z + s * y, t * y * z - s * x, t * z * z + c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn transpose(self) -> Self {
        let mut r = Self::zero();
        for c in 0..4 {
            for row in 0..4 {
                r.cols[row][c] = self.cols[c][row];
            }
        }
        r
    }

    pub fn determinant(self) -> f32 {
        let m = |r: usize, c: usize| self.cols[c][r];
        let sub3 = |r0: usize, r1: usize, r2: usize, c0: usize, c1: usize, c2: usize| -> f32 {
            m(r0, c0) * (m(r1, c1) * m(r2, c2) - m(r1, c2) * m(r2, c1))
                - m(r0, c1) * (m(r1, c0) * m(r2, c2) - m(r1, c2) * m(r2, c0))
                + m(r0, c2) * (m(r1, c0) * m(r2, c1) - m(r1, c1) * m(r2, c0))
        };
        m(0, 0) * sub3(1, 2, 3, 1, 2, 3) - m(1, 0) * sub3(0, 2, 3, 1, 2, 3)
            + m(2, 0) * sub3(0, 1, 3, 1, 2, 3)
            - m(3, 0) * sub3(0, 1, 2, 1, 2, 3)
    }

    /// Returns `None` if not invertible (det ~= 0).
    pub fn inverse(self) -> Option<Self> {
        let m = |r: usize, c: usize| self.cols[c][r];
        let cof = |ri: [usize; 3], ci: [usize; 3]| -> f32 {
            let a = m(ri[0], ci[0]);
            let b = m(ri[0], ci[1]);
            let cc = m(ri[0], ci[2]);
            let d = m(ri[1], ci[0]);
            let e = m(ri[1], ci[1]);
            let f = m(ri[1], ci[2]);
            let g = m(ri[2], ci[0]);
            let h = m(ri[2], ci[1]);
            let ii = m(ri[2], ci[2]);
            a * (e * ii - f * h) - b * (d * ii - f * g) + cc * (d * h - e * g)
        };

        let c00 = cof([1, 2, 3], [1, 2, 3]);
        let c10 = -cof([0, 2, 3], [1, 2, 3]);
        let c20 = cof([0, 1, 3], [1, 2, 3]);
        let c30 = -cof([0, 1, 2], [1, 2, 3]);

        let det = m(0, 0) * c00 + m(1, 0) * c10 + m(2, 0) * c20 + m(3, 0) * c30;
        if det.abs() < 1e-8 {
            return None;
        }
        let inv = 1.0 / det;

        Some(Self {
            cols: [
                [
                    cof([1, 2, 3], [1, 2, 3]) * inv,
                    -cof([1, 2, 3], [0, 2, 3]) * inv,
                    cof([1, 2, 3], [0, 1, 3]) * inv,
                    -cof([1, 2, 3], [0, 1, 2]) * inv,
                ],
                [
                    -cof([0, 2, 3], [1, 2, 3]) * inv,
                    cof([0, 2, 3], [0, 2, 3]) * inv,
                    -cof([0, 2, 3], [0, 1, 3]) * inv,
                    cof([0, 2, 3], [0, 1, 2]) * inv,
                ],
                [
                    cof([0, 1, 3], [1, 2, 3]) * inv,
                    -cof([0, 1, 3], [0, 2, 3]) * inv,
                    cof([0, 1, 3], [0, 1, 3]) * inv,
                    -cof([0, 1, 3], [0, 1, 2]) * inv,
                ],
                [
                    -cof([0, 1, 2], [1, 2, 3]) * inv,
                    cof([0, 1, 2], [0, 2, 3]) * inv,
                    -cof([0, 1, 2], [0, 1, 3]) * inv,
                    cof([0, 1, 2], [0, 1, 2]) * inv,
                ],
            ],
        })
    }
}

impl Mul for Mat4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.mul_mat4(rhs)
    }
}
impl MulAssign for Mat4 {
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_mat4(rhs);
    }
}
impl Mul<Vec4> for Mat4 {
    type Output = Vec4;
    fn mul(self, v: Vec4) -> Vec4 {
        self.mul_vec4(v)
    }
}
impl Add for Mat4 {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        self.add_mat(r)
    }
}
impl Sub for Mat4 {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        self.sub_mat(r)
    }
}
impl Mul<f32> for Mat4 {
    type Output = Self;
    fn mul(self, f: f32) -> Self {
        self.scale_f(f)
    }
}
impl Neg for Mat4 {
    type Output = Self;
    fn neg(self) -> Self {
        self.scale_f(-1.0)
    }
}
