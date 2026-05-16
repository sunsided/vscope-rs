use crate::math::{Mat4, Vec3};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Quat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Construct from unit axis and angle in radians.
    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self::new(axis.x * s, axis.y * s, axis.z * s, c)
    }

    /// Construct from yaw (Y), pitch (X), roll (Z) in radians.
    /// Matches D3DXQuaternionRotationYawPitchRoll convention.
    pub fn from_euler_yaw_pitch_roll(yaw: f32, pitch: f32, roll: f32) -> Self {
        let (sy, cy) = (yaw * 0.5).sin_cos();
        let (sp, cp) = (pitch * 0.5).sin_cos();
        let (sr, cr) = (roll * 0.5).sin_cos();
        Self::new(
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * cp * cr + sy * sp * sr,
        )
    }

    /// Construct from a rotation matrix. Matches D3DXQuaternionRotationMatrix.
    pub fn from_mat4(m: &Mat4) -> Self {
        let trace = m.cols[0][0] + m.cols[1][1] + m.cols[2][2];
        if trace > 0.0 {
            let s = 0.5 / (trace + 1.0).sqrt();
            Self::new(
                (m.cols[1][2] - m.cols[2][1]) * s,
                (m.cols[2][0] - m.cols[0][2]) * s,
                (m.cols[0][1] - m.cols[1][0]) * s,
                0.25 / s,
            )
        } else if m.cols[0][0] > m.cols[1][1] && m.cols[0][0] > m.cols[2][2] {
            let s = 2.0 * (1.0 + m.cols[0][0] - m.cols[1][1] - m.cols[2][2]).sqrt();
            Self::new(
                0.25 * s,
                (m.cols[0][1] + m.cols[1][0]) / s,
                (m.cols[0][2] + m.cols[2][0]) / s,
                (m.cols[1][2] - m.cols[2][1]) / s,
            )
        } else if m.cols[1][1] > m.cols[2][2] {
            let s = 2.0 * (1.0 + m.cols[1][1] - m.cols[0][0] - m.cols[2][2]).sqrt();
            Self::new(
                (m.cols[0][1] + m.cols[1][0]) / s,
                0.25 * s,
                (m.cols[1][2] + m.cols[2][1]) / s,
                (m.cols[2][0] - m.cols[0][2]) / s,
            )
        } else {
            let s = 2.0 * (1.0 + m.cols[2][2] - m.cols[0][0] - m.cols[1][1]).sqrt();
            Self::new(
                (m.cols[0][2] + m.cols[2][0]) / s,
                (m.cols[1][2] + m.cols[2][1]) / s,
                0.25 * s,
                (m.cols[0][1] - m.cols[1][0]) / s,
            )
        }
    }

    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }

    pub fn normalize(self) -> Self {
        self * (1.0 / self.length())
    }
    pub fn normalize_or_identity(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            self * (1.0 / len)
        } else {
            Self::IDENTITY
        }
    }

    pub fn conjugate(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, self.w)
    }
    pub fn inverse(self) -> Self {
        self.conjugate() * (1.0 / self.length_squared())
    }
    pub fn is_identity(self) -> bool {
        self == Self::IDENTITY
    }

    /// Hamilton product.
    pub fn mul_quat(self, rhs: Self) -> Self {
        Self::new(
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        )
    }

    /// Spherical linear interpolation. Matches D3DXQuaternionSlerp.
    pub fn slerp(self, rhs: Self, t: f32) -> Self {
        let mut dot = self.dot(rhs);
        let rhs = if dot < 0.0 {
            dot = -dot;
            -rhs
        } else {
            rhs
        };
        if dot > 0.9995 {
            return (self + (rhs - self) * t).normalize();
        }
        let theta = dot.clamp(-1.0, 1.0).acos();
        let sin_theta = theta.sin();
        let w1 = ((1.0 - t) * theta).sin() / sin_theta;
        let w2 = (t * theta).sin() / sin_theta;
        (self * w1 + rhs * w2).normalize()
    }

    /// Quaternion exponential.
    pub fn exp(self) -> Self {
        let v = Vec3::new(self.x, self.y, self.z);
        let v_len = v.length();
        if v_len < 1e-8 {
            Self::new(0.0, 0.0, 0.0, self.w.exp())
        } else {
            let exp_w = self.w.exp();
            let s = exp_w * v_len.sin() / v_len;
            Self::new(v.x * s, v.y * s, v.z * s, exp_w * v_len.cos())
        }
    }

    /// Quaternion natural log.
    pub fn ln(self) -> Self {
        let v = Vec3::new(self.x, self.y, self.z);
        let v_len = v.length();
        let q_len = self.length();
        let ln_q = q_len.ln();
        if v_len < 1e-8 {
            Self::new(0.0, 0.0, 0.0, ln_q)
        } else {
            let s = (self.w / q_len).clamp(-1.0, 1.0).acos() / v_len;
            Self::new(v.x * s, v.y * s, v.z * s, ln_q)
        }
    }

    /// Spherical quadrangle interpolation. Matches D3DXQuaternionSquad.
    pub fn squad(q1: Self, a: Self, b: Self, q2: Self, t: f32) -> Self {
        q1.slerp(q2, t).slerp(a.slerp(b, t), 2.0 * t * (1.0 - t))
    }

    /// Compute intermediate control points for squad.
    pub fn squad_setup(q0: Self, q1: Self, q2: Self, q3: Self) -> (Self, Self) {
        let q1n = q1.normalize();
        let q2n = q2.normalize();
        let a = q1n
            * (((-(q1n.ln() + q0.normalize().ln())) + (q2n.ln() + q3.normalize().ln())) * -0.25)
                .exp();
        let b = q2n
            * (((-(q2n.ln() + q1n.ln())) + (q3.normalize().ln() + q0.normalize().ln())) * -0.25)
                .exp();
        (a, b)
    }

    /// Barycentric interpolation.
    pub fn bary_centric(q1: Self, q2: Self, q3: Self, f: f32, g: f32) -> Self {
        let fg = f + g;
        let t2 = if fg.abs() < 1e-8 { 0.0 } else { g / fg };
        q1.slerp(q2, fg).slerp(q1.slerp(q3, fg), t2)
    }

    /// Convert unit quaternion to rotation matrix.
    pub fn to_mat4(self) -> Mat4 {
        let (x, y, z, w) = (self.x, self.y, self.z, self.w);
        Mat4 {
            cols: [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y + z * w),
                    2.0 * (x * z - y * w),
                    0.0,
                ],
                [
                    2.0 * (x * y - z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z + x * w),
                    0.0,
                ],
                [
                    2.0 * (x * z + y * w),
                    2.0 * (y * z - x * w),
                    1.0 - 2.0 * (x * x + y * y),
                    0.0,
                ],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Extract Euler angles (pitch=X rotation, yaw=Y rotation, roll=Z rotation).
    pub fn to_euler(self) -> (f32, f32, f32) {
        let m = self.to_mat4();
        let pitch = (-m.cols[1][2]).clamp(-1.0, 1.0).asin();
        let yaw = m.cols[0][2].atan2(m.cols[2][2]);
        let roll = m.cols[1][0].atan2(m.cols[1][1]);
        (pitch, yaw, roll)
    }

    pub fn distance(self, rhs: Self) -> f32 {
        (self - rhs).length()
    }
}

impl Mul for Quat {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.mul_quat(rhs)
    }
}
impl MulAssign for Quat {
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_quat(rhs);
    }
}
impl Add for Quat {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        Self::new(self.x + r.x, self.y + r.y, self.z + r.z, self.w + r.w)
    }
}
impl Sub for Quat {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        Self::new(self.x - r.x, self.y - r.y, self.z - r.z, self.w - r.w)
    }
}
impl Mul<f32> for Quat {
    type Output = Self;
    fn mul(self, f: f32) -> Self {
        Self::new(self.x * f, self.y * f, self.z * f, self.w * f)
    }
}
impl Mul<Quat> for f32 {
    type Output = Quat;
    fn mul(self, q: Quat) -> Quat {
        q * self
    }
}
impl Div<f32> for Quat {
    type Output = Self;
    fn div(self, f: f32) -> Self {
        self * (1.0 / f)
    }
}
impl Neg for Quat {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, -self.w)
    }
}
impl AddAssign for Quat {
    fn add_assign(&mut self, r: Self) {
        self.x += r.x;
        self.y += r.y;
        self.z += r.z;
        self.w += r.w;
    }
}
impl SubAssign for Quat {
    fn sub_assign(&mut self, r: Self) {
        self.x -= r.x;
        self.y -= r.y;
        self.z -= r.z;
        self.w -= r.w;
    }
}
impl MulAssign<f32> for Quat {
    fn mul_assign(&mut self, f: f32) {
        self.x *= f;
        self.y *= f;
        self.z *= f;
        self.w *= f;
    }
}
impl DivAssign<f32> for Quat {
    fn div_assign(&mut self, f: f32) {
        *self *= 1.0 / f;
    }
}
