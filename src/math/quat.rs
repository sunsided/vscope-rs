//! Unit quaternion for 3-D rotation.

use crate::math::{Mat4, Vec3};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A unit quaternion representing a 3-D rotation.
///
/// Stored as `(x, y, z, w)` where the vector part `(x, y, z)` equals
/// `axis * sin(θ/2)` and the scalar part `w` equals `cos(θ/2)` for a
/// rotation of angle θ around a unit axis. The identity rotation is
/// `(0, 0, 0, 1)`.
///
/// **Invariant:** rotation-producing operations (`from_axis_angle`, `mul_quat`)
/// maintain unit length. Arithmetic ops (`+`, `-`, scalar `*`) do not -
/// use them only as intermediate steps followed by `normalize()`.
///
/// # Examples
///
/// ```
/// use vscope_rs::math::{Quat, Vec3};
/// let q = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
/// assert!((q.length() - 1.0).abs() < 1e-6);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quat {
    /// X component: vector part, equals `axis.x * sin(θ/2)`.
    pub x: f32,
    /// Y component: vector part, equals `axis.y * sin(θ/2)`.
    pub y: f32,
    /// Z component: vector part, equals `axis.z * sin(θ/2)`.
    pub z: f32,
    /// W component: scalar part, equals `cos(θ/2)`.
    pub w: f32,
}

impl Quat {
    /// The identity rotation: no rotation applied.
    ///
    /// Corresponds to `(x, y, z, w) = (0, 0, 0, 1)`, which is `axis * sin(0) + cos(0)`.
    /// Multiplying any quaternion by `IDENTITY` returns that quaternion unchanged.
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    /// Construct a quaternion from raw `(x, y, z, w)` components.
    ///
    /// Does not normalise. Prefer [`from_axis_angle`](Self::from_axis_angle) or
    /// [`from_euler_yaw_pitch_roll`](Self::from_euler_yaw_pitch_roll) when a
    /// unit quaternion is required.
    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Construct a unit quaternion from a unit axis and angle in radians.
    ///
    /// Sets `(x, y, z) = axis * sin(angle/2)` and `w = cos(angle/2)`.
    /// `axis` must be a unit vector; the result is unit length.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::{Quat, Vec3};
    /// let q = Quat::from_axis_angle(Vec3::Y, 0.0);
    /// assert_eq!(q, Quat::IDENTITY);
    /// ```
    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self::new(axis.x * s, axis.y * s, axis.z * s, c)
    }

    /// Construct from intrinsic Tait-Bryan angles: yaw (Y), pitch (X), roll (Z), all in radians.
    ///
    /// Applied in order Y → X → Z (body-frame rotations). Each half-angle:
    /// ```text
    /// qY = (0, sin(yaw/2), 0, cos(yaw/2))
    /// qX = (sin(pitch/2), 0, 0, cos(pitch/2))
    /// qZ = (0, 0, sin(roll/2), cos(roll/2))
    /// result = qY * qX * qZ  (Hamilton product)
    /// ```
    /// The components are expanded algebraically to avoid constructing intermediate quaternions.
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

    /// Construct from a rotation matrix using Shepperd's method.
    ///
    /// Shepperd's method selects the largest of the four possible denominators
    /// to avoid division by near-zero values, giving numerical stability across
    /// all orientations. The four cases branch on which diagonal element is largest:
    ///
    /// - `trace > 0`: `s = sqrt(trace + 1) * 2`; then `w = s/4`, others from off-diagonals.
    /// - `m[0][0]` largest: `s = sqrt(1 + m[0][0] - m[1][1] - m[2][2]) * 2`; `x = s/4`.
    /// - `m[1][1]` largest: similar with `y = s/4`.
    /// - `m[2][2]` largest: similar with `z = s/4`.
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

    /// 4-D dot product: `x1*x2 + y1*y2 + z1*z2 + w1*w2`.
    ///
    /// Used by [`slerp`](Self::slerp) to measure the cosine of the half-angle
    /// between two unit quaternions on the 4-sphere.
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }

    /// Squared Euclidean norm: `x² + y² + z² + w²`.
    ///
    /// Cheaper than [`length`](Self::length) when only a comparison is needed.
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    /// Euclidean norm: `sqrt(x² + y² + z² + w²)`.
    ///
    /// Unit quaternions satisfy `length() == 1.0` (up to floating-point rounding).
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }

    /// Return the unit quaternion in the same direction.
    ///
    /// Divides all components by [`length`](Self::length). Returns `NaN` in
    /// all components if `self` is the zero quaternion.
    pub fn normalize(self) -> Self {
        self * (1.0 / self.length())
    }

    /// Return the unit quaternion in the same direction, or [`IDENTITY`](Self::IDENTITY) if zero-length.
    ///
    /// Safer than [`normalize`](Self::normalize) when the input may be zero.
    pub fn normalize_or_identity(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            self * (1.0 / len)
        } else {
            Self::IDENTITY
        }
    }

    /// Negate the vector part: `(-x, -y, -z, w)`.
    ///
    /// For unit quaternions the conjugate equals the inverse, since
    /// `q * q̄ = |q|² = 1`. Represents the opposite rotation direction
    /// around the same axis.
    pub fn conjugate(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, self.w)
    }

    /// Multiplicative inverse: `conjugate() * (1 / length_squared())`.
    ///
    /// For unit quaternions this equals [`conjugate`](Self::conjugate).
    /// For non-unit quaternions the conjugate alone is not a true inverse.
    pub fn inverse(self) -> Self {
        self.conjugate() * (1.0 / self.length_squared())
    }

    /// Return `true` if this quaternion is exactly equal to [`IDENTITY`](Self::IDENTITY).
    ///
    /// Uses exact `f32` comparison; consider a small-epsilon check when the
    /// quaternion may have accumulated floating-point drift.
    pub fn is_identity(self) -> bool {
        self == Self::IDENTITY
    }

    /// Hamilton (quaternion) product: `self ⊗ rhs`.
    ///
    /// Represents composing rotation `rhs` first, then `self`. Non-commutative.
    /// Formula (expanding `(w1 + v1)(w2 + v2)` where `v = (x,y,z)`):
    /// ```text
    /// result.xyz = w1*v2 + w2*v1 + v1 × v2
    /// result.w   = w1*w2 - v1 · v2
    /// ```
    /// Implemented by the `Mul<Quat>` operator.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::{Quat, Vec3};
    /// let q = Quat::from_axis_angle(Vec3::Y, 0.5);
    /// assert!((Quat::IDENTITY.mul_quat(q).length() - 1.0).abs() < 1e-6);
    /// ```
    pub fn mul_quat(self, rhs: Self) -> Self {
        Self::new(
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        )
    }

    /// Spherical linear interpolation between two unit quaternions.
    ///
    /// Interpolates along the great-circle arc on the unit 4-sphere.
    /// `t = 0` returns `self`; `t = 1` returns `rhs`.
    ///
    /// When `dot < 0` (quaternions on opposite hemispheres), `rhs` is negated so
    /// the interpolation takes the short arc (`q` and `-q` represent the same rotation).
    ///
    /// When `dot > 0.9995` (nearly identical rotations), falls back to normalised
    /// linear interpolation (nlerp) to avoid division by `sin(θ) ≈ 0`:
    /// ```text
    /// result = normalize(self + (rhs - self) * t)
    /// ```
    /// Otherwise uses the standard slerp formula:
    /// ```text
    /// θ = acos(clamp(dot, -1, 1))
    /// result = normalize(self * sin((1-t)θ)/sin(θ) + rhs * sin(tθ)/sin(θ))
    /// ```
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

    /// Quaternion exponential: `exp(q) = exp(w) * (cos|v| + v̂ * sin|v|)`.
    ///
    /// Where `v = (x, y, z)` is the vector part and `w` the scalar part.
    /// When `|v| < 1e-8`, degenerates to `(0, 0, 0, exp(w))` to avoid
    /// dividing by near-zero `|v|`.
    ///
    /// Used as a building block for [`squad_setup`](Self::squad_setup).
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

    /// Quaternion natural logarithm: `ln(q) = (v̂ * acos(w/|q|), ln|q|)`.
    ///
    /// Where `v = (x, y, z)` and the result scalar is `ln|q|`.
    /// When `|v| < 1e-8`, degenerates to `(0, 0, 0, ln|q|)`.
    ///
    /// Used as a building block for [`squad_setup`](Self::squad_setup).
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

    /// Spherical quadrangle interpolation (squad): smooth rotation spline.
    ///
    /// Ported from D3DXQuaternionSquad in the original 2002 V-Scope C++ engine. Combines two slerps:
    /// ```text
    /// result = slerp(slerp(q1, q2, t), slerp(a, b, t), 2t(1-t))
    /// ```
    /// `a` and `b` are interior control tangents computed by [`squad_setup`](Self::squad_setup).
    /// Produces C¹-continuous rotation curves through a sequence of keyframes.
    pub fn squad(q1: Self, a: Self, b: Self, q2: Self, t: f32) -> Self {
        q1.slerp(q2, t).slerp(a.slerp(b, t), 2.0 * t * (1.0 - t))
    }

    /// Compute interior control points `(a, b)` for a squad spline segment.
    ///
    /// Ported from D3DXQuaternionSquadSetup in the original 2002 V-Scope C++ engine. Given four consecutive
    /// keyframe quaternions `q0`-`q3`, computes the interior tangent control points
    /// for the segment between `q1` and `q2`:
    /// ```text
    /// a = q1 * exp(-(ln(q1⁻¹ * q2) + ln(q1⁻¹ * q0)) / 4)
    /// b = q2 * exp(-(ln(q2⁻¹ * q3) + ln(q2⁻¹ * q1)) / 4)
    /// ```
    /// Pass the returned `(a, b)` directly to [`squad()`](Self::squad).
    pub fn squad_setup(q0: Self, q1: Self, q2: Self, q3: Self) -> (Self, Self) {
        let q0n = q0.normalize();
        let q1n = q1.normalize();
        let q2n = q2.normalize();
        let q3n = q3.normalize();
        let a = q1n * (((q1n.inverse() * q2n).ln() + (q1n.inverse() * q0n).ln()) * -0.25).exp();
        let b = q2n * (((q2n.inverse() * q3n).ln() + (q2n.inverse() * q1n).ln()) * -0.25).exp();
        (a, b)
    }

    /// Barycentric quaternion interpolation.
    ///
    /// Ported from D3DXQuaternionBaryCentric in the original 2002 V-Scope C++ engine.
    /// Given triangle vertices `q1`, `q2`, `q3` and barycentric coordinates `f`, `g`:
    /// ```text
    /// result = slerp(slerp(q1, q2, f+g), slerp(q1, q3, f+g), g/(f+g))
    /// ```
    /// When `f+g ≈ 0`, returns `q1`.
    pub fn bary_centric(q1: Self, q2: Self, q3: Self, f: f32, g: f32) -> Self {
        let fg = f + g;
        let t2 = if fg.abs() < 1e-8 { 0.0 } else { g / fg };
        q1.slerp(q2, fg).slerp(q1.slerp(q3, fg), t2)
    }

    /// Convert unit quaternion to a 4×4 rotation matrix.
    ///
    /// Expands the quaternion sandwich product `R(v) = q * (0,v) * q*` into
    /// column-major matrix form. For unit quaternion `(x, y, z, w)`:
    /// ```text
    /// col 0: (1 - 2(y²+z²),   2(xy+zw),   2(xz-yw), 0)
    /// col 1: (  2(xy-zw),   1 - 2(x²+z²), 2(yz+xw), 0)
    /// col 2: (  2(xz+yw),     2(yz-xw), 1 - 2(x²+y²), 0)
    /// col 3: (0, 0, 0, 1)
    /// ```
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

    /// Extract pitch (X), yaw (Y), roll (Z) Euler angles in radians.
    ///
    /// Converts to rotation matrix first, then reads angles:
    /// pitch = `asin(-m[2][1])`, yaw = `atan2(m[2][0], m[2][2])`,
    /// roll = `atan2(m[0][1], m[1][1])`. Subject to gimbal lock near ±90° pitch.
    ///
    /// Returns `(pitch, yaw, roll)`.
    pub fn to_euler(self) -> (f32, f32, f32) {
        let m = self.to_mat4();
        let pitch = (-m.cols[2][1]).clamp(-1.0, 1.0).asin();
        let yaw = m.cols[2][0].atan2(m.cols[2][2]);
        let roll = m.cols[0][1].atan2(m.cols[1][1]);
        (pitch, yaw, roll)
    }

    /// Euclidean distance between the two quaternion 4-vectors.
    ///
    /// Computes `|(self - rhs)|` in component space. This is not a rotation
    /// metric: `q` and `-q` represent the same rotation but have distance 2.
    /// For a rotation-aware distance, use `1 - |self.dot(rhs)|`.
    pub fn distance(self, rhs: Self) -> f32 {
        (self - rhs).length()
    }
}

/// Hamilton product `self ⊗ rhs` via [`mul_quat`](Quat::mul_quat).
///
/// Composes rotations: `rhs` is applied first, `self` second.
impl Mul for Quat {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.mul_quat(rhs)
    }
}

/// Hamilton product in place: `self = self ⊗ rhs`.
impl MulAssign for Quat {
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_quat(rhs);
    }
}

/// Component-wise addition.
///
/// Not a rotation operation. Used internally by [`slerp`](Quat::slerp) as
/// part of the nlerp fallback. Call [`normalize`](Quat::normalize) afterward
/// if a unit quaternion is required.
impl Add for Quat {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        Self::new(self.x + r.x, self.y + r.y, self.z + r.z, self.w + r.w)
    }
}

/// Component-wise subtraction.
///
/// Not a rotation operation. Used internally by [`slerp`](Quat::slerp) as
/// part of the nlerp fallback and by [`distance`](Quat::distance).
impl Sub for Quat {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        Self::new(self.x - r.x, self.y - r.y, self.z - r.z, self.w - r.w)
    }
}

/// Scale all components by a scalar `f32`.
///
/// Used internally in [`slerp`](Quat::slerp) weight calculations and
/// [`squad_setup`](Quat::squad_setup).
impl Mul<f32> for Quat {
    type Output = Self;
    fn mul(self, f: f32) -> Self {
        Self::new(self.x * f, self.y * f, self.z * f, self.w * f)
    }
}

/// Scale a quaternion by a scalar `f32` (commutative form: `f * q`).
impl Mul<Quat> for f32 {
    type Output = Quat;
    fn mul(self, q: Quat) -> Quat {
        q * self
    }
}

/// Divide all components by a scalar `f32`.
///
/// Equivalent to `self * (1.0 / f)`.
impl Div<f32> for Quat {
    type Output = Self;
    fn div(self, f: f32) -> Self {
        self * (1.0 / f)
    }
}

/// Negate all components: `(-x, -y, -z, -w)`.
///
/// The result represents the same 3-D rotation as the original (`q` and `-q`
/// both encode the same orientation). Used by [`slerp`](Quat::slerp) to select
/// the short arc when the two quaternions are on opposite hemispheres.
impl Neg for Quat {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, -self.w)
    }
}

/// Component-wise addition in place.
impl AddAssign for Quat {
    fn add_assign(&mut self, r: Self) {
        self.x += r.x;
        self.y += r.y;
        self.z += r.z;
        self.w += r.w;
    }
}

/// Component-wise subtraction in place.
impl SubAssign for Quat {
    fn sub_assign(&mut self, r: Self) {
        self.x -= r.x;
        self.y -= r.y;
        self.z -= r.z;
        self.w -= r.w;
    }
}

/// Scale all components by `f32` in place.
impl MulAssign<f32> for Quat {
    fn mul_assign(&mut self, f: f32) {
        self.x *= f;
        self.y *= f;
        self.z *= f;
        self.w *= f;
    }
}

/// Divide all components by `f32` in place.
///
/// Equivalent to `self *= 1.0 / f`.
impl DivAssign<f32> for Quat {
    fn div_assign(&mut self, f: f32) {
        *self *= 1.0 / f;
    }
}
