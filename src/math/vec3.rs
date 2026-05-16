//! Three-component 32-bit float vector.

use crate::math::mat4::Mat4;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A 3-D vector with `f32` components, matching GLSL `vec3` / WGSL `vec3<f32>`.
///
/// Used for world-space positions, directions, normals, and RGB colours.
///
/// # Examples
///
/// ```
/// use vscope_rs::math::vec3::Vec3;
///
/// assert_eq!(Vec3::X.cross(Vec3::Y), Vec3::Z);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    /// X component (right in world space).
    pub x: f32,
    /// Y component (up in world space).
    pub y: f32,
    /// Z component (out-of-screen in right-handed convention; -Z is "into" the scene).
    pub z: f32,
}

impl Vec3 {
    /// Zero vector `(0, 0, 0)`.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    /// All-ones vector `(1, 1, 1)`.
    pub const ONE: Self = Self {
        x: 1.0,
        y: 1.0,
        z: 1.0,
    };
    /// Unit vector along +X (world right).
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    /// Unit vector along +Y (world up).
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    /// Unit vector along +Z (out of screen, right-handed convention).
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };
    /// Unit vector along -X (world left).
    pub const NEG_X: Self = Self {
        x: -1.0,
        y: 0.0,
        z: 0.0,
    };
    /// Unit vector along -Y (world down).
    pub const NEG_Y: Self = Self {
        x: 0.0,
        y: -1.0,
        z: 0.0,
    };
    /// Unit vector along -Z (into the screen, right-handed convention).
    pub const NEG_Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: -1.0,
    };

    /// Constructs a vector from individual `x`, `y`, and `z` components.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// let v = Vec3::new(1.0, 2.0, 3.0);
    /// assert_eq!(v.x, 1.0);
    /// assert_eq!(v.y, 2.0);
    /// assert_eq!(v.z, 3.0);
    /// ```
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Constructs a vector with all three components set to `v`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// assert_eq!(Vec3::splat(4.0), Vec3::new(4.0, 4.0, 4.0));
    /// ```
    pub fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }

    /// Constructs a vector from a `[f32; 3]` array.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// assert_eq!(Vec3::from_array([1.0, 2.0, 3.0]), Vec3::new(1.0, 2.0, 3.0));
    /// ```
    pub fn from_array(a: [f32; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }

    /// Converts this vector to a `[f32; 3]` array.
    ///
    /// Useful for copying data into wgpu vertex/uniform buffers.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// assert_eq!(Vec3::new(1.0, 2.0, 3.0).to_array(), [1.0, 2.0, 3.0]);
    /// ```
    pub fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    /// Computes the dot product `self.x*rhs.x + self.y*rhs.y + self.z*rhs.z`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// assert_eq!(Vec3::new(1.0, 2.0, 3.0).dot(Vec3::new(4.0, 5.0, 6.0)), 32.0);
    /// ```
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    /// Computes the cross product using the right-hand rule.
    ///
    /// If the fingers of the right hand curl from `self` toward `rhs`, the thumb
    /// points in the direction of the result. The magnitude equals
    /// `|self| * |rhs| * sin(θ)`, where `θ` is the angle between the two vectors.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// assert_eq!(Vec3::X.cross(Vec3::Y), Vec3::Z);
    /// assert_eq!(Vec3::Y.cross(Vec3::Z), Vec3::X);
    /// assert_eq!(Vec3::Z.cross(Vec3::X), Vec3::Y);
    /// ```
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    /// Returns the squared Euclidean length of this vector.
    ///
    /// Cheaper than [`length`](Self::length) because it avoids a square-root.
    /// Prefer this when comparing distances, since squaring preserves ordering.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// assert_eq!(Vec3::new(1.0, 2.0, 2.0).length_squared(), 9.0);
    /// ```
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    /// Returns the Euclidean length `sqrt(x² + y² + z²)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// assert_eq!(Vec3::new(1.0, 2.0, 2.0).length(), 3.0);
    /// ```
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }

    /// Returns the Euclidean distance between `self` and `rhs`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// assert_eq!(Vec3::ZERO.distance(Vec3::new(0.0, 3.0, 4.0)), 5.0);
    /// ```
    pub fn distance(self, rhs: Self) -> f32 {
        (self - rhs).length()
    }

    /// Returns the squared Euclidean distance between `self` and `rhs`.
    ///
    /// Cheaper than [`distance`](Self::distance) because it avoids a square-root.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// assert_eq!(Vec3::ZERO.distance_squared(Vec3::new(0.0, 3.0, 4.0)), 25.0);
    /// ```
    pub fn distance_squared(self, rhs: Self) -> f32 {
        (self - rhs).length_squared()
    }

    /// Returns a unit vector pointing in the same direction as `self`.
    ///
    /// If `self` has zero length the result contains `NaN` components.
    /// Use [`normalize_or_zero`](Self::normalize_or_zero) when a zero-length
    /// input is possible.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// let n = Vec3::new(0.0, 5.0, 0.0).normalize();
    /// assert_eq!(n, Vec3::Y);
    /// ```
    pub fn normalize(self) -> Self {
        self * (1.0 / self.length())
    }

    /// Returns a unit vector pointing in the same direction as `self`, or
    /// `Vec3::ZERO` if `self` has zero length.
    ///
    /// Prefer this over [`normalize`](Self::normalize) when a zero-length input
    /// is possible and `NaN` propagation is undesirable.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// assert_eq!(Vec3::ZERO.normalize_or_zero(), Vec3::ZERO);
    /// assert_eq!(Vec3::new(0.0, 3.0, 0.0).normalize_or_zero(), Vec3::Y);
    /// ```
    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            self * (1.0 / len)
        } else {
            Self::ZERO
        }
    }

    /// Linearly interpolates between `self` and `rhs` by the factor `t`.
    ///
    /// Computed as `self + (rhs - self) * t`. When `t = 0.0` the result equals
    /// `self`; when `t = 1.0` the result equals `rhs`. Values outside `[0, 1]`
    /// extrapolate beyond the endpoints.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// let a = Vec3::ZERO;
    /// let b = Vec3::new(2.0, 4.0, 6.0);
    /// assert_eq!(a.lerp(b, 0.5), Vec3::new(1.0, 2.0, 3.0));
    /// ```
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        self + (rhs - self) * t
    }

    /// Returns the component-wise minimum of `self` and `rhs`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// let a = Vec3::new(1.0, 4.0, 2.0);
    /// let b = Vec3::new(3.0, 2.0, 5.0);
    /// assert_eq!(a.min(b), Vec3::new(1.0, 2.0, 2.0));
    /// ```
    pub fn min(self, rhs: Self) -> Self {
        Self::new(self.x.min(rhs.x), self.y.min(rhs.y), self.z.min(rhs.z))
    }

    /// Returns the component-wise maximum of `self` and `rhs`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// let a = Vec3::new(1.0, 4.0, 2.0);
    /// let b = Vec3::new(3.0, 2.0, 5.0);
    /// assert_eq!(a.max(b), Vec3::new(3.0, 4.0, 5.0));
    /// ```
    pub fn max(self, rhs: Self) -> Self {
        Self::new(self.x.max(rhs.x), self.y.max(rhs.y), self.z.max(rhs.z))
    }

    /// Catmull-Rom spline interpolation, faithful port of `D3DXVec3CatmullRom`.
    ///
    /// `p1` and `p2` are the segment endpoints; `p0` and `p3` are the neighbouring
    /// control points used to derive tangent directions. Parameter `t ∈ [0, 1]`
    /// interpolates from `p1` (`t = 0`) to `p2` (`t = 1`).
    ///
    /// The basis coefficients are:
    ///
    /// ```text
    /// f0 = -t³ + 2t² - t      (weight for p0)
    /// f1 =  3t³ - 5t² + 2     (weight for p1)
    /// f2 = -3t³ + 4t² + t     (weight for p2)
    /// f3 =  t³  - t²          (weight for p3)
    /// result = (p0*f0 + p1*f1 + p2*f2 + p3*f3) * 0.5
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// let p0 = Vec3::new(-1.0, 0.0, 0.0);
    /// let p1 = Vec3::ZERO;
    /// let p2 = Vec3::new(1.0, 0.0, 0.0);
    /// let p3 = Vec3::new(2.0, 0.0, 0.0);
    /// // At t=0 the result should equal p1.
    /// assert_eq!(Vec3::catmull_rom(p0, p1, p2, p3, 0.0), p1);
    /// // At t=1 the result should equal p2.
    /// assert_eq!(Vec3::catmull_rom(p0, p1, p2, p3, 1.0), p2);
    /// ```
    pub fn catmull_rom(p0: Self, p1: Self, p2: Self, p3: Self, t: f32) -> Self {
        let t2 = t * t;
        let t3 = t2 * t;
        let f0 = -t3 + 2.0 * t2 - t;
        let f1 = 3.0 * t3 - 5.0 * t2 + 2.0;
        let f2 = -3.0 * t3 + 4.0 * t2 + t;
        let f3 = t3 - t2;
        (p0 * f0 + p1 * f1 + p2 * f2 + p3 * f3) * 0.5
    }

    /// Hermite spline interpolation, faithful port of `D3DXVec3Hermite`.
    ///
    /// `v1` and `v2` are the endpoint positions; `t1` and `t2` are the endpoint
    /// tangent vectors. Parameter `t ∈ [0, 1]` interpolates from `v1` (`t = 0`)
    /// to `v2` (`t = 1`).
    ///
    /// The Hermite basis polynomials are:
    ///
    /// ```text
    /// f1 =  2t³ - 3t² + 1   (blends v1)
    /// f2 = -2t³ + 3t²       (blends v2)
    /// f3 =  t³  - 2t² + t   (blends t1 tangent)
    /// f4 =  t³  - t²        (blends t2 tangent)
    /// result = v1*f1 + v2*f2 + t1*f3 + t2*f4
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    ///
    /// let v1 = Vec3::ZERO;
    /// let v2 = Vec3::new(1.0, 0.0, 0.0);
    /// let tangent = Vec3::new(1.0, 0.0, 0.0);
    /// // At t=0 the result should equal v1.
    /// assert_eq!(Vec3::hermite(v1, tangent, v2, tangent, 0.0), v1);
    /// // At t=1 the result should equal v2.
    /// assert_eq!(Vec3::hermite(v1, tangent, v2, tangent, 1.0), v2);
    /// ```
    pub fn hermite(v1: Self, t1: Self, v2: Self, t2: Self, t: f32) -> Self {
        let t2s = t * t;
        let t3 = t2s * t;
        let f1 = 2.0 * t3 - 3.0 * t2s + 1.0;
        let f2 = -2.0 * t3 + 3.0 * t2s;
        let f3 = t3 - 2.0 * t2s + t;
        let f4 = t3 - t2s;
        v1 * f1 + v2 * f2 + t1 * f3 + t2 * f4
    }

    /// Transforms `self` as a point (homogeneous w=1), applying translation.
    ///
    /// Multiplies `self` by `m` with an implicit w component of `1`, so the
    /// translation column of `m` is fully applied. Use [`transform_normal`](Self::transform_normal)
    /// when translation must be ignored (e.g. for normals or direction vectors).
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    /// use vscope_rs::math::mat4::Mat4;
    ///
    /// // Identity matrix leaves the point unchanged.
    /// let p = Vec3::new(1.0, 2.0, 3.0);
    /// assert_eq!(p.transform_point(&Mat4::identity()), p);
    /// ```
    pub fn transform_point(self, m: &Mat4) -> Self {
        Self::new(
            m.cols[0][0] * self.x + m.cols[1][0] * self.y + m.cols[2][0] * self.z + m.cols[3][0],
            m.cols[0][1] * self.x + m.cols[1][1] * self.y + m.cols[2][1] * self.z + m.cols[3][1],
            m.cols[0][2] * self.x + m.cols[1][2] * self.y + m.cols[2][2] * self.z + m.cols[3][2],
        )
    }

    /// Transforms `self` as a normal or direction vector (homogeneous w=0), ignoring translation.
    ///
    /// Multiplies `self` by `m` with an implicit w component of `0`, so only the
    /// upper-left 3x3 rotation/scale part of `m` is applied, and the translation
    /// column has no effect. Use [`transform_point`](Self::transform_point) when
    /// translation should be applied.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::vec3::Vec3;
    /// use vscope_rs::math::mat4::Mat4;
    ///
    /// // Identity matrix leaves the normal unchanged.
    /// let n = Vec3::new(0.0, 1.0, 0.0);
    /// assert_eq!(n.transform_normal(&Mat4::identity()), n);
    /// ```
    pub fn transform_normal(self, m: &Mat4) -> Self {
        Self::new(
            m.cols[0][0] * self.x + m.cols[1][0] * self.y + m.cols[2][0] * self.z,
            m.cols[0][1] * self.x + m.cols[1][1] * self.y + m.cols[2][1] * self.z,
            m.cols[0][2] * self.x + m.cols[1][2] * self.y + m.cols[2][2] * self.z,
        )
    }
}

/// Adds two vectors component-wise.
impl Add for Vec3 {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        Self::new(self.x + r.x, self.y + r.y, self.z + r.z)
    }
}

/// Subtracts two vectors component-wise.
impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        Self::new(self.x - r.x, self.y - r.y, self.z - r.z)
    }
}

/// Multiplies a vector by a scalar `f32` on the right.
impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, f: f32) -> Self {
        Self::new(self.x * f, self.y * f, self.z * f)
    }
}

/// Multiplies a scalar `f32` by a vector on the right.
impl Mul<Vec3> for f32 {
    type Output = Vec3;
    fn mul(self, v: Vec3) -> Vec3 {
        v * self
    }
}

/// Divides a vector by a scalar `f32`.
impl Div<f32> for Vec3 {
    type Output = Self;
    fn div(self, f: f32) -> Self {
        self * (1.0 / f)
    }
}

/// Negates all components of the vector.
impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// Adds a vector to `self` in place, component-wise.
impl AddAssign for Vec3 {
    fn add_assign(&mut self, r: Self) {
        self.x += r.x;
        self.y += r.y;
        self.z += r.z;
    }
}

/// Subtracts a vector from `self` in place, component-wise.
impl SubAssign for Vec3 {
    fn sub_assign(&mut self, r: Self) {
        self.x -= r.x;
        self.y -= r.y;
        self.z -= r.z;
    }
}

/// Multiplies `self` by a scalar `f32` in place.
impl MulAssign<f32> for Vec3 {
    fn mul_assign(&mut self, f: f32) {
        self.x *= f;
        self.y *= f;
        self.z *= f;
    }
}

/// Divides `self` by a scalar `f32` in place.
impl DivAssign<f32> for Vec3 {
    fn div_assign(&mut self, f: f32) {
        *self *= 1.0 / f;
    }
}
