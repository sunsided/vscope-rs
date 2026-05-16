//! Four-component 32-bit float vector.

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A 4-D vector with `f32` components, matches GLSL `vec4` / WGSL `vec4<f32>`.
///
/// `Vec4` is used for homogeneous coordinates (clip-space positions, shader
/// uniforms) and RGBA colours. Both interpretations store four `f32` components
/// that are public so you can construct or destructure values freely.
///
/// In homogeneous coordinates `w = 1.0` denotes a point and `w = 0.0` denotes a
/// direction vector. The constant [`Vec4::W`] is the homogeneous origin and is
/// also used to strip translation from a rotation-only matrix.
///
/// # Examples
///
/// ```
/// use vscope_rs::math::Vec4;
///
/// let a = Vec4::new(1.0, 0.0, 0.0, 0.0);
/// let b = Vec4::new(2.0, 3.0, 4.0, 5.0);
/// assert_eq!(a.dot(b), 2.0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec4 {
    /// X component.
    pub x: f32,
    /// Y component.
    pub y: f32,
    /// Z component.
    pub z: f32,
    /// W component.
    ///
    /// `1.0` denotes a homogeneous point; `0.0` denotes a direction vector.
    pub w: f32,
}

impl Vec4 {
    /// The zero vector `(0, 0, 0, 0)`.
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 0.0,
    };

    /// The all-ones vector `(1, 1, 1, 1)`.
    pub const ONE: Self = Self {
        x: 1.0,
        y: 1.0,
        z: 1.0,
        w: 1.0,
    };

    /// The homogeneous origin `(0, 0, 0, 1)`.
    ///
    /// Represents the world-space origin as a homogeneous point. Also used as
    /// the W column of a rotation-only matrix to strip translation (see
    /// `Camera::build_sky_uniform` in `camera.rs`).
    pub const W: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    /// Creates a new vector with the given `x`, `y`, `z`, and `w` components.
    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Creates a vector with all four components set to `v`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Vec4;
    ///
    /// assert_eq!(Vec4::splat(3.0), Vec4::new(3.0, 3.0, 3.0, 3.0));
    /// ```
    pub fn splat(v: f32) -> Self {
        Self {
            x: v,
            y: v,
            z: v,
            w: v,
        }
    }

    /// Creates a vector from a four-element array `[x, y, z, w]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Vec4;
    ///
    /// let v = Vec4::from_array([1.0, 2.0, 3.0, 4.0]);
    /// assert_eq!(v, Vec4::new(1.0, 2.0, 3.0, 4.0));
    /// ```
    pub fn from_array(a: [f32; 4]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
            w: a[3],
        }
    }

    /// Converts the vector to a four-element array `[x, y, z, w]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Vec4;
    ///
    /// assert_eq!(Vec4::new(1.0, 2.0, 3.0, 4.0).to_array(), [1.0, 2.0, 3.0, 4.0]);
    /// ```
    pub fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    /// Computes the dot product of `self` and `rhs`.
    ///
    /// Returns `self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Vec4;
    ///
    /// let a = Vec4::new(1.0, 0.0, 0.0, 0.0);
    /// let b = Vec4::new(2.0, 3.0, 4.0, 5.0);
    /// assert_eq!(a.dot(b), 2.0);
    /// ```
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }

    /// Returns the squared Euclidean length of the vector.
    ///
    /// This is cheaper than [`length`](Self::length) because it avoids a
    /// square-root. Prefer it whenever only relative magnitudes are compared.
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    /// Returns the Euclidean length (magnitude) of the vector.
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }

    /// Returns a unit vector pointing in the same direction as `self`.
    ///
    /// If `self` has zero length the result contains `NaN` components.
    /// Use [`normalize_or_zero`](Self::normalize_or_zero) to avoid that.
    pub fn normalize(self) -> Self {
        self * (1.0 / self.length())
    }

    /// Returns a unit vector pointing in the same direction as `self`, or
    /// [`ZERO`](Self::ZERO) if the length is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Vec4;
    ///
    /// assert_eq!(Vec4::ZERO.normalize_or_zero(), Vec4::ZERO);
    /// ```
    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            self * (1.0 / len)
        } else {
            Self::ZERO
        }
    }

    /// Linearly interpolates between `self` and `rhs` by factor `t`.
    ///
    /// Computed as `self + (rhs - self) * t`. When `t = 0.0` the result is
    /// `self`; when `t = 1.0` the result is `rhs`. Values outside `[0, 1]`
    /// extrapolate beyond the two endpoints.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Vec4;
    ///
    /// let a = Vec4::ZERO;
    /// let b = Vec4::ONE;
    /// assert_eq!(a.lerp(b, 0.5), Vec4::splat(0.5));
    /// ```
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        self + (rhs - self) * t
    }

    /// Returns a vector whose components are the per-component minimum of
    /// `self` and `r`.
    pub fn min(self, r: Self) -> Self {
        Self::new(
            self.x.min(r.x),
            self.y.min(r.y),
            self.z.min(r.z),
            self.w.min(r.w),
        )
    }

    /// Returns a vector whose components are the per-component maximum of
    /// `self` and `r`.
    pub fn max(self, r: Self) -> Self {
        Self::new(
            self.x.max(r.x),
            self.y.max(r.y),
            self.z.max(r.z),
            self.w.max(r.w),
        )
    }
}

impl Add for Vec4 {
    type Output = Self;
    /// Adds two vectors component-wise.
    fn add(self, r: Self) -> Self {
        Self::new(self.x + r.x, self.y + r.y, self.z + r.z, self.w + r.w)
    }
}

impl Sub for Vec4 {
    type Output = Self;
    /// Subtracts `r` from `self` component-wise.
    fn sub(self, r: Self) -> Self {
        Self::new(self.x - r.x, self.y - r.y, self.z - r.z, self.w - r.w)
    }
}

impl Mul<f32> for Vec4 {
    type Output = Self;
    /// Scales all components of the vector by scalar `f`.
    fn mul(self, f: f32) -> Self {
        Self::new(self.x * f, self.y * f, self.z * f, self.w * f)
    }
}

impl Mul<Vec4> for f32 {
    type Output = Vec4;
    /// Scales all components of `v` by scalar `self`.
    fn mul(self, v: Vec4) -> Vec4 {
        v * self
    }
}

impl Div<f32> for Vec4 {
    type Output = Self;
    /// Divides all components of the vector by scalar `f` (multiplies by `1/f`).
    fn div(self, f: f32) -> Self {
        self * (1.0 / f)
    }
}

impl Neg for Vec4 {
    type Output = Self;
    /// Negates all four components of the vector.
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, -self.w)
    }
}

impl AddAssign for Vec4 {
    /// Adds `r` to `self` component-wise in place.
    fn add_assign(&mut self, r: Self) {
        self.x += r.x;
        self.y += r.y;
        self.z += r.z;
        self.w += r.w;
    }
}

impl SubAssign for Vec4 {
    /// Subtracts `r` from `self` component-wise in place.
    fn sub_assign(&mut self, r: Self) {
        self.x -= r.x;
        self.y -= r.y;
        self.z -= r.z;
        self.w -= r.w;
    }
}

impl MulAssign<f32> for Vec4 {
    /// Scales all components of `self` by scalar `f` in place.
    fn mul_assign(&mut self, f: f32) {
        self.x *= f;
        self.y *= f;
        self.z *= f;
        self.w *= f;
    }
}

impl DivAssign<f32> for Vec4 {
    /// Divides all components of `self` by scalar `f` in place (multiplies by `1/f`).
    fn div_assign(&mut self, f: f32) {
        *self *= 1.0 / f;
    }
}
