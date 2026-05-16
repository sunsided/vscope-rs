//! Two-component 32-bit float vector.

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A 2-D vector with `f32` components, equivalent to GLSL `vec2` / WGSL `vec2<f32>`.
///
/// `Vec2` is used throughout the crate for UV texture coordinates and 2-D
/// screen-space geometry. Both components are public so you can construct or
/// destructure values freely, but the constructor methods (`new`, `splat`, …)
/// are usually more ergonomic.
///
/// # Examples
///
/// ```
/// use vscope_rs::math::Vec2;
///
/// let v = Vec2::new(3.0, 4.0);
/// assert_eq!(v.length(), 5.0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    /// Horizontal (first) component.
    pub x: f32,
    /// Vertical (second) component.
    pub y: f32,
}

impl Vec2 {
    /// The zero vector `(0, 0)`.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    /// The all-ones vector `(1, 1)`.
    pub const ONE: Self = Self { x: 1.0, y: 1.0 };

    /// The unit vector along the positive X axis: `(1, 0)`.
    pub const X: Self = Self { x: 1.0, y: 0.0 };

    /// The unit vector along the positive Y axis: `(0, 1)`.
    pub const Y: Self = Self { x: 0.0, y: 1.0 };

    /// Creates a new vector with the given `x` and `y` components.
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Creates a vector with both components set to `v`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Vec2;
    ///
    /// assert_eq!(Vec2::splat(2.0), Vec2::new(2.0, 2.0));
    /// ```
    pub fn splat(v: f32) -> Self {
        Self { x: v, y: v }
    }

    /// Creates a vector from a two-element array `[x, y]`.
    pub fn from_array(a: [f32; 2]) -> Self {
        Self { x: a[0], y: a[1] }
    }

    /// Converts the vector to a two-element array `[x, y]`.
    pub fn to_array(self) -> [f32; 2] {
        [self.x, self.y]
    }

    /// Computes the dot product of `self` and `rhs`.
    ///
    /// Returns `self.x * rhs.x + self.y * rhs.y`.
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y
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

    /// Returns the Euclidean distance between `self` and `rhs`.
    ///
    /// Equivalent to `(self - rhs).length()`.
    pub fn distance(self, rhs: Self) -> f32 {
        (self - rhs).length()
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
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        self + (rhs - self) * t
    }

    /// Returns a vector whose components are the per-component minimum of
    /// `self` and `rhs`.
    pub fn min(self, rhs: Self) -> Self {
        Self::new(self.x.min(rhs.x), self.y.min(rhs.y))
    }

    /// Returns a vector whose components are the per-component maximum of
    /// `self` and `rhs`.
    pub fn max(self, rhs: Self) -> Self {
        Self::new(self.x.max(rhs.x), self.y.max(rhs.y))
    }

    /// Returns `self` rotated 90 degrees counter-clockwise: `(-y, x)`.
    ///
    /// For a unit vector this yields the unit normal 90 degrees CCW.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Vec2;
    ///
    /// assert_eq!(Vec2::X.perp(), Vec2::Y);
    /// ```
    pub fn perp(self) -> Self {
        Self::new(-self.y, self.x)
    }

    /// Computes the 2-D cross product (also called the perpendicular dot
    /// product) of `self` and `rhs`.
    ///
    /// Defined as `self.x * rhs.y - self.y * rhs.x`, which equals
    /// `|self| * |rhs| * sin(θ)` where `θ` is the signed angle from `self`
    /// to `rhs`. The result is positive when `rhs` is counter-clockwise from
    /// `self`, negative when clockwise, and zero when they are collinear.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Vec2;
    ///
    /// assert_eq!(Vec2::X.perp_dot(Vec2::Y), 1.0);
    /// ```
    pub fn perp_dot(self, rhs: Self) -> f32 {
        self.x * rhs.y - self.y * rhs.x
    }
}

impl Add for Vec2 {
    type Output = Self;
    /// Adds two vectors component-wise.
    fn add(self, r: Self) -> Self {
        Self::new(self.x + r.x, self.y + r.y)
    }
}

impl Sub for Vec2 {
    type Output = Self;
    /// Subtracts `r` from `self` component-wise.
    fn sub(self, r: Self) -> Self {
        Self::new(self.x - r.x, self.y - r.y)
    }
}

impl Mul<f32> for Vec2 {
    type Output = Self;
    /// Scales all components of the vector by scalar `f`.
    fn mul(self, f: f32) -> Self {
        Self::new(self.x * f, self.y * f)
    }
}

impl Mul<Vec2> for f32 {
    type Output = Vec2;
    /// Scales all components of `v` by scalar `self`.
    fn mul(self, v: Vec2) -> Vec2 {
        v * self
    }
}

impl Div<f32> for Vec2 {
    type Output = Self;
    /// Divides all components of the vector by scalar `f` (multiplies by `1/f`).
    fn div(self, f: f32) -> Self {
        self * (1.0 / f)
    }
}

impl Neg for Vec2 {
    type Output = Self;
    /// Negates both components of the vector.
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

impl AddAssign for Vec2 {
    /// Adds `r` to `self` component-wise in place.
    fn add_assign(&mut self, r: Self) {
        self.x += r.x;
        self.y += r.y;
    }
}

impl SubAssign for Vec2 {
    /// Subtracts `r` from `self` component-wise in place.
    fn sub_assign(&mut self, r: Self) {
        self.x -= r.x;
        self.y -= r.y;
    }
}

impl MulAssign<f32> for Vec2 {
    /// Scales all components of `self` by scalar `f` in place.
    fn mul_assign(&mut self, f: f32) {
        self.x *= f;
        self.y *= f;
    }
}

impl DivAssign<f32> for Vec2 {
    /// Divides all components of `self` by scalar `f` in place (multiplies by `1/f`).
    fn div_assign(&mut self, f: f32) {
        *self *= 1.0 / f;
    }
}
