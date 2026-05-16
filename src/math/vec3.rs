use crate::math::mat4::Mat4;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const ONE: Self = Self {
        x: 1.0,
        y: 1.0,
        z: 1.0,
    };
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };
    pub const NEG_X: Self = Self {
        x: -1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const NEG_Y: Self = Self {
        x: 0.0,
        y: -1.0,
        z: 0.0,
    };
    pub const NEG_Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: -1.0,
    };

    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    pub fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }
    pub fn from_array(a: [f32; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }
    pub fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }
    pub fn distance(self, rhs: Self) -> f32 {
        (self - rhs).length()
    }
    pub fn distance_squared(self, rhs: Self) -> f32 {
        (self - rhs).length_squared()
    }

    pub fn normalize(self) -> Self {
        self * (1.0 / self.length())
    }
    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            self * (1.0 / len)
        } else {
            Self::ZERO
        }
    }

    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        self + (rhs - self) * t
    }
    pub fn min(self, rhs: Self) -> Self {
        Self::new(self.x.min(rhs.x), self.y.min(rhs.y), self.z.min(rhs.z))
    }
    pub fn max(self, rhs: Self) -> Self {
        Self::new(self.x.max(rhs.x), self.y.max(rhs.y), self.z.max(rhs.z))
    }

    /// Catmull-Rom spline interpolation (ported from reference-2).
    pub fn catmull_rom(p0: Self, p1: Self, p2: Self, p3: Self, t: f32) -> Self {
        let t2 = t * t;
        let t3 = t2 * t;
        let f0 = -t3 + 2.0 * t2 - t;
        let f1 = 3.0 * t3 - 5.0 * t2 + 2.0;
        let f2 = -3.0 * t3 + 4.0 * t2 + t;
        let f3 = t3 - t2;
        (p0 * f0 + p1 * f1 + p2 * f2 + p3 * f3) * 0.5
    }

    /// Hermite spline interpolation (ported from reference-2).
    /// v1/v2 are endpoint positions; t1/t2 are endpoint tangents.
    pub fn hermite(v1: Self, t1: Self, v2: Self, t2: Self, t: f32) -> Self {
        let t2s = t * t;
        let t3 = t2s * t;
        let f1 = 2.0 * t3 - 3.0 * t2s + 1.0;
        let f2 = -2.0 * t3 + 3.0 * t2s;
        let f3 = t3 - 2.0 * t2s + t;
        let f4 = t3 - t2s;
        v1 * f1 + v2 * f2 + t1 * f3 + t2 * f4
    }

    /// Transform as a point (w=1): applies translation.
    pub fn transform_point(self, m: &Mat4) -> Self {
        Self::new(
            m.cols[0][0] * self.x + m.cols[1][0] * self.y + m.cols[2][0] * self.z + m.cols[3][0],
            m.cols[0][1] * self.x + m.cols[1][1] * self.y + m.cols[2][1] * self.z + m.cols[3][1],
            m.cols[0][2] * self.x + m.cols[1][2] * self.y + m.cols[2][2] * self.z + m.cols[3][2],
        )
    }

    /// Transform as a normal/direction (w=0): ignores translation.
    pub fn transform_normal(self, m: &Mat4) -> Self {
        Self::new(
            m.cols[0][0] * self.x + m.cols[1][0] * self.y + m.cols[2][0] * self.z,
            m.cols[0][1] * self.x + m.cols[1][1] * self.y + m.cols[2][1] * self.z,
            m.cols[0][2] * self.x + m.cols[1][2] * self.y + m.cols[2][2] * self.z,
        )
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        Self::new(self.x + r.x, self.y + r.y, self.z + r.z)
    }
}
impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        Self::new(self.x - r.x, self.y - r.y, self.z - r.z)
    }
}
impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, f: f32) -> Self {
        Self::new(self.x * f, self.y * f, self.z * f)
    }
}
impl Mul<Vec3> for f32 {
    type Output = Vec3;
    fn mul(self, v: Vec3) -> Vec3 {
        v * self
    }
}
impl Div<f32> for Vec3 {
    type Output = Self;
    fn div(self, f: f32) -> Self {
        self * (1.0 / f)
    }
}
impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}
impl AddAssign for Vec3 {
    fn add_assign(&mut self, r: Self) {
        self.x += r.x;
        self.y += r.y;
        self.z += r.z;
    }
}
impl SubAssign for Vec3 {
    fn sub_assign(&mut self, r: Self) {
        self.x -= r.x;
        self.y -= r.y;
        self.z -= r.z;
    }
}
impl MulAssign<f32> for Vec3 {
    fn mul_assign(&mut self, f: f32) {
        self.x *= f;
        self.y *= f;
        self.z *= f;
    }
}
impl DivAssign<f32> for Vec3 {
    fn div_assign(&mut self, f: f32) {
        *self *= 1.0 / f;
    }
}
