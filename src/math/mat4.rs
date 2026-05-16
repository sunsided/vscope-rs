//! 4x4 column-major 32-bit float matrix.
//!
//! This module provides [`Mat4`]: a 4x4 matrix type suitable for 3-D
//! transformations, view/projection matrices, and GPU uniform buffers.
//! All arithmetic is done in `f32`.

use crate::math::{Vec3, Vec4};
use std::ops::{Add, Mul, MulAssign, Neg, Sub};

/// A 4x4 matrix with `f32` components stored in column-major order.
///
/// `cols[c][r]` is the element at column `c`, row `r` - the same layout as
/// GLSL/WGSL `mat4x4<f32>` and `bytemuck`-safe GPU uniform buffers.
/// The translation vector lives in `cols[3]` (the fourth column, rows 0-2).
///
/// All constructors use right-handed conventions unless the name ends in `_lh`.
///
/// # Examples
///
/// ```
/// use vscope_rs::math::Mat4;
/// let m = Mat4::identity();
/// assert_eq!(m.get_location(), vscope_rs::math::Vec3::ZERO);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    /// Column-major storage: `cols[c][r]` is column `c`, row `r`.
    pub cols: [[f32; 4]; 4],
}

/// Returns [`Mat4::identity()`] as the default value.
impl Default for Mat4 {
    fn default() -> Self {
        Self::identity()
    }
}

impl Mat4 {
    /// Return the 4x4 identity matrix.
    ///
    /// The identity matrix leaves any vector or matrix unchanged under
    /// multiplication: `M * I = M` and `I * v = v`.
    /// Diagonal entries are `1.0`; all off-diagonal entries are `0.0`.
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

    /// Return the all-zeros matrix.
    ///
    /// Every component is `0.0`. Multiplying any matrix by the zero matrix
    /// yields the zero matrix.
    pub fn zero() -> Self {
        Self {
            cols: [[0.0; 4]; 4],
        }
    }

    /// Construct from four column vectors.
    ///
    /// `x` becomes `cols[0]`, `y` becomes `cols[1]`, `z` becomes `cols[2]`,
    /// and `w` becomes `cols[3]`.
    pub fn from_cols(x: Vec4, y: Vec4, z: Vec4, w: Vec4) -> Self {
        Self {
            cols: [x.to_array(), y.to_array(), z.to_array(), w.to_array()],
        }
    }

    /// Construct from 16 floats given in row-major order.
    ///
    /// Arguments `r00, r01, r02, r03` are the first row, `r10`-`r13` the second
    /// row, etc. Internally transposed to column-major storage so that
    /// `cols[c][r]` holds the element named `r<r><c>` in the argument list.
    ///
    /// The `#[allow(clippy::too_many_arguments)]` attribute suppresses Clippy's
    /// warning for this wide constructor.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// // Build the identity via from_rows and verify it equals Mat4::identity().
    /// let m = Mat4::from_rows(
    ///     1.0, 0.0, 0.0, 0.0,
    ///     0.0, 1.0, 0.0, 0.0,
    ///     0.0, 0.0, 1.0, 0.0,
    ///     0.0, 0.0, 0.0, 1.0,
    /// );
    /// assert_eq!(m, Mat4::identity());
    /// ```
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

    /// Return the first column as a [`Vec4`] - the X basis vector.
    ///
    /// For a rotation matrix this is the "right" direction in world space after
    /// the rotation is applied.
    pub fn x_axis(self) -> Vec4 {
        Vec4::from_array(self.cols[0])
    }

    /// Return the second column as a [`Vec4`] - the Y basis vector.
    ///
    /// For a rotation matrix this is the "up" direction in world space after
    /// the rotation is applied.
    pub fn y_axis(self) -> Vec4 {
        Vec4::from_array(self.cols[1])
    }

    /// Return the third column as a [`Vec4`] - the Z basis vector.
    ///
    /// In a right-handed coordinate system this points away from the camera
    /// (i.e. `-forward`). For a rotation matrix it is the "out-of-screen"
    /// direction after the rotation is applied.
    pub fn z_axis(self) -> Vec4 {
        Vec4::from_array(self.cols[2])
    }

    /// Return the fourth column as a [`Vec4`] - the translation column.
    ///
    /// For a TRS (translate-rotate-scale) matrix, `w_axis().xyz()` is the
    /// world-space translation and the `w` component is `1.0`.
    pub fn w_axis(self) -> Vec4 {
        Vec4::from_array(self.cols[3])
    }

    /// Return columns as `[[f32; 4]; 4]` for passing to `bytemuck` / wgpu.
    ///
    /// The returned array has the same column-major layout as [`cols`](Self::cols),
    /// which matches the memory layout expected by GLSL/WGSL uniform buffers.
    pub fn to_cols_array_2d(self) -> [[f32; 4]; 4] {
        self.cols
    }

    /// Extract the translation vector from `cols[3]` rows 0-2.
    ///
    /// Valid for TRS matrices where `cols[3]` holds `(tx, ty, tz, 1)`.
    /// The result is meaningless for pure projection matrices.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::{Mat4, Vec3};
    /// let m = Mat4::from_translation(1.0, 2.0, 3.0);
    /// assert_eq!(m.get_location(), Vec3::new(1.0, 2.0, 3.0));
    /// ```
    pub fn get_location(self) -> Vec3 {
        Vec3::new(self.cols[3][0], self.cols[3][1], self.cols[3][2])
    }

    /// Return `true` if this matrix equals [`Mat4::identity()`] (exact comparison).
    ///
    /// Uses `PartialEq` on `f32`, so accumulated floating-point error can cause
    /// this to return `false` even for matrices that are numerically close to
    /// the identity. Prefer an epsilon-based check in those cases.
    pub fn is_identity(self) -> bool {
        self == Self::identity()
    }

    /// Component-wise matrix addition: `self + rhs`.
    ///
    /// Each element `result.cols[c][r] = self.cols[c][r] + rhs.cols[c][r]`.
    /// Implemented by the [`Add`] operator.
    pub fn add_mat(self, rhs: Self) -> Self {
        let mut r = self;
        for c in 0..4 {
            for row in 0..4 {
                r.cols[c][row] += rhs.cols[c][row];
            }
        }
        r
    }

    /// Component-wise matrix subtraction: `self - rhs`.
    ///
    /// Each element `result.cols[c][r] = self.cols[c][r] - rhs.cols[c][r]`.
    /// Implemented by the [`Sub`] operator.
    pub fn sub_mat(self, rhs: Self) -> Self {
        let mut r = self;
        for c in 0..4 {
            for row in 0..4 {
                r.cols[c][row] -= rhs.cols[c][row];
            }
        }
        r
    }

    /// Multiply all components by scalar `f`.
    ///
    /// Each element `result.cols[c][r] = self.cols[c][r] * f`.
    /// Implemented by the [`Mul<f32>`] operator and used internally by [`Neg`].
    pub fn scale_f(self, f: f32) -> Self {
        let mut r = self;
        for c in 0..4 {
            for row in 0..4 {
                r.cols[c][row] *= f;
            }
        }
        r
    }

    /// Matrix multiplication: `self * rhs`.
    ///
    /// Result element `[c][r]` is the dot product of row `r` of `self` with
    /// column `c` of `rhs`. Column-major indexing:
    ///
    /// ```text
    /// result.cols[c][r] = sum_k  self.cols[k][r] * rhs.cols[c][k]
    /// ```
    ///
    /// Implemented by the [`Mul<Mat4>`] operator.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// let a = Mat4::identity();
    /// let b = Mat4::from_translation(1.0, 2.0, 3.0);
    /// assert_eq!(a.mul_mat4(b), b);
    /// ```
    pub fn mul_mat4(self, rhs: Self) -> Self {
        let mut result = Self::zero();
        for c in 0..4 {
            for r in 0..4 {
                result.cols[c][r] = (0..4).map(|k| self.cols[k][r] * rhs.cols[c][k]).sum();
            }
        }
        result
    }

    /// Multiply matrix by a column vector: `self * v`.
    ///
    /// Each output component is the dot product of a matrix row with `v`:
    ///
    /// ```text
    /// result.x = cols[0][0]*v.x + cols[1][0]*v.y + cols[2][0]*v.z + cols[3][0]*v.w
    /// result.y = cols[0][1]*v.x + cols[1][1]*v.y + cols[2][1]*v.z + cols[3][1]*v.w
    /// result.z = cols[0][2]*v.x + cols[1][2]*v.y + cols[2][2]*v.z + cols[3][2]*v.w
    /// result.w = cols[0][3]*v.x + cols[1][3]*v.y + cols[2][3]*v.z + cols[3][3]*v.w
    /// ```
    ///
    /// Implemented by the [`Mul<Vec4>`] operator.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::{Mat4, Vec4};
    /// let v = Mat4::identity().mul_vec4(Vec4::new(1.0, 2.0, 3.0, 1.0));
    /// assert_eq!(v, Vec4::new(1.0, 2.0, 3.0, 1.0));
    /// ```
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

    /// Right-handed look-at view matrix (matches `glam::Mat4::look_at_rh`).
    ///
    /// Constructs a view matrix that transforms world-space coordinates into
    /// camera/view space, with the camera at `eye`, looking toward `center`,
    /// and `up` defining the world up direction.
    ///
    /// The three basis vectors in view space:
    ///
    /// ```text
    /// f = normalize(center - eye)   // forward (into scene)
    /// s = normalize(f x up)         // right
    /// u = s x f                     // up (reorthogonalised)
    /// ```
    ///
    /// Resulting column-major matrix:
    ///
    /// ```text
    /// cols[0] = ( s.x,  u.x, -f.x, 0)
    /// cols[1] = ( s.y,  u.y, -f.y, 0)
    /// cols[2] = ( s.z,  u.z, -f.z, 0)
    /// cols[3] = (-s·eye, -u·eye, f·eye, 1)
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::{Mat4, Vec3};
    /// // Camera at origin looking at +Z has the identity as its view matrix
    /// // (ignoring the specific convention - just check it doesn't panic).
    /// let _ = Mat4::look_at_rh(Vec3::ZERO, Vec3::Z, Vec3::Y);
    /// ```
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

    /// Left-handed look-at view matrix.
    ///
    /// Constructs a view matrix with the camera at `eye`, looking toward
    /// `center`, with `up` as the world up direction, using left-handed
    /// coordinate conventions.
    ///
    /// The three basis vectors in view space:
    ///
    /// ```text
    /// f = normalize(center - eye)   // forward (into scene, +Z in LH)
    /// s = normalize(up x f)         // right
    /// u = f x s                     // up (reorthogonalised)
    /// ```
    ///
    /// Note the sign difference vs [`look_at_rh`](Self::look_at_rh): the Z
    /// column stores `+f` instead of `-f`, and the cross-product order for `s`
    /// is reversed.
    ///
    /// Resulting column-major matrix:
    ///
    /// ```text
    /// cols[0] = ( s.x,  u.x,  f.x, 0)
    /// cols[1] = ( s.y,  u.y,  f.y, 0)
    /// cols[2] = ( s.z,  u.z,  f.z, 0)
    /// cols[3] = (-s·eye, -u·eye, -f·eye, 1)
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::{Mat4, Vec3};
    /// let _ = Mat4::look_at_lh(Vec3::ZERO, Vec3::Z, Vec3::Y);
    /// ```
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

    /// Right-handed perspective projection, depth range [0, 1] (wgpu/Vulkan NDC).
    ///
    /// Maps the view frustum into clip space with Z in [0, 1].
    /// Given half-angle cotangent `h = cot(fov_y/2)`:
    ///
    /// ```text
    /// w = h / aspect
    /// r = far / (near - far)
    ///
    /// cols[0] = (w,  0,  0,     0)
    /// cols[1] = (0,  h,  0,     0)
    /// cols[2] = (0,  0,  r,    -1)
    /// cols[3] = (0,  0,  r*near, 0)
    /// ```
    ///
    /// The `-1` in `cols[2][3]` causes the W output to equal `-view_z`,
    /// making the standard perspective divide work correctly.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// use std::f32::consts::FRAC_PI_2;
    /// let p = Mat4::perspective_rh(FRAC_PI_2, 16.0 / 9.0, 0.1, 1000.0);
    /// // The W row must be (0, 0, -1, 0) for a standard RH perspective.
    /// assert_eq!(p.cols[2][3], -1.0);
    /// ```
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

    /// Left-handed perspective projection (ported from the original V-Scope C++ engine's `Projection()`).
    ///
    /// Returns [`Mat4::zero()`] if `sin(fov/2) < 1e-8` (degenerate FOV) or
    /// `|far - near| < 1e-8` (degenerate depth range).
    ///
    /// Cotangent form:
    ///
    /// ```text
    /// cot = cos(fov/2) / sin(fov/2)
    /// q   = far / (far - near)
    ///
    /// cols[0] = (cot/aspect, 0,   0,      0)
    /// cols[1] = (0,          cot, 0,      0)
    /// cols[2] = (0,          0,   q,      1)
    /// cols[3] = (0,          0,  -q*near, 0)
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// use std::f32::consts::FRAC_PI_2;
    /// let p = Mat4::perspective_lh(FRAC_PI_2, 16.0 / 9.0, 0.1, 1000.0);
    /// // The W row must be (0, 0, 1, 0) for a standard LH perspective.
    /// assert_eq!(p.cols[2][3], 1.0);
    /// ```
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

    /// Uniform or non-uniform scale matrix.
    ///
    /// Produces a diagonal matrix with entries `(sx, sy, sz, 1)` on the
    /// diagonal. Scaling is applied in each axis independently.
    ///
    /// ```text
    /// cols[0] = (sx,  0,  0, 0)
    /// cols[1] = ( 0, sy,  0, 0)
    /// cols[2] = ( 0,  0, sz, 0)
    /// cols[3] = ( 0,  0,  0, 1)
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// let m = Mat4::from_scale(2.0, 2.0, 2.0);
    /// assert_eq!(m.cols[0][0], 2.0);
    /// assert_eq!(m.cols[1][1], 2.0);
    /// assert_eq!(m.cols[2][2], 2.0);
    /// assert_eq!(m.cols[3][3], 1.0);
    /// ```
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

    /// Translation matrix.
    ///
    /// The upper-left 3x3 is the identity; the translation lives in `cols[3]`:
    ///
    /// ```text
    /// cols[0] = (1, 0, 0, 0)
    /// cols[1] = (0, 1, 0, 0)
    /// cols[2] = (0, 0, 1, 0)
    /// cols[3] = (x, y, z, 1)
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::{Mat4, Vec3};
    /// let m = Mat4::from_translation(3.0, 0.0, 0.0);
    /// assert_eq!(m.get_location(), Vec3::new(3.0, 0.0, 0.0));
    /// ```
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

    /// Rotation matrix around the X axis by `angle` radians (right-hand rule).
    ///
    /// Positive angles rotate from +Y toward +Z. Let `s = sin(angle)`,
    /// `c = cos(angle)`:
    ///
    /// ```text
    /// cols[0] = (1,  0,  0, 0)
    /// cols[1] = (0,  c,  s, 0)
    /// cols[2] = (0, -s,  c, 0)
    /// cols[3] = (0,  0,  0, 1)
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// // Zero-angle rotation must be the identity.
    /// assert_eq!(Mat4::from_rotation_x(0.0), Mat4::identity());
    /// ```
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

    /// Rotation matrix around the Y axis by `angle` radians (right-hand rule).
    ///
    /// Positive angles rotate from +Z toward +X. Let `s = sin(angle)`,
    /// `c = cos(angle)`:
    ///
    /// ```text
    /// cols[0] = ( c, 0, -s, 0)
    /// cols[1] = ( 0, 1,  0, 0)
    /// cols[2] = ( s, 0,  c, 0)
    /// cols[3] = ( 0, 0,  0, 1)
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// assert_eq!(Mat4::from_rotation_y(0.0), Mat4::identity());
    /// ```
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

    /// Rotation matrix around the Z axis by `angle` radians (right-hand rule).
    ///
    /// Positive angles rotate from +X toward +Y. Let `s = sin(angle)`,
    /// `c = cos(angle)`:
    ///
    /// ```text
    /// cols[0] = ( c, s, 0, 0)
    /// cols[1] = (-s, c, 0, 0)
    /// cols[2] = ( 0, 0, 1, 0)
    /// cols[3] = ( 0, 0, 0, 1)
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// assert_eq!(Mat4::from_rotation_z(0.0), Mat4::identity());
    /// ```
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

    /// Rotation matrix for `angle` radians around an arbitrary unit `axis`.
    ///
    /// Rodrigues' rotation formula. `axis` is normalised internally. Let
    /// `t = 1 - cos(angle)`, `s = sin(angle)`, `c = cos(angle)`,
    /// `(x, y, z) = normalize(axis)`:
    ///
    /// ```text
    /// cols[0] = (t*x*x + c,     t*x*y + s*z,  t*x*z - s*y,  0)
    /// cols[1] = (t*x*y - s*z,   t*y*y + c,    t*y*z + s*x,  0)
    /// cols[2] = (t*x*z + s*y,   t*y*z - s*x,  t*z*z + c,    0)
    /// cols[3] = (0,             0,            0,             1)
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::{Mat4, Vec3};
    /// // Rotating by 0 around any axis must give the identity.
    /// assert_eq!(Mat4::from_axis_angle(Vec3::Y, 0.0), Mat4::identity());
    /// ```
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

    /// Swap rows and columns: `result.cols[r][c] = self.cols[c][r]`.
    ///
    /// The transpose of a rotation matrix equals its inverse. Transposing a
    /// column-major matrix and then interpreting it as row-major (or vice versa)
    /// yields the same result.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// // The identity is its own transpose.
    /// assert_eq!(Mat4::identity().transpose(), Mat4::identity());
    /// ```
    pub fn transpose(self) -> Self {
        let mut r = Self::zero();
        for c in 0..4 {
            for row in 0..4 {
                r.cols[row][c] = self.cols[c][row];
            }
        }
        r
    }

    /// Compute the 4x4 determinant via cofactor expansion along column 0.
    ///
    /// Reduces to four 3x3 determinants (`sub3`), each computed by Sarrus'
    /// rule (three-term expansion). Returns zero for singular matrices.
    ///
    /// ```text
    /// det = m(0,0) * sub3(1,2,3, 1,2,3)
    ///     - m(1,0) * sub3(0,2,3, 1,2,3)
    ///     + m(2,0) * sub3(0,1,3, 1,2,3)
    ///     - m(3,0) * sub3(0,1,2, 1,2,3)
    /// ```
    ///
    /// where `m(r, c) = cols[c][r]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// assert_eq!(Mat4::identity().determinant(), 1.0);
    /// assert_eq!(Mat4::zero().determinant(), 0.0);
    /// ```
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

    /// Compute the matrix inverse, or `None` if the matrix is singular.
    ///
    /// Uses the adjugate (classical adjoint) method: compute the 4x4 cofactor
    /// matrix, transpose it, divide by the determinant. Returns `None` when
    /// `|det| < 1e-8`.
    ///
    /// Each cofactor is a signed 3x3 determinant of the submatrix formed by
    /// deleting one row and one column. The adjugate is the transpose of the
    /// cofactor matrix, so `adj[c][r] = cofactor(r, c)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// let m = Mat4::identity();
    /// assert_eq!(m.inverse(), Some(Mat4::identity()));
    /// ```
    ///
    /// ```
    /// use vscope_rs::math::Mat4;
    /// // The zero matrix has no inverse.
    /// assert_eq!(Mat4::zero().inverse(), None);
    /// ```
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

/// Matrix multiplication via [`Mat4::mul_mat4`].
impl Mul for Mat4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.mul_mat4(rhs)
    }
}

/// Matrix multiplication in place via [`Mat4::mul_mat4`].
impl MulAssign for Mat4 {
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_mat4(rhs);
    }
}

/// Matrix-vector multiplication via [`Mat4::mul_vec4`].
impl Mul<Vec4> for Mat4 {
    type Output = Vec4;
    fn mul(self, v: Vec4) -> Vec4 {
        self.mul_vec4(v)
    }
}

/// Component-wise addition via [`Mat4::add_mat`].
impl Add for Mat4 {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        self.add_mat(r)
    }
}

/// Component-wise subtraction via [`Mat4::sub_mat`].
impl Sub for Mat4 {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        self.sub_mat(r)
    }
}

/// Scale all components by scalar `f` via [`Mat4::scale_f`].
impl Mul<f32> for Mat4 {
    type Output = Self;
    fn mul(self, f: f32) -> Self {
        self.scale_f(f)
    }
}

/// Negate all components (equivalent to `self * -1.0`) via [`Mat4::scale_f`].
impl Neg for Mat4 {
    type Output = Self;
    fn neg(self) -> Self {
        self.scale_f(-1.0)
    }
}
