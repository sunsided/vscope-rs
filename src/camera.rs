//! First-person camera: position, orientation, uniform construction, and keyboard movement.

use std::collections::HashSet;

use winit::keyboard::KeyCode;

use crate::math::{Mat4, Vec3, Vec4};

/// First-person fly camera.
///
/// Orientation is stored as two Euler angles in radians: yaw (Y-axis) and
/// pitch (X-axis). Roll is always zero. The forward vector is recomputed
/// from angles each frame rather than accumulated, preventing floating-point
/// drift over time.
pub struct Camera {
    /// World-space position in metres.
    pub position: Vec3,
    /// Rotation around the Y axis in radians. Positive yaw rotates left (CCW when viewed from above).
    pub yaw: f32,
    /// Rotation around the X axis in radians, clamped to ±89° (±FRAC_PI_2 * 0.99). Positive pitch looks up.
    pub pitch: f32,
}

/// GPU-side camera uniform (view-projection matrix).
///
/// `#[repr(C)]` and `bytemuck::{Pod, Zeroable}` make this safe to cast
/// directly to bytes for upload via `wgpu::Queue::write_buffer`.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CameraUniform {
    /// Column-major view-projection matrix, matching WGSL `mat4x4<f32>`. Updated every frame.
    pub view_proj: [[f32; 4]; 4],
}

impl Camera {
    /// Create a camera positioned inside Room 1, looking in the -Z direction.
    ///
    /// Starting position `(3.5, 1.5, -4.5)` places the camera roughly in the
    /// centre of the first room at eye height. Yaw and pitch start at zero so
    /// the camera faces along -Z (into the room from the south wall).
    pub fn new() -> Self {
        // Start in Room 1, roughly centre, looking toward -Z (into the room).
        Self {
            position: Vec3::new(3.5, 1.5, -4.5),
            yaw: 0.0,
            pitch: 0.0,
        }
    }

    /// Compute the forward unit vector from the current yaw and pitch.
    ///
    /// Derived by rotating -Z by yaw around Y, then by pitch around X:
    /// ```text
    /// forward.x = -sin(yaw) * cos(pitch)
    /// forward.y =  sin(pitch)
    /// forward.z = -cos(yaw) * cos(pitch)
    /// ```
    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(-sy * cp, sp, -cy * cp)
    }

    /// Compute the right unit vector from the current yaw (ignores pitch).
    ///
    /// Lies in the XZ plane:
    /// ```text
    /// right.x =  cos(yaw)
    /// right.y =  0
    /// right.z = -sin(yaw)
    /// ```
    pub fn right(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin())
    }

    /// Build a view-projection uniform for the sky pass (rotation only, no translation).
    ///
    /// Constructs a full look-at view matrix, then zeroes the translation column so
    /// the sky dome appears at infinity - it rotates with the camera but never
    /// translates. The W column is replaced with `Vec4::W` (identity translation):
    /// ```text
    /// view_rot = Mat4::from_cols(view.x_axis(), view.y_axis(), view.z_axis(), Vec4::W)
    /// ```
    /// Uses 90° vertical FOV and depth range [0.1, 200.0].
    pub fn build_sky_uniform(&self, aspect: f32) -> CameraUniform {
        let view = Mat4::look_at_rh(self.position, self.position + self.forward(), Vec3::Y);
        // Zero translation so the dome follows camera rotation only (appears at infinity).
        let view_rot = Mat4::from_cols(view.x_axis(), view.y_axis(), view.z_axis(), Vec4::W);
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, aspect, 0.1, 200.0);
        CameraUniform {
            view_proj: (proj * view_rot).to_cols_array_2d(),
        }
    }

    /// Build a full view-projection uniform for the main scene pass.
    ///
    /// Uses a right-handed look-at view matrix (full translation included) and
    /// a 90° vertical FOV perspective projection with depth range [0.1, 200.0].
    /// The 90° FOV matches the original "FOV~90°" comment in the V-Scope C++ engine.
    pub fn build_uniform(&self, aspect: f32) -> CameraUniform {
        let view = Mat4::look_at_rh(self.position, self.position + self.forward(), Vec3::Y);
        // 90° vertical FOV matches original viewcone comment ("FOV~90°").
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, aspect, 0.1, 200.0);
        CameraUniform {
            view_proj: (proj * view).to_cols_array_2d(),
        }
    }
}

/// Update camera position and yaw from currently-held keys, scaled by `dt` seconds.
///
/// Movement speed: 5 m/s. Arrow-key rotation speed: 1.8 rad/s.
/// Key bindings:
/// - W/S: move forward/backward along the camera forward vector.
/// - A/D: strafe left/right along the camera right vector.
/// - Space/LShift: move up/down along world +Y.
/// - Left/Right arrows: rotate yaw left/right.
///
/// Mouse look is handled in `App::device_event` (sensitivity 0.002 rad/pixel).
pub fn update_camera(cam: &mut Camera, keys: &HashSet<KeyCode>, dt: f32) {
    const SPEED: f32 = 5.0; // Movement speed in metres per second.
    const ROT: f32 = 1.8; // Arrow-key rotation speed in radians per second.

    let fwd = cam.forward();
    let right = cam.right();

    if keys.contains(&KeyCode::KeyW) {
        cam.position += fwd * SPEED * dt;
    }
    if keys.contains(&KeyCode::KeyS) {
        cam.position -= fwd * SPEED * dt;
    }
    if keys.contains(&KeyCode::KeyA) {
        cam.position -= right * SPEED * dt;
    }
    if keys.contains(&KeyCode::KeyD) {
        cam.position += right * SPEED * dt;
    }
    if keys.contains(&KeyCode::Space) {
        cam.position += Vec3::Y * SPEED * dt;
    }
    if keys.contains(&KeyCode::ShiftLeft) {
        cam.position -= Vec3::Y * SPEED * dt;
    }
    if keys.contains(&KeyCode::ArrowLeft) {
        cam.yaw += ROT * dt;
    }
    if keys.contains(&KeyCode::ArrowRight) {
        cam.yaw -= ROT * dt;
    }
}
