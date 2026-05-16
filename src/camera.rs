use std::collections::HashSet;

use winit::keyboard::KeyCode;

use crate::math::{Mat4, Vec3, Vec4};

pub struct Camera {
    pub position: Vec3,
    /// Rotation around Y axis in radians.
    pub yaw: f32,
    /// Rotation around X axis in radians, clamped to ±89°.
    pub pitch: f32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
}

impl Camera {
    pub fn new() -> Self {
        // Start in Room 1, roughly centre, looking toward -Z (into the room).
        Self {
            position: Vec3::new(3.5, 1.5, -4.5),
            yaw: 0.0,
            pitch: 0.0,
        }
    }

    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(-sy * cp, sp, -cy * cp)
    }

    pub fn right(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin())
    }

    pub fn build_sky_uniform(&self, aspect: f32) -> CameraUniform {
        let view = Mat4::look_at_rh(self.position, self.position + self.forward(), Vec3::Y);
        // Zero translation so the dome follows camera rotation only (appears at infinity).
        let view_rot = Mat4::from_cols(view.x_axis(), view.y_axis(), view.z_axis(), Vec4::W);
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, aspect, 0.1, 200.0);
        CameraUniform {
            view_proj: (proj * view_rot).to_cols_array_2d(),
        }
    }

    pub fn build_uniform(&self, aspect: f32) -> CameraUniform {
        let view = Mat4::look_at_rh(self.position, self.position + self.forward(), Vec3::Y);
        // 90° vertical FOV matches original viewcone comment ("FOV~90°").
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, aspect, 0.1, 200.0);
        CameraUniform {
            view_proj: (proj * view).to_cols_array_2d(),
        }
    }
}

pub fn update_camera(cam: &mut Camera, keys: &HashSet<KeyCode>, dt: f32) {
    const SPEED: f32 = 5.0;
    const ROT: f32 = 1.8;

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
