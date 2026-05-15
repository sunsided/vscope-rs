pub const MAX: usize = 400;

const EMIT_RATE: f32 = 50.0;
const GRAVITY: f32 = -1.5;

struct Particle {
    pos: [f32; 3],
    vel: [f32; 3],
    age: f32,
    max_age: f32,
    size: f32,
    r: f32,
    g: f32,
    alive: bool,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
    pub uv: [f32; 2],
}

impl Vertex {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        use std::mem::size_of;
        wgpu::VertexBufferLayout {
            array_stride: size_of::<Self>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 28,
                    shader_location: 2,
                },
            ],
        }
    }
}

pub struct Particles {
    pub origin: [f32; 3],
    particles: Vec<Particle>,
    rng: u32,
    emit_residue: f32,
}

impl Particles {
    pub fn new(origin: [f32; 3]) -> Self {
        let particles = (0..MAX)
            .map(|_| Particle {
                pos: [0.0; 3],
                vel: [0.0; 3],
                age: 0.0,
                max_age: 1.0,
                size: 0.05,
                r: 1.0,
                g: 0.5,
                alive: false,
            })
            .collect();
        Self {
            origin,
            particles,
            rng: 0xcafe_babe,
            emit_residue: 0.0,
        }
    }

    fn xrand(&mut self) -> u32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng
    }

    fn frand(&mut self) -> f32 {
        (self.xrand() >> 8) as f32 / (1u32 << 24) as f32
    }

    fn frange(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.frand() * (hi - lo)
    }

    fn spawn_one(&mut self) {
        let Some(idx) = self.particles.iter().position(|p| !p.alive) else {
            return;
        };
        let max_age = self.frange(1.5, 4.0);
        let vx = self.frange(-0.5, 0.5);
        let vy = self.frange(0.8, 2.5);
        let vz = self.frange(-0.5, 0.5);
        let size = self.frange(0.04, 0.14);
        let r = self.frange(0.85, 1.0);
        let g = self.frange(0.15, 0.65);
        let ox = self.frange(-0.6, 0.6);
        let oz = self.frange(-0.3, 0.3);
        let origin = self.origin;
        self.particles[idx] = Particle {
            pos: [origin[0] + ox, origin[1], origin[2] + oz],
            vel: [vx, vy, vz],
            age: 0.0,
            max_age,
            size,
            r,
            g,
            alive: true,
        };
    }

    pub fn update(&mut self, dt: f32) {
        for p in &mut self.particles {
            if !p.alive {
                continue;
            }
            p.age += dt;
            if p.age >= p.max_age {
                p.alive = false;
                continue;
            }
            p.vel[1] += GRAVITY * dt;
            p.pos[0] += p.vel[0] * dt;
            p.pos[1] += p.vel[1] * dt;
            p.pos[2] += p.vel[2] * dt;
        }
        self.emit_residue += EMIT_RATE * dt;
        let count = self.emit_residue as usize;
        self.emit_residue -= count as f32;
        for _ in 0..count {
            self.spawn_one();
        }
    }

    // Fills billboard quads into buf. cam_right and cam_up are world-space unit vectors.
    pub fn fill_vertices(&self, cam_right: [f32; 3], cam_up: [f32; 3], buf: &mut Vec<Vertex>) {
        buf.clear();
        for p in &self.particles {
            if !p.alive {
                continue;
            }
            let alpha = (1.0 - p.age / p.max_age).max(0.0);
            let color = [p.r, p.g, 0.0, alpha];
            let s = p.size;
            let [rx, ry, rz] = [cam_right[0] * s, cam_right[1] * s, cam_right[2] * s];
            let [ux, uy, uz] = [cam_up[0] * s, cam_up[1] * s, cam_up[2] * s];
            let [px, py, pz] = p.pos;
            let tl = [px - rx + ux, py - ry + uy, pz - rz + uz];
            let bl = [px - rx - ux, py - ry - uy, pz - rz - uz];
            let tr = [px + rx + ux, py + ry + uy, pz + rz + uz];
            let br = [px + rx - ux, py + ry - uy, pz + rz - uz];
            let v = |pos: [f32; 3], uv: [f32; 2]| Vertex {
                position: pos,
                color,
                uv,
            };
            buf.push(v(tl, [0.0, 0.0]));
            buf.push(v(bl, [0.0, 1.0]));
            buf.push(v(tr, [1.0, 0.0]));
            buf.push(v(bl, [0.0, 1.0]));
            buf.push(v(br, [1.0, 1.0]));
            buf.push(v(tr, [1.0, 0.0]));
        }
    }
}
