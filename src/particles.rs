//! Billboard point-sprite particle fountain.
//!
//! Simulates up to [`MAX`] particles emitted from a fixed world-space origin.
//! Each frame, [`Particles::update`] advances physics (Euler integration with
//! gravity) and emits new particles via a rate-accumulator, then
//! [`Particles::fill_vertices`] writes camera-aligned billboard quads into a
//! vertex buffer for GPU upload.
//!
//! Randomness uses a Xorshift32 PRNG seeded with `0xcafe_babe`.

/// Maximum live particle count; the pool is pre-allocated to this size.
pub const MAX: usize = 400;

/// Target emission rate in particles per second.
const EMIT_RATE: f32 = 50.0;

/// Downward acceleration (m/s^2 in world units); applied to Y velocity each tick.
const GRAVITY: f32 = -1.5;

/// Internal per-particle state (not visible to the GPU).
struct Particle {
    /// World-space position `[x, y, z]`.
    pos: [f32; 3],
    /// Velocity vector `[vx, vy, vz]` in world units per second.
    vel: [f32; 3],
    /// Elapsed lifetime in seconds.
    age: f32,
    /// Total lifetime in seconds; particle dies when `age >= max_age`.
    max_age: f32,
    /// Half-size of the billboard quad in world units.
    size: f32,
    /// Red channel `[0, 1]`.
    r: f32,
    /// Green channel `[0, 1]`; blue is always 0 (fire orange palette).
    g: f32,
    /// Whether this slot is occupied.
    alive: bool,
}

/// GPU vertex for a single billboard corner.
///
/// `#[repr(C)]` ensures the layout matches the WGSL shader's vertex input:
/// - location 0: `position` (Float32x3, offset 0)
/// - location 1: `color` (Float32x4, offset 12)
/// - location 2: `uv` (Float32x2, offset 28)
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    /// World-space corner position.
    pub position: [f32; 3],
    /// RGBA color with alpha fading from 1 (new) to 0 (dying).
    pub color: [f32; 4],
    /// Texture coordinate for this corner.
    pub uv: [f32; 2],
}

impl Vertex {
    /// Returns the wgpu vertex buffer layout descriptor for [`Vertex`].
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

/// Particle system state: pool, RNG, and emission accumulator.
pub struct Particles {
    /// World-space emission point; new particles spawn near this position.
    pub origin: [f32; 3],
    /// Fixed-size particle pool (pre-allocated, slots reused).
    particles: Vec<Particle>,
    /// Xorshift32 state; seeded with `0xcafe_babe` in [`Particles::new`].
    rng: u32,
    /// Fractional particle carry-over between frames (rate-accumulator pattern).
    ///
    /// Accumulates `EMIT_RATE * dt` each tick; the integer part gives the number
    /// of particles to spawn this frame; the fractional remainder carries forward
    /// so that the long-run average matches `EMIT_RATE` exactly.
    emit_residue: f32,
}

impl Particles {
    /// Creates a particle system at the given world-space `origin`.
    ///
    /// Pre-allocates [`MAX`] dead particles and seeds the Xorshift32 RNG with
    /// `0xcafe_babe`.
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

    /// Xorshift32 step - advances internal RNG state and returns the new value.
    ///
    /// The three XOR-shift constants `(13, 17, 5)` form one of Marsaglia's
    /// maximal-period Xorshift32 triplets (period 2^32 - 1).
    fn xrand(&mut self) -> u32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng
    }

    /// Uniform random float in `[0, 1)`.
    ///
    /// Drops the low 8 bits (which have the shortest period in xorshift outputs)
    /// and divides the remaining 24-bit value by `2^24`.
    fn frand(&mut self) -> f32 {
        (self.xrand() >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Uniform random float in `[lo, hi)`.
    fn frange(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.frand() * (hi - lo)
    }

    /// Activates the first dead slot with freshly randomised properties.
    ///
    /// Does nothing if the pool is full. Randomised ranges:
    /// - lifetime: 1.5 - 4.0 s
    /// - horizontal spread: x in [-0.6, 0.6], z in [-0.3, 0.3] (relative to origin)
    /// - initial velocity: vx/vz in [-0.5, 0.5], vy in [0.8, 2.5] (upward burst)
    /// - size (half-extent): 0.04 - 0.14 world units
    /// - color: r in [0.85, 1.0], g in [0.15, 0.65] (orange-yellow fire tones)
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

    /// Advances all live particles by `dt` seconds and emits new ones.
    ///
    /// Physics step (Euler integration):
    /// 1. Age each particle; kill it when `age >= max_age`.
    /// 2. Apply gravity: `vel.y += GRAVITY * dt`.
    /// 3. Integrate position: `pos += vel * dt`.
    ///
    /// Emission (rate-accumulator):
    /// - `emit_residue += EMIT_RATE * dt`
    /// - Spawn `floor(emit_residue)` particles this frame.
    /// - Carry the fractional remainder forward to the next frame.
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

    /// Writes camera-aligned billboard quads for all live particles into `buf`.
    ///
    /// `cam_right` is the camera's right vector (from the view matrix);
    /// `cam_up` is a fixed world-up vector `[0, 1, 0]` (not the camera's up axis),
    /// so billboards are yaw-aligned rather than fully camera-facing.
    /// Each particle produces two triangles (6 vertices) forming a
    /// quad centred on `p.pos` and scaled by `p.size`:
    ///
    /// ```text
    ///   tl --- tr
    ///   |  \    |
    ///   |   \   |
    ///   bl --- br
    /// ```
    ///
    /// - tl = pos - right*s + up*s
    /// - bl = pos - right*s - up*s
    /// - tr = pos + right*s + up*s
    /// - br = pos + right*s - up*s
    ///
    /// Alpha fades linearly from 1.0 (birth) to 0.0 (death).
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
