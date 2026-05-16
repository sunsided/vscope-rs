//! Discrete wave-equation water simulation (128x128).
//!
//! Simulates shallow-water ripples using the explicit finite-difference
//! wave equation with damping, ported from `WATEREFFECT::ProcessWater`
//! (Method 2) in the original 2002 V-Scope C++ engine. Height is stored in two alternating float
//! buffers; the R8 encoded output drives a texture-distortion shader.

/// Width of the water grid in pixels.
pub const W: usize = 128;

/// Height of the water grid in pixels.
pub const H: usize = 128;

/// Damping factor applied to the wave recurrence each step: `1 / 1.05 ≈ 0.952`.
///
/// Multiplied into the wave equation result each frame. Without damping,
/// energy accumulates indefinitely. The value `1/1.05` was chosen in
/// the original V-Scope C++ engine to give natural decay while keeping waves visible for
/// several seconds.
const DAMPING: f32 = 1.0 / 1.05;

/// Scale factor for encoding float heights into R8Unorm bytes.
///
/// Heights in `buf_active` span a range much larger than [0, 1], so this
/// maps them into [0, 1] for the texture:
/// `pixel = clamp(h / ENCODE_SCALE + 0.5, 0, 1)`.
/// The `0.5` bias encodes the neutral height (zero displacement) as byte 127 (mid-grey;
/// `(0.5 * 255.0) as u8` truncates to 127).
const ENCODE_SCALE: f32 = 400.0;

/// Water ripple simulation state.
///
/// Call `update(dt)` each frame to advance the simulation, then upload
/// `pixels` to a `wgpu::Texture` as `R8Unorm` (128x128).
pub struct Water {
    /// Current active height buffer - one `f32` per pixel, row-major. Heights
    /// are signed, centred on zero (flat surface = all zeros).
    buf_active: Vec<f32>,

    /// Previous frame's heights (double-buffering). Swapped with `buf_active`
    /// at the end of each `update()`.
    buf_scratch: Vec<f32>,

    /// R8Unorm encoded heights - one `u8` per pixel. `128` = neutral (zero
    /// displacement); `0` = maximum negative; `255` = maximum positive.
    pub pixels: Vec<u8>,

    /// Xorshift32 PRNG state for random drop placement.
    rng: u32,

    /// Countdown in seconds until the next auto-raindrop. Resets to
    /// 0.25-0.55 s after each drop.
    drop_timer: f32,
}

impl Water {
    /// Create a new water simulation with two initial drops to seed the ripples.
    ///
    /// Drops at `(64, 40)` radius 8 strength 20 and `(30, 90)` radius 6 strength 18
    /// are placed immediately so there is visible wave activity from the first frame.
    pub fn new() -> Self {
        let mut w = Self {
            buf_active: vec![0.0; W * H],
            buf_scratch: vec![0.0; W * H],
            pixels: vec![128; W * H],
            rng: 0xdeadbeef,
            drop_timer: 0.0,
        };
        w.add_drop(64, 40, 8, 20.0);
        w.add_drop(30, 90, 6, 18.0);
        w
    }

    /// Advance the Xorshift32 PRNG by one step and return the new state.
    ///
    /// ```text
    /// state ^= state << 13
    /// state ^= state >> 17
    /// state ^= state << 5
    /// ```
    /// Period: 2^32 - 1 (zero is a fixed point; seed 0xDEADBEEF is non-zero).
    fn rand(&mut self) -> u32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng
    }

    /// Apply a circular ripple disturbance centred at `(cx, cy)`.
    ///
    /// Adds `strength * sqrt(dx^2 + dy^2)` to each pixel within `radius` of the
    /// centre. The ring-shaped impulse (stronger at the edge, zero at the centre)
    /// produces natural expanding ring waves rather than a flat disc pulse.
    pub fn add_drop(&mut self, cx: usize, cy: usize, radius: usize, strength: f32) {
        let r2 = (radius * radius) as f32;
        let xmin = cx.saturating_sub(radius);
        let xmax = (cx + radius + 1).min(W);
        let ymin = cy.saturating_sub(radius);
        let ymax = (cy + radius + 1).min(H);
        for y in ymin..ymax {
            for x in xmin..xmax {
                let dx = x as f32 - cx as f32;
                let dy = y as f32 - cy as f32;
                let d2 = dx * dx + dy * dy;
                if d2 <= r2 {
                    self.buf_active[y * W + x] += strength * d2.sqrt();
                }
            }
        }
    }

    /// Advance the simulation by `dt` seconds.
    ///
    /// **Raindrop:** `drop_timer` decrements each frame; when it expires a random
    /// drop is placed (`cx = rand % W`, `cy = rand % H`, `r = 3-11`, `s = 10-26`),
    /// and the timer resets to 0.25-0.55 s.
    ///
    /// **Wave equation (faithful port of WATEREFFECT Method 2):**
    /// ```text
    /// new[y,x] = (scratch[y-1,x] + scratch[y+1,x]
    ///            + scratch[y,x-1] + scratch[y,x+1]) * 0.5
    ///           - active[y,x]
    /// new[y,x] *= DAMPING
    /// ```
    /// This is the explicit finite-difference form of the 2-D wave equation
    /// with unit spatial step and wave speed c = 1/sqrt(2).
    /// The subtraction of the old `active` value is the discrete second time-derivative.
    /// Boundary conditions are Neumann (reflecting): out-of-bounds indices clamp to the
    /// nearest edge pixel, so waves reflect off the walls.
    ///
    /// **Height encoding:** each float is mapped to a byte:
    /// `pixel = clamp(h / ENCODE_SCALE + 0.5, 0.0, 1.0) * 255`.
    ///
    /// **Buffer swap:** `buf_active` and `buf_scratch` are swapped so the next
    /// frame reads the just-written values as the previous frame.
    pub fn update(&mut self, dt: f32) {
        self.drop_timer -= dt;
        if self.drop_timer <= 0.0 {
            let cx = self.rand() as usize % W;
            let cy = self.rand() as usize % H;
            let r = 3 + self.rand() as usize % 9;
            let s = 10.0 + (self.rand() % 160) as f32 * 0.1;
            self.add_drop(cx, cy, r, s);
            self.drop_timer = 0.25 + (self.rand() % 60) as f32 * 0.005;
        }

        for y in 0..H {
            for x in 0..W {
                let xm = if x > 0 { x - 1 } else { 0 };
                let xp = if x < W - 1 { x + 1 } else { W - 1 };
                let ym = if y > 0 { y - 1 } else { 0 };
                let yp = if y < H - 1 { y + 1 } else { H - 1 };
                let sum = self.buf_scratch[ym * W + x]
                    + self.buf_scratch[yp * W + x]
                    + self.buf_scratch[y * W + xm]
                    + self.buf_scratch[y * W + xp];
                self.buf_active[y * W + x] = (sum * 0.5 - self.buf_active[y * W + x]) * DAMPING;
            }
        }

        for i in 0..W * H {
            let h = (self.buf_active[i] / ENCODE_SCALE + 0.5).clamp(0.0, 1.0);
            self.pixels[i] = (h * 255.0) as u8;
        }

        std::mem::swap(&mut self.buf_active, &mut self.buf_scratch);
    }
}
