//! DOOM-style 2-D fire simulation.
//!
//! Simulates a 64x64 heat map that propagates upward with random horizontal
//! drift and decay - the same algorithm popularised by Fabien Sanglard's
//! writeup of the original DOOM fire effect. Each cell stores a heat value
//! 0-255; a palette function maps that to RGBA for GPU texture upload.

/// Width of the fire grid in pixels.
pub const W: usize = 64;

/// Height of the fire grid in pixels.
pub const H: usize = 64;

/// Fire simulation state.
///
/// Call `update()` each frame to advance the simulation, then upload
/// `rgba` to a `wgpu::Texture` as `Rgba8Unorm` (64x64).
pub struct Fire {
    /// Heat buffer - one `u8` per pixel, row-major (`index = y * W + x`).
    /// `0` = cold/transparent, `255` = white-hot.
    heat: Vec<u8>,
    /// RGBA pixel output - 4 bytes per pixel, row-major.
    /// Updated by `update()` from `heat` via the colour palette.
    pub rgba: Vec<u8>,
    /// LCG PRNG state. Seeded to `0xDEAD_BEEF` on construction (arbitrary non-zero value).
    rng: u32,
}

impl Fire {
    /// Create a new fire simulation with a cold grid and the default LCG seed.
    pub fn new() -> Self {
        Self {
            heat: vec![0u8; W * H],
            rgba: vec![0u8; W * H * 4],
            rng: 0xdead_beef,
        }
    }

    /// Advance the LCG (linear congruential generator) by one step and return a pseudo-random byte.
    ///
    /// Uses the Numerical Recipes constants:
    /// ```text
    /// state = state * 1_664_525 + 1_013_904_223  (mod 2^32)
    /// ```
    /// Returns the top 8 bits of the new state, giving a uniform distribution
    /// over 0-255. The constants 1_664_525 and 1_013_904_223 are chosen for
    /// good spectral properties with a 2^32 period.
    fn rand(&mut self) -> u8 {
        self.rng = self.rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.rng >> 24) as u8
    }

    /// Advance the simulation by one frame.
    ///
    /// Three phases, in order:
    ///
    /// **1. Ignition (bottom two rows):**
    /// Each column is independently re-ignited each frame. A random byte `r` is drawn;
    /// if `r < 64` (25% chance) the cell goes cold (`0`), otherwise it is set to
    /// `190 + (r & 60)` (values 190-250). This sparse ignition is what produces the
    /// dark gaps that wander upward as organic flame shape.
    ///
    /// **2. Heat propagation (all rows above the bottom):**
    /// Each pixel at `(x, y)` draws heat from one source pixel one row below:
    /// `(x + drift, y + 1)` where `drift` is -1, 0, 0, or 1 (random, biased toward 0).
    /// A decay of 2-9 (random) is subtracted, saturating at zero. Heat rises and
    /// dissipates; lateral drift gives organic flame movement.
    ///
    /// **3. Palette mapping:**
    /// Each heat value is mapped to RGBA via `palette()` and stored in `self.rgba`.
    pub fn update(&mut self) {
        for x in 0..W {
            let r = self.rand();
            let v = if r < 64 {
                0
            } else {
                190u8.saturating_add(r & 60)
            };
            self.heat[(H - 1) * W + x] = v;
            self.heat[(H - 2) * W + x] = v;
        }
        for y in 0..H - 1 {
            for x in 0..W {
                let r = self.rand() as u32;
                let drift: i32 = match r & 3 {
                    1 => -1,
                    2 => 1,
                    _ => 0,
                };
                let src_x = (x as i32 + drift).clamp(0, W as i32 - 1) as usize;
                let src = self.heat[(y + 1) * W + src_x] as u32;
                let decay = ((r >> 2) & 7) + 2; // 2–9
                self.heat[y * W + x] = src.saturating_sub(decay) as u8;
            }
        }
        for i in 0..W * H {
            let (r, g, b, a) = palette(self.heat[i]);
            self.rgba[i * 4] = r;
            self.rgba[i * 4 + 1] = g;
            self.rgba[i * 4 + 2] = b;
            self.rgba[i * 4 + 3] = a;
        }
    }
}

/// Map a heat value 0-255 to an RGBA colour.
///
/// Three linear colour ramp segments:
/// ```text
/// 0-95:    black -> red     (r = t*255/96,       g = 0,           b = 0)
/// 96-159:  red   -> yellow  (r = 255,             g = (t-96)*255/64, b = 0)
/// 160-219: yellow -> white  (r = 255,             g = 255,         b = (t-160)*255/60)
/// 220-255: white            (r = 255,             g = 255,         b = 255)
/// ```
/// Alpha fades in over the first 20 heat values to soften the base:
/// `a = min(t * 255 / 20, 255)`. At `t >= 20` alpha is fully opaque.
fn palette(t: u8) -> (u8, u8, u8, u8) {
    let t = t as u32;
    let (r, g, b) = if t < 96 {
        ((t * 255 / 96) as u8, 0u8, 0u8)
    } else if t < 160 {
        let f = ((t - 96) * 255 / 64) as u8;
        (255, f, 0)
    } else if t < 220 {
        let f = ((t - 160) * 255 / 60) as u8;
        (255, 255, f)
    } else {
        (255, 255, 255)
    };
    let a = if t < 20 { (t * 255 / 20) as u8 } else { 255 };
    (r, g, b, a)
}
