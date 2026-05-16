//! Fractal Perlin-noise texture generator - faithful port of PERLINNOISE and
//! PERLINNOISEEFFECT from the original 2002 V-Scope C++ engine.
//!
//! Produces a 128x128 RGBA8 cloud texture that scrolls over time. The
//! generation pipeline is: integer hash -> smoothed lattice noise ->
//! cosine-interpolated noise -> multi-octave fractal sum.
//!
//! The `total += total + ...` accumulation in [`get_noise`] is intentional -
//! it matches the original V-Scope implementation exactly.

/// Texture width in pixels.
pub const W: usize = 128;
/// Texture height in pixels.
pub const H: usize = 128;

/// Amplitude multiplier per octave - higher values produce rougher noise.
const PERSISTENCE: f32 = 0.25;
/// Number of fractal octaves summed in [`get_noise`].
const OCTAVES: f32 = 4.0;

/// Hash-based pseudorandom float in `[-1.0, 1.0]`.
///
/// Uses the classic Perlin integer hash from Numerical Recipes:
/// 1. Left-rotate by 13 and XOR back: `n = (n << 13) ^ n`
/// 2. Polynomial mix: `n * (n*n * 15731 + 789221) + 1376312589`
/// 3. Mask to 31 bits (drop sign) and scale by `1.0 / 2^30`, giving `v` in `[0, ~2)`
/// 4. Return `1.0 - v`, mapping to approximately `(-1, 1]`
fn hash1(n: u32) -> f32 {
    let n = n.wrapping_shl(13) ^ n;
    let v = n
        .wrapping_mul(n.wrapping_mul(n).wrapping_mul(15731).wrapping_add(789221))
        .wrapping_add(1_376_312_589)
        & 0x7fff_ffff;
    1.0 - v as f32 / 1_073_741_824.0
}

/// 2-D hash: combines x and y into a single hash value via `hash1(x + y*57)`.
///
/// The multiplier 57 (= 3 × 19, not prime) is taken directly from the original
/// V-Scope C++ engine to decorrelate the x and y axes while staying small
/// enough to avoid 32-bit overflow aliasing at typical noise coordinates.
fn hash2(x: u32, y: u32) -> f32 {
    hash1(x.wrapping_add(y.wrapping_mul(57)))
}

/// Weighted average of a 3x3 lattice neighbourhood (SmoothedNoise from the original V-Scope C++ engine).
///
/// Kernel weights:
/// - corners: 1/16 each (sum 4/16 = 0.25)
/// - edge midpoints: 1/8 each (sum 4/8 = 0.5)
/// - center: 1/4 (0.25)
///
/// Total weight = 1.0. This Gaussian-like blur reduces high-frequency
/// aliasing before cosine interpolation.
fn smoothed(x: u32, y: u32) -> f32 {
    let corners = (hash2(x.wrapping_sub(1), y.wrapping_sub(1))
        + hash2(x.wrapping_add(1), y.wrapping_sub(1))
        + hash2(x.wrapping_sub(1), y.wrapping_add(1))
        + hash2(x.wrapping_add(1), y.wrapping_add(1)))
        * 0.0625;
    let sides = (hash2(x.wrapping_sub(1), y)
        + hash2(x.wrapping_add(1), y)
        + hash2(x, y.wrapping_sub(1))
        + hash2(x, y.wrapping_add(1)))
        * 0.125;
    let center = hash2(x, y) * 0.25;
    corners + sides + center
}

/// Cosine (S-curve) interpolation between `a` and `b`.
///
/// Maps parameter `t` through `f = (1 - cos(t*PI)) / 2`, giving a smooth
/// S-curve that avoids the linear seams produced by straight lerp.
/// Equivalent to `smoothstep` but using a cosine rather than a cubic.
fn cos_interp(a: f32, b: f32, t: f32) -> f32 {
    let f = (1.0 - (t * std::f32::consts::PI).cos()) * 0.5;
    a * (1.0 - f) + b * f
}

/// Bilinear cosine-interpolated noise at continuous coordinate `(x, y)`
/// (InterpolatedNoise from the original V-Scope C++ engine).
///
/// Splits each axis into integer lattice index and fractional offset, samples
/// the four surrounding smoothed lattice values, and blends first along x then
/// along y using cosine interpolation. The `+ 1.0) * 0.5` remaps the output
/// from `[-1, 1]` to `[0, 1]`.
fn interp_noise(x: f32, y: f32) -> f32 {
    let ix = x as u32;
    let fx = x - ix as f32;
    let iy = y as u32;
    let fy = y - iy as f32;
    let v1 = smoothed(ix, iy);
    let v2 = smoothed(ix.wrapping_add(1), iy);
    let v3 = smoothed(ix, iy.wrapping_add(1));
    let v4 = smoothed(ix.wrapping_add(1), iy.wrapping_add(1));
    let i1 = cos_interp(v1, v2, fx);
    let i2 = cos_interp(v3, v4, fx);
    (cos_interp(i1, i2, fy) + 1.0) * 0.5
}

/// Multi-octave fractal noise sum (GetNoise from the original V-Scope C++ engine).
///
/// Iterates from octave `OCTAVES-1` down to 0. Each octave doubles the
/// spatial frequency and scales amplitude by `PERSISTENCE^i`.
///
/// The accumulation `total = total + total + interp_noise(...) * amp` is
/// a faithful copy of the original: it doubles the running total before
/// adding the new octave rather than using a conventional weighted sum.
/// This produces a non-standard distribution but matches the original V-Scope C++ engine exactly.
fn get_noise(x: f32, y: f32) -> f32 {
    let mut total = 0.0f32;
    let mut i = OCTAVES - 1.0;
    loop {
        let freq = 2.0f32.powf(i);
        let amp = PERSISTENCE.powf(i);
        total = total + total + interp_noise(x * freq, y * freq) * amp;
        i -= 1.0;
        if i < 0.0 {
            break;
        }
    }
    total
}

/// Fractal Perlin-noise cloud texture, updated every frame.
///
/// Owns the flat RGBA8 pixel buffer written to a GPU texture each tick.
pub struct PerlinNoise {
    /// Flat RGBA8 pixel buffer (`W * H * 4` bytes, `Rgba8Unorm` format).
    pub pixels: Vec<u8>,
    /// Accumulated time in seconds, drives the scrolling seed offsets.
    seed: f32,
}

impl PerlinNoise {
    /// Creates a zeroed [`PerlinNoise`] instance; call [`update`](PerlinNoise::update) each frame.
    pub fn new() -> Self {
        Self {
            pixels: vec![0u8; W * H * 4],
            seed: 0.0,
        }
    }

    /// Advances the simulation by `dt` seconds and regenerates the pixel buffer.
    ///
    /// Increments `seed` by `dt * 0.4`, derives two hash-based scroll offsets
    /// `sx` and `sy` from the seed (matching Process() in PerlinNoiseEffect.cpp),
    /// then evaluates [`get_noise`] at each pixel, scaled to `[0, 255]` and
    /// mapped to a blue-tinted RGBA value:
    /// - R = `b * 100 / 255` (dark blue tint)
    /// - G = `b * 160 / 255` (medium blue-green tint)
    /// - B = `b` (full brightness)
    /// - A = `b / 2` (subtle half-opacity overlay)
    pub fn update(&mut self, dt: f32) {
        self.seed += dt * 0.4;

        // Seed offsets: faithful to Process() in PerlinNoiseEffect.cpp.
        let sx = hash1((self.seed * 3.0) as u32);
        let raw_t = hash1((self.seed * self.seed) as u32);
        let t = if raw_t.abs() < 1e-6 { 1.0 } else { raw_t };
        let sy = (sx / t) + hash1((self.seed * 19.0) as u32);

        for y in 0..H {
            for x in 0..W {
                let v = get_noise(x as f32 + sx, y as f32 + sy);
                let b = (v * 255.0) as u8;
                let i = (y * W + x) * 4;
                // Blue-tinted cloud: color fixed, alpha driven by noise value.
                self.pixels[i] = (b as u32 * 100 / 255) as u8;
                self.pixels[i + 1] = (b as u32 * 160 / 255) as u8;
                self.pixels[i + 2] = b;
                self.pixels[i + 3] = b / 2; // subtle overlay
            }
        }
    }
}
