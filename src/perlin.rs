// Faithful port of PERLINNOISE + PERLINNOISEEFFECT from reference-2.
// SmoothedNoise, InterpolatedNoise, GetNoise all match the original algorithms,
// including the "total += total + ..." accumulation in GetNoise.

pub const W: usize = 128;
pub const H: usize = 128;

const PERSISTENCE: f32 = 0.25;
const OCTAVES: f32 = 4.0;

// Hash-based pseudorandom float in [-1, 1] — classic Perlin noise integer hash.
fn hash1(n: u32) -> f32 {
    let n = n.wrapping_shl(13) ^ n;
    let v = n
        .wrapping_mul(n.wrapping_mul(n).wrapping_mul(15731).wrapping_add(789221))
        .wrapping_add(1_376_312_589)
        & 0x7fff_ffff;
    1.0 - v as f32 / 1_073_741_824.0
}

fn hash2(x: u32, y: u32) -> f32 {
    hash1(x.wrapping_add(y.wrapping_mul(57)))
}

// SmoothedNoise(x, y): corners×0.0625 + sides×0.125 + center×0.25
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

fn cos_interp(a: f32, b: f32, t: f32) -> f32 {
    let f = (1.0 - (t * std::f32::consts::PI).cos()) * 0.5;
    a * (1.0 - f) + b * f
}

// InterpolatedNoise(x, y): bilinear cosine, maps result to [0, 1].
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

// GetNoise: accumulates octaves with the original "total += total + ..." expression.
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

pub struct PerlinNoise {
    pub pixels: Vec<u8>, // Rgba8Unorm, 4 bytes/pixel
    seed: f32,
}

impl PerlinNoise {
    pub fn new() -> Self {
        Self {
            pixels: vec![0u8; W * H * 4],
            seed: 0.0,
        }
    }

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
