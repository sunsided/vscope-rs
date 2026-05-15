pub const W: usize = 64;
pub const H: usize = 64;

pub struct Fire {
    heat: Vec<u8>,
    pub rgba: Vec<u8>,
    rng: u32,
}

impl Fire {
    pub fn new() -> Self {
        Self {
            heat: vec![0u8; W * H],
            rgba: vec![0u8; W * H * 4],
            rng: 0xdead_beef,
        }
    }

    fn rand(&mut self) -> u8 {
        self.rng = self.rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.rng >> 24) as u8
    }

    pub fn update(&mut self) {
        // Sparse ignition: ~25% of bottom pixels go cold each frame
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
        // DOOM-style propagation: each pixel takes heat from ONE pixel below
        // with random horizontal drift, then applies random decay.
        // Dark gaps at the base wander upward giving organic flame shape.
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
        // Map heat to RGBA
        for i in 0..W * H {
            let (r, g, b, a) = palette(self.heat[i]);
            self.rgba[i * 4] = r;
            self.rgba[i * 4 + 1] = g;
            self.rgba[i * 4 + 2] = b;
            self.rgba[i * 4 + 3] = a;
        }
    }
}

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
