pub const W: usize = 128;
pub const H: usize = 128;

const DAMPING: f32 = 1.0 / 1.05;
const ENCODE_SCALE: f32 = 400.0;

pub struct Water {
    buf_active: Vec<f32>,
    buf_scratch: Vec<f32>,
    pub pixels: Vec<u8>, // R8Unorm: 128 = neutral height
    rng: u32,
    drop_timer: f32,
}

impl Water {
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

    fn rand(&mut self) -> u32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng
    }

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

    pub fn update(&mut self, dt: f32) {
        // Auto-drop rain
        self.drop_timer -= dt;
        if self.drop_timer <= 0.0 {
            let cx = self.rand() as usize % W;
            let cy = self.rand() as usize % H;
            let r = 3 + self.rand() as usize % 9;
            let s = 10.0 + (self.rand() % 160) as f32 * 0.1;
            self.add_drop(cx, cy, r, s);
            self.drop_timer = 0.25 + (self.rand() % 60) as f32 * 0.005;
        }

        // Wave equation (faithful port of WATEREFFECT::ProcessWater, Method 2):
        // active[y,x] = (scratch_4neighbors * 0.5 - active[y,x]) * damping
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

        // Encode height to R8Unorm (0.5 = neutral)
        for i in 0..W * H {
            let h = (self.buf_active[i] / ENCODE_SCALE + 0.5).clamp(0.0, 1.0);
            self.pixels[i] = (h * 255.0) as u8;
        }

        std::mem::swap(&mut self.buf_active, &mut self.buf_scratch);
    }
}
