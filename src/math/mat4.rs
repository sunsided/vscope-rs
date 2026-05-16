#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    /// Column-major: cols[c][r] = column c, row r.
    pub cols: [[f32; 4]; 4],
}
