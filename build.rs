use std::fs;
use std::path::Path;

fn main() {
    let path = Path::new("build_number.txt");
    let n: u32 = fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
        + 1;
    fs::write(path, n.to_string()).unwrap();
    println!("cargo:rustc-env=BUILD_NUMBER={n}");
    println!("cargo:rerun-if-changed=build_number.txt");
}
