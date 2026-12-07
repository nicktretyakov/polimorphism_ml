use std::process::Command;

// Запекаем версию компилятора в бинарник — её отдаёт /api/health
fn main() {
    let v = Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "rustc (unknown)".to_string());
    println!("cargo:rustc-env=ML_RUSTC_VERSION={v}");
    println!("cargo:rerun-if-changed=build.rs");
}
