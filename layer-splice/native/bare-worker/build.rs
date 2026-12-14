// Links the frozen-ABI LSP1 C translation unit into the crate and into the
// ABI selftest binary. The static archive is built by the same Makefile the
// daemon-side workers use, so the frozen ABI has exactly one implementation.
use std::path::PathBuf;

fn native_dir() -> PathBuf {
    // crate root is native/bare-worker; the C sources live one level up.
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p
}

fn main() {
    let dir = native_dir();
    let status = std::process::Command::new("make")
        .arg("-C")
        .arg(&dir)
        .arg("liblsp1.a")
        .status()
        .expect("failed to run make for liblsp1.a (is a C compiler installed?)");
    assert!(status.success(), "make liblsp1.a failed");

    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=lsp1");
    // Cargo forwards rustc-link-lib only to the package's lib target; the
    // bins re-export the externs through libbare_worker, so the archive path
    // rides as a direct bin link argument — no -l parsing subtleties.
    println!(
        "cargo:rustc-link-arg-bins={}",
        dir.join("liblsp1.a").display()
    );
    // Rebuild when the frozen ABI moves.
    println!("cargo:rerun-if-changed={}", dir.join("lsp1.c").display());
    println!("cargo:rerun-if-changed={}", dir.join("lsp1.h").display());
    println!("cargo:rerun-if-changed={}", dir.join("Makefile").display());
}
