//! bare-worker lib root: pure modules are always compiled (they are what
//! the x86 hygiene gate builds and tests); the CUDA engine path lives in
//! the `bare-worker` binary and only builds under the `live` feature
//! (required-features on the [[bin]], rendered by configure.sh).

pub mod lsp1;
pub mod protocol;
pub mod wire;
