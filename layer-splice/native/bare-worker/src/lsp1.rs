//! Narrow `extern "C"` bindings over the frozen LSP1 ABI (native/lsp1.h).
//!
//! Contract rules this module enforces:
//! - opaque `lsp1_channel` pointers are never exposed outside [`Channel`];
//! - [`Channel`] closes on drop (RAII), and no borrowed SHM slice escapes an
//!   ack: [`Channel::consume`] copies into a caller buffer and acks in one
//!   step, so nothing holds a SHM view past the ack;
//! - every constant mirrors native/lsp1.h byte-for-byte.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

pub const LSP1_MAGIC: u32 = 0x4C53_5031;
pub const LSP1_ABI_VERSION: u32 = 1;
pub const LSP1_HEADER_SIZE: u32 = 4096;

pub const LSP1_DTYPE_FP16: u32 = 1;
pub const LSP1_DTYPE_BF16: u32 = 2;
pub const LSP1_DTYPE_FP32: u32 = 3;
pub const LSP1_DTYPE_U32: u32 = 4;

pub const LSP1_END_OF_SESSION: u32 = 1;
pub const LSP1_SEND_LOGITS: u32 = 2;
pub const LSP1_EXPORT_KV: u32 = 4;
pub const LSP1_VERIFY: u32 = 8;
pub const LSP1_COMMIT: u32 = 16;
pub const LSP1_DRAFT: u32 = 32;
pub const LSP1_NEXT_COMPANION: u32 = 64;
pub const LSP1_RESET: u32 = 128;
pub const LSP1_WANT_PIECES: u32 = 256;
pub const LSP1_HAS_PIECES: u32 = 512;
pub const LSP1_DRAFT_PENALTY: u32 = 1024;
pub const LSP1_PENALTY_APPLIED: u32 = 2048;
pub const LSP1_WANT_EXPERTS: u32 = 4096;
pub const LSP1_HAS_EXPERTS: u32 = 8192;
pub const LSP1_EXPERT_PLAN: u32 = 16384;
pub const LSP1_DRAFT_PAIR: u32 = 32768;
pub const LSP1_ROOT_SNAP: u32 = 0x2_0000;
pub const LSP1_ROOT_RESTORE: u32 = 0x4_0000;
pub const LSP1_ROOT_DROP: u32 = 0x8_0000;
pub const LSP1_VERIFY_PREFIX: u32 = 0x2000_0000;
pub const LSP1_VERIFY_STABLE: u32 = 0x4000_0000;
pub const LSP1_DRAFT_ADAPTIVE: u32 = 0x8000_0000;
pub const LSP1_PIECE_BYTES: u32 = 64;
pub const LSP1_EOG_SHIFT: u32 = 16;
pub const LSP1_PATH_MAX: usize = 256;

#[repr(C)]
struct lsp1_channel {
    _private: [u8; 0],
}

extern "C" {
    fn lsp1_channel_create(
        path: *const c_char,
        name: *const c_char,
        capacity: u64,
        dtype: u32,
        ndim: u32,
    ) -> *mut lsp1_channel;
    fn lsp1_channel_open(
        path: *const c_char,
        skip_existing: bool,
        timeout_s: f64,
    ) -> *mut lsp1_channel;
    fn lsp1_channel_close(ch: *mut lsp1_channel);
    fn lsp1_channel_capacity(ch: *const lsp1_channel) -> u64;
    fn lsp1_channel_dtype(ch: *const lsp1_channel) -> u32;
    fn lsp1_channel_dtype_size(ch: *const lsp1_channel) -> usize;
    fn lsp1_produce(
        ch: *mut lsp1_channel,
        payload: *const c_void,
        nbytes: u64,
        shape: *const u32,
        flags: u32,
        end: bool,
    ) -> u32;
    fn lsp1_wait(ch: *mut lsp1_channel, timeout_s: f64) -> c_int;
    fn lsp1_consume(
        ch: *mut lsp1_channel,
        dst: *mut c_void,
        dst_cap: u64,
        shape: *mut u32,
        flags: *mut u32,
        timeout_s: f64,
    ) -> c_int;
    fn lsp1_ack(ch: *mut lsp1_channel);
    fn lsp1_session_dir(buf: *mut c_char, session_id: *const c_char) -> *mut c_char;
    fn lsp1_channel_path(
        buf: *mut c_char,
        session_id: *const c_char,
        name: *const c_char,
    ) -> *mut c_char;
}

/// First emitted EOG slot (one-based) packed into reply flags, bits 16..31.
/// Clears the slot region first: the upper halfword is responder-owned, so
/// stale request-side EOG bits never survive a pack.
pub fn pack_eog(flags: u32, slot_one_based: u32) -> u32 {
    debug_assert!(slot_one_based > 0 && slot_one_based <= 0x7fff);
    (flags & !(0x7fff << LSP1_EOG_SHIFT)) | (slot_one_based << LSP1_EOG_SHIFT)
}

/// First EOG slot carried by `flags`, one-based (0 = absent).
pub fn unpack_eog(flags: u32) -> u32 {
    (flags >> LSP1_EOG_SHIFT) & 0x7fff
}

/// RAII handle over one opened channel. The ABI contract is one reader and
/// one writer per channel, so this type is deliberately neither `Send` nor
/// `Sync`.
pub struct Channel {
    ptr: *mut lsp1_channel,
}

/// Metadata of one consumed record.
pub struct Record {
    pub shape: [u32; 3],
    pub flags: u32,
}

impl Record {
    pub fn is_end_of_session(&self) -> bool {
        self.flags & LSP1_END_OF_SESSION != 0
    }
}

/// Session directory (mirrors lsp1_session_dir). A free function: the
/// session is not tied to one channel handle.
pub fn session_dir(session_id: &str) -> PathBuf {
    let mut buf = [0 as c_char; LSP1_PATH_MAX];
    let s = cstring(session_id);
    unsafe {
        let ret = lsp1_session_dir(buf.as_mut_ptr(), s.as_ptr());
        debug_assert_eq!(ret, buf.as_mut_ptr());
    }
    PathBuf::from(
        unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned(),
    )
}

impl Channel {
    /// Producer side: truncates/creates the channel file.
    pub fn create(path: &Path, name: &str, capacity: u64, dtype: u32, ndim: u32) -> Option<Self> {
        let p = cstr_path(path);
        let n = cstring(name);
        let ptr = unsafe { lsp1_channel_create(p.as_ptr(), n.as_ptr(), capacity, dtype, ndim) };
        Some(Self {
            ptr: unsafe { NonNull::new(ptr)?.as_mut() },
        })
    }

    /// Consumer side: waits up to `timeout_s` for the channel file.
    pub fn open(path: &Path, skip_existing: bool, timeout_s: f64) -> Option<Self> {
        let p = cstr_path(path);
        let ptr = unsafe { lsp1_channel_open(p.as_ptr(), skip_existing, timeout_s) };
        Some(Self {
            ptr: unsafe { NonNull::new(ptr)?.as_mut() },
        })
    }

    /// Session-relative channel path (mirrors lsp1_channel_path).
    pub fn channel_path(session_id: &str, name: &str) -> PathBuf {
        let mut buf = [0 as c_char; LSP1_PATH_MAX];
        let s = cstring(session_id);
        let n = cstring(name);
        unsafe {
            let ret = lsp1_channel_path(buf.as_mut_ptr(), s.as_ptr(), n.as_ptr());
            debug_assert_eq!(ret, buf.as_mut_ptr());
        }
        PathBuf::from(
            unsafe { CStr::from_ptr(buf.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
        )
    }

    pub fn capacity(&self) -> u64 {
        unsafe { lsp1_channel_capacity(self.ptr) }
    }

    pub fn dtype(&self) -> u32 {
        unsafe { lsp1_channel_dtype(self.ptr) }
    }

    pub fn dtype_size(&self) -> usize {
        unsafe { lsp1_channel_dtype_size(self.ptr) }
    }

    /// Publish one payload; blocks on single-slot backpressure until the
    /// consumer acked the previous record.
    pub fn produce(&self, payload: &[u8], shape: [u32; 3], flags: u32, end: bool) -> u32 {
        assert!(
            payload.len() as u64 <= self.capacity(),
            "payload {} exceeds channel capacity {}",
            payload.len(),
            self.capacity()
        );
        unsafe {
            lsp1_produce(
                self.ptr,
                payload.as_ptr().cast(),
                payload.len() as u64,
                shape.as_ptr(),
                flags,
                end,
            )
        }
    }

    /// Wait for the next record: 1 ready, 0 timeout, -1 error.
    pub fn wait(&self, timeout_s: f64) -> i32 {
        unsafe { lsp1_wait(self.ptr, timeout_s) }
    }

    /// Copy the current record into `dst` and ack in one step. The borrowed
    /// SHM view never survives this call. Returns record metadata, or None
    /// on timeout/error.
    pub fn consume(&self, dst: &mut [u8], timeout_s: f64) -> Option<Record> {
        let mut shape = [0u32; 3];
        let mut flags = 0u32;
        let rc = unsafe {
            lsp1_consume(
                self.ptr,
                dst.as_mut_ptr().cast(),
                dst.len() as u64,
                shape.as_mut_ptr(),
                &mut flags,
                timeout_s,
            )
        };
        if rc == 1 {
            Some(Record { shape, flags })
        } else {
            None
        }
    }

    /// Release the current slot (after a `wait` + zero-copy `peek` read).
    pub fn ack(&self) {
        unsafe { lsp1_ack(self.ptr) }
    }
}

impl Drop for Channel {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { lsp1_channel_close(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

fn cstring(s: &str) -> CString {
    CString::new(s.as_bytes()).expect("interior NUL in channel string")
}

fn cstr_path(path: &Path) -> CString {
    cstring(path.to_str().expect("non-utf8 channel path"))
}
