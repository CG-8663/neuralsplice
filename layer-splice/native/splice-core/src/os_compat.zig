// os_compat.zig — Cross-platform OS primitives for splice-core (Linux, macOS, Windows).
//
// Centralizes clocks, high-resolution sleep, PID/temp-dir/env, file I/O,
// shared-memory file mapping, and cross-process LSP1 wait/wake so callers stay
// free of raw POSIX or Win32 syscalls.
//
// Windows LSP1 mailbox synchronization uses Win32 Named Auto-Reset Events
// (`Local\lsp1-<hash16>-w` / `Local\lsp1-<hash16>-r`) gated by Dekker `.seq_cst`
// parked-waiter counters at ABI.md header offsets 48 (`w_waiters`) and 52
// (`r_waiters`), preserving the 150 us zero-syscall userspace atomic spin.
// NEVER uses WaitOnAddress/WakeByAddressSingle (strictly intra-process).
const std = @import("std");
const builtin = @import("builtin");

pub const is_windows = builtin.os.tag == .windows;
pub const is_macos = builtin.os.tag == .macos;
pub const is_linux = builtin.os.tag == .linux;

// ---------------------------------------------------------------------------
// Win32 kernel32 bindings (compiled only when target OS is Windows)
// ---------------------------------------------------------------------------
pub const w32 = struct {
    pub const BOOL = c_int;
    pub const DWORD = u32;
    pub const HANDLE = ?*anyopaque;
    pub const LARGE_INTEGER = i64;
    pub const FILETIME = extern struct { dwLowDateTime: DWORD, dwHighDateTime: DWORD };

    pub const INVALID_HANDLE_VALUE: HANDLE = @ptrFromInt(~@as(usize, 0));
    pub const INVALID_FILE_ATTRIBUTES: DWORD = 0xFFFFFFFF;

    pub const GENERIC_READ: DWORD = 0x80000000;
    pub const GENERIC_WRITE: DWORD = 0x40000000;
    pub const FILE_APPEND_DATA: DWORD = 0x0004;

    pub const FILE_SHARE_READ: DWORD = 0x0001;
    pub const FILE_SHARE_WRITE: DWORD = 0x0002;
    pub const FILE_SHARE_DELETE: DWORD = 0x0004;
    pub const FILE_SHARE_ALL: DWORD = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

    pub const CREATE_NEW: DWORD = 1;
    pub const CREATE_ALWAYS: DWORD = 2;
    pub const OPEN_EXISTING: DWORD = 3;
    pub const OPEN_ALWAYS: DWORD = 4;

    pub const FILE_ATTRIBUTE_NORMAL: DWORD = 0x80;
    pub const FILE_BEGIN: DWORD = 0;

    pub const PAGE_READWRITE: DWORD = 0x04;
    pub const FILE_MAP_ALL_ACCESS: DWORD = 0xF001F;

    pub const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: DWORD = 0x00000002;
    pub const SYNCHRONIZE: DWORD = 0x00100000;
    pub const TIMER_MODIFY_STATE: DWORD = 0x0002;

    pub const INFINITE: DWORD = 0xFFFFFFFF;
    pub const WAIT_OBJECT_0: DWORD = 0x00000000;

    pub const STD_OUTPUT_HANDLE: DWORD = @bitCast(@as(i32, -11));

    pub const ERROR_FILE_NOT_FOUND: DWORD = 2;
    pub const ERROR_PATH_NOT_FOUND: DWORD = 3;
    pub const ERROR_SHARING_VIOLATION: DWORD = 32;
    pub const ERROR_FILE_EXISTS: DWORD = 80;
    pub const ERROR_ALREADY_EXISTS: DWORD = 183;

    pub const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: DWORD = 0x00002000;
    pub const JobObjectExtendedLimitInformation: DWORD = 9;
    pub const PROCESS_TERMINATE: DWORD = 0x0001;
    pub const PROCESS_SET_QUOTA: DWORD = 0x0100;
    pub const PROCESS_QUERY_INFORMATION: DWORD = 0x0400;

    pub extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn GetLastError() callconv(.winapi) DWORD;
    pub extern "kernel32" fn GetCurrentProcessId() callconv(.winapi) DWORD;
    pub extern "kernel32" fn QueryPerformanceCounter(lpPerformanceCount: *LARGE_INTEGER) callconv(.winapi) BOOL;
    pub extern "kernel32" fn QueryPerformanceFrequency(lpFrequency: *LARGE_INTEGER) callconv(.winapi) BOOL;
    pub extern "kernel32" fn GetSystemTimeAsFileTime(lpSystemTimeAsFileTime: *FILETIME) callconv(.winapi) void;
    pub extern "kernel32" fn Sleep(dwMilliseconds: DWORD) callconv(.winapi) void;
    pub extern "kernel32" fn GetStdHandle(nStdHandle: DWORD) callconv(.winapi) HANDLE;

    pub extern "kernel32" fn CreateWaitableTimerExW(
        lpTimerAttributes: ?*anyopaque,
        lpTimerName: ?[*:0]const u16,
        dwFlags: DWORD,
        dwDesiredAccess: DWORD,
    ) callconv(.winapi) HANDLE;

    pub extern "kernel32" fn SetWaitableTimer(
        hTimer: HANDLE,
        lpDueTime: *const LARGE_INTEGER,
        lPeriod: i32,
        pfnCompletionRoutine: ?*anyopaque,
        lpArgToCompletionRoutine: ?*anyopaque,
        fResume: BOOL,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn CreateEventW(
        lpEventAttributes: ?*anyopaque,
        bManualReset: BOOL,
        bInitialState: BOOL,
        lpName: ?[*:0]const u16,
    ) callconv(.winapi) HANDLE;

    pub extern "kernel32" fn SetEvent(hEvent: HANDLE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn WaitForSingleObject(hHandle: HANDLE, dwMilliseconds: DWORD) callconv(.winapi) DWORD;

    pub extern "kernel32" fn CreateFileW(
        lpFileName: [*:0]const u16,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?*anyopaque,
    ) callconv(.winapi) HANDLE;

    pub extern "kernel32" fn ReadFile(
        hFile: HANDLE,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: DWORD,
        lpNumberOfBytesRead: ?*DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn WriteFile(
        hFile: HANDLE,
        lpBuffer: [*]const u8,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: ?*DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn FlushFileBuffers(hFile: HANDLE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *LARGE_INTEGER) callconv(.winapi) BOOL;
    pub extern "kernel32" fn SetFilePointerEx(
        hFile: HANDLE,
        liDistanceToMove: LARGE_INTEGER,
        lpNewFilePointer: ?*LARGE_INTEGER,
        dwMoveMethod: DWORD,
    ) callconv(.winapi) BOOL;
    pub extern "kernel32" fn SetEndOfFile(hFile: HANDLE) callconv(.winapi) BOOL;

    pub extern "kernel32" fn CreateFileMappingW(
        hFile: HANDLE,
        lpFileMappingAttributes: ?*anyopaque,
        flProtect: DWORD,
        dwMaximumSizeHigh: DWORD,
        dwMaximumSizeLow: DWORD,
        lpName: ?[*:0]const u16,
    ) callconv(.winapi) HANDLE;

    pub extern "kernel32" fn MapViewOfFile(
        hFileMappingObject: HANDLE,
        dwDesiredAccess: DWORD,
        dwFileOffsetHigh: DWORD,
        dwFileOffsetLow: DWORD,
        dwNumberOfBytesToMap: usize,
    ) callconv(.winapi) ?*anyopaque;

    pub extern "kernel32" fn UnmapViewOfFile(lpBaseAddress: ?*const anyopaque) callconv(.winapi) BOOL;

    pub extern "kernel32" fn CreateDirectoryW(lpPathName: [*:0]const u16, lpSecurityAttributes: ?*anyopaque) callconv(.winapi) BOOL;
    pub extern "kernel32" fn DeleteFileW(lpFileName: [*:0]const u16) callconv(.winapi) BOOL;
    pub extern "kernel32" fn RemoveDirectoryW(lpPathName: [*:0]const u16) callconv(.winapi) BOOL;
    pub extern "kernel32" fn GetFileAttributesW(lpFileName: [*:0]const u16) callconv(.winapi) DWORD;
    pub extern "kernel32" fn GetTempPathW(nBufferLength: DWORD, lpBuffer: [*]u16) callconv(.winapi) DWORD;
    pub extern "kernel32" fn GetFullPathNameW(
        lpFileName: [*:0]const u16,
        nBufferLength: DWORD,
        lpBuffer: [*]u16,
        lpFilePart: ?*?[*:0]u16,
    ) callconv(.winapi) DWORD;
    pub extern "kernel32" fn GetEnvironmentVariableW(
        lpName: [*:0]const u16,
        lpBuffer: [*]u16,
        nSize: DWORD,
    ) callconv(.winapi) DWORD;
    pub extern "kernel32" fn SetEnvironmentVariableW(
        lpName: [*:0]const u16,
        lpValue: ?[*:0]const u16,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn CreateJobObjectW(
        lpJobAttributes: ?*anyopaque,
        lpName: ?[*:0]const u16,
    ) callconv(.winapi) HANDLE;

    pub extern "kernel32" fn SetInformationJobObject(
        hJob: HANDLE,
        JobObjectInformationClass: DWORD,
        lpJobObjectInformation: ?*const anyopaque,
        cbJobObjectInformationLength: DWORD,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn AssignProcessToJobObject(hJob: HANDLE, hProcess: HANDLE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn TerminateJobObject(hJob: HANDLE, uExitCode: DWORD) callconv(.winapi) BOOL;

    pub extern "kernel32" fn OpenProcess(
        dwDesiredAccess: DWORD,
        bInheritHandle: BOOL,
        dwProcessId: DWORD,
    ) callconv(.winapi) HANDLE;

    pub extern "kernel32" fn TerminateProcess(hProcess: HANDLE, uExitCode: DWORD) callconv(.winapi) BOOL;

    pub extern "kernel32" fn ReadProcessMemory(
        hProcess: HANDLE,
        lpBaseAddress: ?*const anyopaque,
        lpBuffer: ?*anyopaque,
        nSize: usize,
        lpNumberOfBytesRead: ?*usize,
    ) callconv(.winapi) BOOL;

    pub const PROCESS_VM_READ: DWORD = 0x0010;
    pub const TH32CS_SNAPPROCESS: DWORD = 0x00000002;
    pub const MAX_PATH: usize = 260;

    pub const PROCESSENTRY32W = extern struct {
        dwSize: DWORD,
        cntUsage: DWORD,
        th32ProcessID: DWORD,
        th32DefaultHeapID: usize, // ULONG_PTR
        th32ModuleID: DWORD,
        cntThreads: DWORD,
        th32ParentProcessID: DWORD,
        pcPriClassBase: i32, // LONG
        dwFlags: DWORD,
        szExeFile: [MAX_PATH]u16,
    };

    pub extern "kernel32" fn CreateToolhelp32Snapshot(
        dwFlags: DWORD,
        th32ProcessID: DWORD,
    ) callconv(.winapi) HANDLE;
    pub extern "kernel32" fn Process32FirstW(hSnapshot: HANDLE, lppe: *PROCESSENTRY32W) callconv(.winapi) BOOL;
    pub extern "kernel32" fn Process32NextW(hSnapshot: HANDLE, lppe: *PROCESSENTRY32W) callconv(.winapi) BOOL;

    pub extern "kernel32" fn SetConsoleCtrlHandler(
        HandlerRoutine: ?*const fn (dwCtrlType: DWORD) callconv(.winapi) BOOL,
        Add: BOOL,
    ) callconv(.winapi) BOOL;
};

// ntdll (compiled only when target OS is Windows): process cmdline lives in
// the target's PEB, which Toolhelp snapshots do not carry.
pub const ntdll = struct {
    pub const UNICODE_STRING = extern struct {
        Length: u16,
        MaximumLength: u16,
        Buffer: ?[*]u16,
    };

    pub const PROCESS_BASIC_INFORMATION = extern struct {
        ExitStatus: i32, // NTSTATUS
        PebBaseAddress: ?*anyopaque,
        AffinityMask: usize, // KAFFINITY
        BasePriority: i32, // KPRIORITY (LONG)
        UniqueProcessId: usize, // ULONG_PTR
        InheritedFromUniqueProcessId: usize, // ULONG_PTR
    };

    /// x86_64 PEB offsets: ProcessParameters at 0x20, and inside
    /// RTL_USER_PROCESS_PARAMETERS the CommandLine UNICODE_STRING at 0x70.
    /// A WOW64 process queried from an x86_64 caller still exposes the x64
    /// PEB, so the same offsets read its real command line.
    pub const PEB_PROCESS_PARAMETERS: usize = 0x20;
    pub const PARAMS_COMMAND_LINE: usize = 0x70;

    pub extern "ntdll" fn NtQueryInformationProcess(
        ProcessHandle: w32.HANDLE,
        ProcessInformationClass: u32, // ProcessBasicInformation = 0
        ProcessInformation: ?*anyopaque,
        ProcessInformationLength: u32,
        ReturnLength: ?*u32,
    ) callconv(.winapi) i32; // NTSTATUS
};

/// Read another process's command line through its PEB — the same field the
/// Win32_Process CIM class exposes, without spawning a shell. wbuf/out are
/// caller scratch (wbuf holds the UTF-16 read). Returns null on any access
/// failure: an exited or protected process is skipped, never killed.
pub fn processCmdline(pid: u32, wbuf: []u16, out: []u8) ?[]u8 {
    if (!is_windows) return null;
    const h = w32.OpenProcess(w32.PROCESS_QUERY_INFORMATION | w32.PROCESS_VM_READ, 0, pid);
    if (h == null) return null;
    defer _ = w32.CloseHandle(h);
    var pbi: ntdll.PROCESS_BASIC_INFORMATION = std.mem.zeroes(ntdll.PROCESS_BASIC_INFORMATION);
    if (ntdll.NtQueryInformationProcess(h, 0, &pbi, @sizeOf(ntdll.PROCESS_BASIC_INFORMATION), null) != 0) return null;
    const peb = pbi.PebBaseAddress orelse return null;
    var params: usize = 0;
    const peb_params: *const anyopaque = @ptrFromInt(@intFromPtr(peb) + ntdll.PEB_PROCESS_PARAMETERS);
    if (w32.ReadProcessMemory(h, peb_params, &params, @sizeOf(usize), null) == 0 or params == 0) return null;
    var us: ntdll.UNICODE_STRING = std.mem.zeroes(ntdll.UNICODE_STRING);
    const params_cmdline: *const anyopaque = @ptrFromInt(params + ntdll.PARAMS_COMMAND_LINE);
    if (w32.ReadProcessMemory(h, params_cmdline, &us, @sizeOf(ntdll.UNICODE_STRING), null) == 0) return null;
    const src = us.Buffer orelse return null;
    const n = @min(@as(usize, us.Length) / 2, wbuf.len);
    if (n == 0) return null;
    const remote: *const anyopaque = @ptrFromInt(@intFromPtr(src));
    if (w32.ReadProcessMemory(h, remote, wbuf.ptr, n * 2, null) == 0) return null;
    return utf16ToUtf8Buf(out, wbuf[0..n]) catch null;
}

// macOS futex equivalent: shared-page ulock (see lsp1.c notes — the private
// opcode cannot cross processes). Extern libSystem symbols, no SDK needed.
extern "c" fn __ulock_wait(op: u32, addr: ?*anyopaque, value: u64, timeout_us: u32) c_int;
extern "c" fn __ulock_wake(op: u32, addr: ?*anyopaque, wake_value: u64) c_int;
const UL_WAIT_SHARED: u32 = 3; // UL_COMPARE_AND_WAIT_SHARED
const UL_WAKE_ALL: u32 = 0x00000100; // ULF_WAKE_ALL

pub fn utf8ToUtf16Buf(out: []u16, s: []const u8) error{ InvalidUtf8, NameTooLong }![:0]u16 {
    const need = std.unicode.calcUtf16LeLen(s) catch return error.InvalidUtf8;
    if (out.len == 0 or need >= out.len) return error.NameTooLong;
    const len = std.unicode.utf8ToUtf16Le(out[0..need], s) catch return error.InvalidUtf8;
    out[len] = 0;
    return out[0..len :0];
}

pub fn utf16ToUtf8Buf(out: []u8, src: []const u16) error{ InvalidUtf16, NameTooLong }![]u8 {
    var it = std.unicode.Utf16LeIterator.init(src);
    var need: usize = 0;
    while (it.nextCodepoint() catch return error.InvalidUtf16) |cp| {
        const seq_len = std.unicode.utf8CodepointSequenceLength(cp) catch return error.InvalidUtf16;
        if (need + seq_len > out.len) return error.NameTooLong;
        need += seq_len;
    }
    const len = std.unicode.utf16LeToUtf8(out[0..need], src) catch return error.InvalidUtf16;
    return out[0..len];
}

// ---------------------------------------------------------------------------
// Clocks (cached QueryPerformanceFrequency on Windows)
// ---------------------------------------------------------------------------
var qpc_freq_cached: std.atomic.Value(i64) = .init(0);

fn qpcFreq() i128 {
    var f = qpc_freq_cached.load(.acquire);
    if (f <= 0) {
        var raw: w32.LARGE_INTEGER = 0;
        _ = w32.QueryPerformanceFrequency(&raw);
        f = if (raw > 0) raw else 1;
        qpc_freq_cached.store(f, .release);
    }
    return @intCast(f);
}

pub fn nowNs() i128 {
    if (is_windows) {
        var qpc: w32.LARGE_INTEGER = 0;
        _ = w32.QueryPerformanceCounter(&qpc);
        return @divTrunc(@as(i128, qpc) * std.time.ns_per_s, qpcFreq());
    }
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + ts.nsec;
}

pub fn nowUs() i128 {
    if (is_windows) {
        var qpc: w32.LARGE_INTEGER = 0;
        _ = w32.QueryPerformanceCounter(&qpc);
        return @divTrunc(@as(i128, qpc) * 1_000_000, qpcFreq());
    }
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000 + @divTrunc(ts.nsec, 1000);
}

pub fn realUs() i128 {
    if (is_windows) {
        var ft: w32.FILETIME = undefined;
        w32.GetSystemTimeAsFileTime(&ft);
        const ticks: i128 = (@as(i128, ft.dwHighDateTime) << 32) | @as(i128, ft.dwLowDateTime);
        return @divTrunc(ticks - 116_444_736_000_000_000, 10);
    }
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.REALTIME, &ts);
    return @as(i128, ts.sec) * 1_000_000 + @divTrunc(ts.nsec, 1000);
}

// ---------------------------------------------------------------------------
// High-resolution sleep
// ---------------------------------------------------------------------------
pub fn sleepNs(ns: u64) void {
    if (ns == 0) return;
    if (is_windows) {
        const timer = w32.CreateWaitableTimerExW(
            null,
            null,
            w32.CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
            w32.SYNCHRONIZE | w32.TIMER_MODIFY_STATE,
        );
        if (timer) |h| {
            defer _ = w32.CloseHandle(h);
            const ticks_100ns: u64 = @max(ns / 100, 1);
            const capped: i64 = @intCast(@min(ticks_100ns, @as(u64, std.math.maxInt(i64))));
            const due: w32.LARGE_INTEGER = -capped;
            if (w32.SetWaitableTimer(h, &due, 0, null, null, 0) != 0) {
                _ = w32.WaitForSingleObject(h, w32.INFINITE);
                return;
            }
        }
        const ms_raw = (ns / 1_000_000) + @intFromBool((ns % 1_000_000) != 0);
        const ms: w32.DWORD = @intCast(@min(@max(ms_raw, 1), std.math.maxInt(w32.DWORD) - 1));
        w32.Sleep(ms);
        return;
    }
    var ts: std.c.timespec = .{
        .sec = @intCast(ns / std.time.ns_per_s),
        .nsec = @intCast(ns % std.time.ns_per_s),
    };
    _ = std.c.nanosleep(&ts, null);
}

// ---------------------------------------------------------------------------
// Process ID, environment, temp/shm directories
// ---------------------------------------------------------------------------
pub fn getpid() u32 {
    if (is_windows) return w32.GetCurrentProcessId();
    return @intCast(std.c.getpid());
}

pub fn getEnvBuf(name: [:0]const u8, buf: []u8) ?[]const u8 {
    if (is_windows) {
        var wname: [256]u16 = undefined;
        const wn = utf8ToUtf16Buf(&wname, name) catch return null;
        var wval: [1024]u16 = undefined;
        const n = w32.GetEnvironmentVariableW(wn.ptr, &wval, @intCast(wval.len));
        if (n == 0 or n >= wval.len) return null;
        return utf16ToUtf8Buf(buf, wval[0..n]) catch null;
    }
    const raw = std.c.getenv(name.ptr) orelse return null;
    const span = std.mem.span(raw);
    if (span.len > buf.len) return null;
    @memcpy(buf[0..span.len], span);
    return buf[0..span.len];
}

pub fn getEnvEq(name: [:0]const u8, expected: []const u8) bool {
    var buf: [256]u8 = undefined;
    const val = getEnvBuf(name, &buf) orelse return false;
    return std.mem.eql(u8, val, expected);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

pub fn setEnv(name: [:0]const u8, value: [:0]const u8) void {
    if (is_windows) {
        var wname: [256]u16 = undefined;
        var wval: [1024]u16 = undefined;
        const wn = utf8ToUtf16Buf(&wname, name) catch return;
        const wv = utf8ToUtf16Buf(&wval, value) catch return;
        _ = w32.SetEnvironmentVariableW(wn.ptr, wv.ptr);
        return;
    }
    _ = setenv(name.ptr, value.ptr, 1);
}

pub fn unsetEnv(name: [:0]const u8) void {
    if (is_windows) {
        var wname: [256]u16 = undefined;
        const wn = utf8ToUtf16Buf(&wname, name) catch return;
        _ = w32.SetEnvironmentVariableW(wn.ptr, null);
        return;
    }
    _ = unsetenv(name.ptr);
}

pub fn tempDir(buf: []u8) []const u8 {
    if (is_windows) {
        if (getEnvBuf("TEMP", buf)) |v| {
            if (v.len > 0) return trimTrailingSep(v);
        }
        if (getEnvBuf("TMP", buf)) |v| {
            if (v.len > 0) return trimTrailingSep(v);
        }
        var wbuf: [512]u16 = undefined;
        const n = w32.GetTempPathW(@intCast(wbuf.len), &wbuf);
        if (n > 0 and n < wbuf.len) {
            if (utf16ToUtf8Buf(buf, wbuf[0..n])) |utf8| {
                if (utf8.len > 0) return trimTrailingSep(utf8);
            } else |_| {}
        }
        return "C:\\Windows\\Temp";
    }
    return "/tmp";
}

fn trimTrailingSep(s: []const u8) []const u8 {
    var end = s.len;
    while (end > 1 and (s[end - 1] == '/' or s[end - 1] == '\\')) {
        if (end == 3 and s[1] == ':') break;
        end -= 1;
    }
    return s[0..end];
}

pub fn defaultShmDir(buf: []u8) []const u8 {
    if (getEnvBuf("LSP1_SHM_DIR", buf)) |v| {
        if (v.len > 0) return trimTrailingSep(v);
    }
    if (is_windows) return tempDir(buf);
    if (is_macos) return "/tmp";
    return "/dev/shm";
}

// ---------------------------------------------------------------------------
// Cross-platform filesystem and file handle operations
// ---------------------------------------------------------------------------
pub fn mkdir(path: []const u8) void {
    if (is_windows) {
        var wbuf: [1024]u16 = undefined;
        const wp = utf8ToUtf16Buf(&wbuf, path) catch return;
        _ = w32.CreateDirectoryW(wp.ptr, null);
        return;
    }
    const z = std.posix.toPosixPath(path) catch return;
    _ = std.c.mkdir(&z, 0o700);
}

pub fn unlink(path: []const u8) void {
    if (is_windows) {
        var wbuf: [1024]u16 = undefined;
        const wp = utf8ToUtf16Buf(&wbuf, path) catch return;
        _ = w32.DeleteFileW(wp.ptr);
        return;
    }
    const z = std.posix.toPosixPath(path) catch return;
    _ = std.c.unlink(&z);
}

pub fn rmdir(path: []const u8) void {
    if (is_windows) {
        var wbuf: [1024]u16 = undefined;
        const wp = utf8ToUtf16Buf(&wbuf, path) catch return;
        _ = w32.RemoveDirectoryW(wp.ptr);
        return;
    }
    const z = std.posix.toPosixPath(path) catch return;
    _ = std.c.rmdir(&z);
}

pub fn pathExists(path: []const u8) bool {
    if (is_windows) {
        var wbuf: [1024]u16 = undefined;
        const wp = utf8ToUtf16Buf(&wbuf, path) catch return false;
        return w32.GetFileAttributesW(wp.ptr) != w32.INVALID_FILE_ATTRIBUTES;
    }
    const z = std.posix.toPosixPath(path) catch return false;
    return std.c.access(&z, std.c.F_OK) == 0;
}

pub fn childHasExited(child: *std.process.Child) bool {
    const id = child.id orelse return true;
    if (is_windows) {
        if (w32.WaitForSingleObject(id, 0) == w32.WAIT_OBJECT_0) {
            child.id = null;
            return true;
        }
        return false;
    }
    var status: c_int = 0;
    if (std.c.waitpid(id, &status, std.c.W.NOHANG) == id) {
        child.id = null;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Job Objects — clean teardown of spawned workers on Windows
// ---------------------------------------------------------------------------
const JobObjectBasicLimitInformation = extern struct {
    PerProcessUserTimeLimit: i64,
    PerJobUserTimeLimit: i64,
    LimitFlags: w32.DWORD,
    MinimumWorkingSetSize: usize,
    MaximumWorkingSetSize: usize,
    ActiveProcessLimit: w32.DWORD,
    Affinity: usize,
    PriorityClass: w32.DWORD,
    SchedulingClass: w32.DWORD,
};

const IoCounters = extern struct {
    ReadOperationCount: u64,
    WriteOperationCount: u64,
    OtherOperationCount: u64,
    ReadTransferCount: u64,
    WriteTransferCount: u64,
    OtherTransferCount: u64,
};

const JobObjectExtendedLimitInformation = extern struct {
    BasicLimitInformation: JobObjectBasicLimitInformation,
    IoInfo: IoCounters,
    ProcessMemoryLimit: usize,
    JobMemoryLimit: usize,
    PeakProcessMemoryUsed: usize,
    PeakJobMemoryUsed: usize,
};

/// An unnamed Win32 Job Object with KILL_ON_JOB_CLOSE: every process
/// assigned to it dies when the last job handle closes, so a door that
/// exits or crashes never leaves a worker decoding on its channels.
pub const Job = struct {
    handle: w32.HANDLE = null,

    pub fn create() !Job {
        const h = w32.CreateJobObjectW(null, null);
        if (h == null) return error.JobCreate;
        var job = Job{ .handle = h };
        errdefer job.close();
        var info: JobObjectExtendedLimitInformation = std.mem.zeroes(JobObjectExtendedLimitInformation);
        info.BasicLimitInformation.LimitFlags = w32.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (w32.SetInformationJobObject(h, w32.JobObjectExtendedLimitInformation, &info, @sizeOf(JobObjectExtendedLimitInformation)) == 0)
            return error.JobLimit;
        return job;
    }

    /// Assign a process handle (e.g. `Child.id` on Windows) to the job.
    /// Returns false when the job handle is unset or the process could not
    /// join (e.g. incompatible enclosing job limits or insufficient rights).
    pub fn assign(self: *const Job, process: w32.HANDLE) bool {
        const h = self.handle orelse return false;
        return w32.AssignProcessToJobObject(h, process) != 0;
    }

    /// Terminate every process currently in the job.
    pub fn terminateAll(self: *const Job) void {
        if (self.handle) |h| _ = w32.TerminateJobObject(h, 1);
    }

    pub fn close(self: *Job) void {
        if (self.handle) |h| {
            _ = w32.CloseHandle(h);
            self.handle = null;
        }
    }
};

/// Terminate a process by id. Windows-only; the POSIX reap paths use
/// kill(2) directly.
pub fn terminatePid(pid: u32) bool {
    if (!is_windows) return false;
    const h = w32.OpenProcess(w32.PROCESS_TERMINATE | w32.PROCESS_SET_QUOTA, 0, pid);
    if (h == null) return false;
    defer _ = w32.CloseHandle(h);
    return w32.TerminateProcess(h, 1) != 0;
}

pub fn readFileAlloc(alloc: std.mem.Allocator, path: []const u8, max: usize) ![]u8 {
    if (is_windows) {
        var wbuf: [1024]u16 = undefined;
        const wp = try utf8ToUtf16Buf(&wbuf, path);
        const h = w32.CreateFileW(
            wp.ptr,
            w32.GENERIC_READ,
            w32.FILE_SHARE_ALL,
            null,
            w32.OPEN_EXISTING,
            w32.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (h == null or h == w32.INVALID_HANDLE_VALUE) return error.Open;
        defer _ = w32.CloseHandle(h);
        const buf = try alloc.alloc(u8, max);
        errdefer alloc.free(buf);
        var n: usize = 0;
        while (n < max) {
            const chunk: w32.DWORD = @intCast(@min(max - n, std.math.maxInt(w32.DWORD)));
            var got: w32.DWORD = 0;
            if (w32.ReadFile(h, buf.ptr + n, chunk, &got, null) == 0) return error.Read;
            if (got == 0) break;
            n += got;
        }
        return try alloc.realloc(buf, n);
    }
    const pz = try std.posix.toPosixPath(path);
    const fd = std.c.open(&pz, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.Open;
    defer _ = std.c.close(fd);
    const buf = try alloc.alloc(u8, max);
    errdefer alloc.free(buf);
    var n: usize = 0;
    while (n < max) {
        const r = std.c.read(fd, buf.ptr + n, max - n);
        if (r < 0) return error.Read;
        if (r == 0) break;
        n += @intCast(r);
    }
    return try alloc.realloc(buf, n);
}

pub const FileHandle = struct {
    raw: if (is_windows) w32.HANDLE else std.c.fd_t,

    pub fn openWriteTrunc(path: []const u8) !FileHandle {
        if (is_windows) {
            var wbuf: [1024]u16 = undefined;
            const wp = try utf8ToUtf16Buf(&wbuf, path);
            const h = w32.CreateFileW(
                wp.ptr,
                w32.GENERIC_WRITE,
                w32.FILE_SHARE_ALL,
                null,
                w32.CREATE_ALWAYS,
                w32.FILE_ATTRIBUTE_NORMAL,
                null,
            );
            if (h == null or h == w32.INVALID_HANDLE_VALUE) return error.Open;
            return .{ .raw = h };
        }
        const pz = try std.posix.toPosixPath(path);
        const fd = std.c.open(&pz, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.Open;
        return .{ .raw = fd };
    }

    pub fn stdout() FileHandle {
        if (is_windows) return .{ .raw = w32.GetStdHandle(w32.STD_OUTPUT_HANDLE) };
        return .{ .raw = 1 };
    }

    pub fn writeAll(self: FileHandle, bytes: []const u8) !void {
        if (is_windows) {
            if (self.raw == null or self.raw == w32.INVALID_HANDLE_VALUE) return error.Write;
            var off: usize = 0;
            while (off < bytes.len) {
                const chunk: w32.DWORD = @intCast(@min(bytes.len - off, std.math.maxInt(w32.DWORD)));
                var written: w32.DWORD = 0;
                if (w32.WriteFile(self.raw, bytes.ptr + off, chunk, &written, null) == 0 or written == 0) return error.Write;
                off += written;
            }
            return;
        }
        var off: usize = 0;
        while (off < bytes.len) {
            const n = std.c.write(self.raw, bytes.ptr + off, bytes.len - off);
            if (n < 0 and std.c.errno(n) == .INTR) continue;
            if (n <= 0) return error.Write;
            off += @intCast(n);
        }
    }

    pub fn sync(self: FileHandle) void {
        if (is_windows) {
            if (self.raw != null and self.raw != w32.INVALID_HANDLE_VALUE) _ = w32.FlushFileBuffers(self.raw);
            return;
        }
        _ = std.c.fsync(self.raw);
    }

    pub fn close(self: FileHandle) void {
        if (is_windows) {
            if (self.raw != null and self.raw != w32.INVALID_HANDLE_VALUE) _ = w32.CloseHandle(self.raw);
            return;
        }
        _ = std.c.close(self.raw);
    }
};

// ---------------------------------------------------------------------------
// Cross-platform shared-memory file mapping (MappedFile)
// ---------------------------------------------------------------------------
pub const MappedFile = struct {
    bytes: []align(std.heap.page_size_min) u8 = &.{},
    map_handle: if (is_windows) w32.HANDLE else void = if (is_windows) null else {},

    pub const OpenError = error{
        OpenFailed,
        NotFound,
        NotReady,
        StatFailed,
        FileTooSmall,
        TruncateFailed,
        MapFailed,
        InvalidUtf8,
        NameTooLong,
    };

    fn statSizePosix(fd: std.c.fd_t) ?usize {
        if (is_linux) {
            var sx: std.os.linux.Statx = undefined;
            if (std.c.statx(fd, "", std.os.linux.AT.EMPTY_PATH, std.os.linux.STATX.BASIC_STATS, &sx) != 0) return null;
            return @intCast(sx.size);
        }
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return null;
        return @intCast(st.size);
    }

    pub fn create(path: []const u8, size: usize, exclusive: bool) OpenError!MappedFile {
        if (size == 0 or size > std.math.maxInt(i64)) return error.TruncateFailed;
        if (is_windows) {
            var wbuf: [1024]u16 = undefined;
            const wp = try utf8ToUtf16Buf(&wbuf, path);
            const fh = w32.CreateFileW(
                wp.ptr,
                w32.GENERIC_READ | w32.GENERIC_WRITE,
                w32.FILE_SHARE_ALL,
                null,
                if (exclusive) w32.CREATE_NEW else w32.CREATE_ALWAYS,
                w32.FILE_ATTRIBUTE_NORMAL,
                null,
            );
            if (fh == null or fh == w32.INVALID_HANDLE_VALUE) return error.OpenFailed;
            defer _ = w32.CloseHandle(fh);

            if (w32.SetFilePointerEx(fh, @intCast(size), null, w32.FILE_BEGIN) == 0) return error.TruncateFailed;
            if (w32.SetEndOfFile(fh) == 0) return error.TruncateFailed;

            const size64: u64 = @intCast(size);
            const mh = w32.CreateFileMappingW(
                fh,
                null,
                w32.PAGE_READWRITE,
                @intCast(size64 >> 32),
                @intCast(size64 & 0xFFFFFFFF),
                null,
            );
            if (mh == null) return error.MapFailed;
            errdefer _ = w32.CloseHandle(mh);

            const view = w32.MapViewOfFile(mh, w32.FILE_MAP_ALL_ACCESS, 0, 0, size) orelse return error.MapFailed;
            const ptr: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(view));
            return .{ .bytes = ptr[0..size], .map_handle = mh };
        }
        const pz = std.posix.toPosixPath(path) catch return error.NameTooLong;
        const fd = std.c.open(&pz, .{
            .ACCMODE = .RDWR,
            .CREAT = true,
            .EXCL = exclusive,
            .TRUNC = !exclusive,
        }, @as(std.c.mode_t, 0o600));
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);
        if (std.c.ftruncate(fd, @intCast(size)) != 0) return error.TruncateFailed;
        const map = std.posix.mmap(null, size, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0) catch return error.MapFailed;
        return .{ .bytes = map };
    }

    pub fn openExisting(path: []const u8, min_size: usize) OpenError!MappedFile {
        if (is_windows) {
            var wbuf: [1024]u16 = undefined;
            const wp = try utf8ToUtf16Buf(&wbuf, path);
            const fh = w32.CreateFileW(
                wp.ptr,
                w32.GENERIC_READ | w32.GENERIC_WRITE,
                w32.FILE_SHARE_ALL,
                null,
                w32.OPEN_EXISTING,
                w32.FILE_ATTRIBUTE_NORMAL,
                null,
            );
            if (fh == null or fh == w32.INVALID_HANDLE_VALUE) {
                const err = w32.GetLastError();
                if (err == w32.ERROR_FILE_NOT_FOUND or err == w32.ERROR_PATH_NOT_FOUND) return error.NotFound;
                if (err == w32.ERROR_SHARING_VIOLATION) return error.NotReady;
                return error.OpenFailed;
            }
            defer _ = w32.CloseHandle(fh);

            var fsz: w32.LARGE_INTEGER = 0;
            if (w32.GetFileSizeEx(fh, &fsz) == 0) return error.StatFailed;
            if (fsz <= 0 or @as(u64, @intCast(fsz)) < min_size) return error.FileTooSmall;
            const size: usize = @intCast(fsz);

            const mh = w32.CreateFileMappingW(fh, null, w32.PAGE_READWRITE, 0, 0, null);
            if (mh == null) return error.MapFailed;
            errdefer _ = w32.CloseHandle(mh);

            const view = w32.MapViewOfFile(mh, w32.FILE_MAP_ALL_ACCESS, 0, 0, size) orelse return error.MapFailed;
            const ptr: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(view));
            return .{ .bytes = ptr[0..size], .map_handle = mh };
        }
        const pz = std.posix.toPosixPath(path) catch return error.NameTooLong;
        const fd = std.c.open(&pz, .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
        if (fd < 0) {
            if (std.c.errno(fd) == .NOENT) return error.NotFound;
            return error.OpenFailed;
        }
        defer _ = std.c.close(fd);
        const size = statSizePosix(fd) orelse return error.StatFailed;
        if (size < min_size) return error.FileTooSmall;
        const map = std.posix.mmap(null, size, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0) catch return error.MapFailed;
        return .{ .bytes = map };
    }

    pub fn close(self: *MappedFile) void {
        if (self.bytes.len == 0) return;
        if (is_windows) {
            _ = w32.UnmapViewOfFile(self.bytes.ptr);
            if (self.map_handle != null) _ = w32.CloseHandle(self.map_handle);
            self.map_handle = null;
        } else {
            std.posix.munmap(self.bytes);
        }
        self.bytes = &.{};
    }
};

// ---------------------------------------------------------------------------
// Cross-process LSP1 wait/wake
//   Linux:   FUTEX_WAIT / FUTEX_WAKE (private=false)
//   macOS:   __ulock_wait / __ulock_wake (UL_COMPARE_AND_WAIT_SHARED)
//   Windows: Named Auto-Reset Events (`Local\lsp1-<hash16>-w` / `-r`) +
//            Dekker `.seq_cst` parked-waiter counters at offsets 48/52
// ---------------------------------------------------------------------------

/// Deterministic FNV-1a 64-bit hash over a normalized path string.
/// Matches `lsp1.c` and `layersplice/mailbox.py` byte-for-byte:
///   - strips leading `\\?\`
///   - maps `/` -> `\`
///   - strips trailing `\` (except drive root `x:\`)
///   - ASCII-lowercases `A`..`Z` -> `a`..`z`
pub fn hashNormalizedPath64(path: []const u8) u64 {
    var s = path;
    if (std.mem.startsWith(u8, s, "\\\\?\\")) s = s[4..];
    var end = s.len;
    while (end > 1 and (s[end - 1] == '/' or s[end - 1] == '\\')) {
        if (end == 3 and s[1] == ':') break;
        end -= 1;
    }
    var h: u64 = 0xcbf29ce484222325;
    for (s[0..end]) |raw_b| {
        var b = if (raw_b == '/') '\\' else raw_b;
        if (b >= 'A' and b <= 'Z') b += 32;
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

pub fn canonicalPathHash64(path: []const u8) u64 {
    if (is_windows) {
        var win_in: [1024]u16 = undefined;
        if (utf8ToUtf16Buf(&win_in, path)) |wp| {
            var win_full: [1024]u16 = undefined;
            const n = w32.GetFullPathNameW(wp.ptr, @intCast(win_full.len), &win_full, null);
            if (n > 0 and n < win_full.len) {
                var utf8_buf: [2048]u8 = undefined;
                if (utf16ToUtf8Buf(&utf8_buf, win_full[0..n])) |utf8| {
                    return hashNormalizedPath64(utf8);
                } else |_| {}
            }
        } else |_| {}
    }
    return hashNormalizedPath64(path);
}

pub fn formatEventName(buf: []u8, hash64: u64, suffix: u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "Local\\lsp1-{x:0>16}-{c}", .{ hash64, suffix });
}

pub fn ulockTimeout(timeout_ns: ?u64) u32 {
    const ns = timeout_ns orelse return 0; // 0 means wait forever on Darwin.
    return @intCast(std.math.clamp(ns / 1000, 1, std.math.maxInt(u32)));
}

pub fn winWaitMs(remaining_ns: i128) w32.DWORD {
    if (remaining_ns <= 0) return 0;
    const ns: u64 = @intCast(@min(remaining_ns, @as(i128, std.math.maxInt(u64))));
    const ms: u64 = (ns / 1_000_000) + @intFromBool((ns % 1_000_000) != 0);
    return @intCast(std.math.clamp(ms, 1, w32.INFINITE - 1));
}

pub const CrossProcessEvents = struct {
    w_event: if (is_windows) w32.HANDLE else void = if (is_windows) null else {},
    r_event: if (is_windows) w32.HANDLE else void = if (is_windows) null else {},

    pub fn open(path: []const u8) !CrossProcessEvents {
        if (!is_windows) return .{};
        const h = canonicalPathHash64(path);
        var name_buf: [64]u8 = undefined;
        var wbuf: [64]u16 = undefined;

        const w_str = try formatEventName(&name_buf, h, 'w');
        const w_u16 = try utf8ToUtf16Buf(&wbuf, w_str);
        const w_ev = w32.CreateEventW(null, 0, 0, w_u16.ptr) orelse return error.EventCreateFailed;
        errdefer _ = w32.CloseHandle(w_ev);

        const r_str = try formatEventName(&name_buf, h, 'r');
        const r_u16 = try utf8ToUtf16Buf(&wbuf, r_str);
        const r_ev = w32.CreateEventW(null, 0, 0, r_u16.ptr) orelse return error.EventCreateFailed;
        return .{ .w_event = w_ev, .r_event = r_ev };
    }

    pub fn close(self: *CrossProcessEvents) void {
        if (!is_windows) return;
        if (self.w_event != null) _ = w32.CloseHandle(self.w_event);
        if (self.r_event != null) _ = w32.CloseHandle(self.r_event);
        self.w_event = null;
        self.r_event = null;
    }

    /// Spin `spin_ns` in userspace, then park cross-process until `seq_word != still_eq`
    /// or `deadline_ns` expires (`deadline_ns < 0` means wait forever).
    pub fn waitWord(
        self: *const CrossProcessEvents,
        is_write_seq: bool,
        seq_word: *const std.atomic.Value(u32),
        waiters_word: *std.atomic.Value(u32),
        still_eq: u32,
        deadline_ns: i128,
        spin_ns: u64,
    ) bool {
        const t0 = nowNs();
        while (seq_word.load(.acquire) == still_eq) {
            if (nowNs() - t0 > spin_ns) break;
            std.atomic.spinLoopHint();
        }
        if (seq_word.load(.acquire) != still_eq) return true;

        if (is_windows) {
            const ev = if (is_write_seq) self.w_event else self.r_event;
            while (true) {
                var wait_ms: w32.DWORD = w32.INFINITE;
                if (deadline_ns >= 0) {
                    const left = deadline_ns - nowNs();
                    if (left <= 0) return seq_word.load(.acquire) != still_eq;
                    wait_ms = winWaitMs(left);
                }
                // Dekker protocol: announce parked waiter (.seq_cst), then re-check seq (.seq_cst).
                _ = waiters_word.fetchAdd(1, .seq_cst);
                if (seq_word.load(.seq_cst) != still_eq) {
                    _ = waiters_word.fetchSub(1, .seq_cst);
                    return true;
                }
                if (ev != null) {
                    _ = w32.WaitForSingleObject(ev, wait_ms);
                } else {
                    sleepNs(std.time.ns_per_ms);
                }
                _ = waiters_word.fetchSub(1, .seq_cst);
                if (seq_word.load(.acquire) != still_eq) return true;
                if (deadline_ns >= 0 and nowNs() >= deadline_ns) return false;
            }
        }

        while (true) {
            var to: ?u64 = null;
            if (deadline_ns >= 0) {
                const left = deadline_ns - nowNs();
                if (left <= 0) return seq_word.load(.acquire) != still_eq;
                to = @intCast(left);
            }
            if (is_macos) {
                _ = __ulock_wait(UL_WAIT_SHARED, @ptrCast(@constCast(seq_word)), still_eq, ulockTimeout(to));
            } else {
                var ts: std.os.linux.timespec = undefined;
                var tsp: ?*const std.os.linux.timespec = null;
                if (to) |t| {
                    ts = .{ .sec = @intCast(t / 1_000_000_000), .nsec = @intCast(t % 1_000_000_000) };
                    tsp = &ts;
                }
                _ = std.os.linux.futex(@ptrCast(seq_word), .{ .cmd = .WAIT, .private = false }, still_eq, .{ .timeout = tsp }, null, 0);
            }
            if (seq_word.load(.acquire) != still_eq) return true;
            if (deadline_ns >= 0 and nowNs() >= deadline_ns) return false;
        }
    }

    /// Publish `new_seq` to `seq_word` and wake a parked peer if needed.
    /// On Windows: `.seq_cst` store followed by `.seq_cst` check of `waiters_word`
    /// (Dekker fence); skips `SetEvent` completely when peer is spinning.
    pub fn publishAndWake(
        self: *const CrossProcessEvents,
        is_write_seq: bool,
        seq_word: *std.atomic.Value(u32),
        waiters_word: *const std.atomic.Value(u32),
        new_seq: u32,
    ) void {
        if (is_windows) {
            seq_word.store(new_seq, .seq_cst);
            if (waiters_word.load(.seq_cst) != 0) {
                const ev = if (is_write_seq) self.w_event else self.r_event;
                if (ev != null) _ = w32.SetEvent(ev);
            }
            return;
        }
        seq_word.store(new_seq, .release);
        if (is_macos) {
            _ = __ulock_wake(UL_WAIT_SHARED | UL_WAKE_ALL, @ptrCast(@constCast(seq_word)), 0);
        } else {
            _ = std.os.linux.futex(@ptrCast(seq_word), .{ .cmd = .WAKE, .private = false }, 1, .{ .timeout = null }, null, 0);
        }
    }
};

// ---------------------------------------------------------------------------
// Cross-platform argv collection (POSIX vector + Windows UTF-16 command line)
// ---------------------------------------------------------------------------
pub const ArgsList = struct {
    items: []const []const u8,
    iter: std.process.Args.Iterator,
    alloc: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, args: std.process.Args) !ArgsList {
        var iter = try std.process.Args.Iterator.initAllocator(args, alloc);
        errdefer iter.deinit();
        var list: std.ArrayList([]const u8) = .empty;
        errdefer list.deinit(alloc);
        while (iter.next()) |a| try list.append(alloc, a);
        return .{ .items = try list.toOwnedSlice(alloc), .iter = iter, .alloc = alloc };
    }

    pub fn deinit(self: *ArgsList) void {
        self.alloc.free(self.items);
        self.iter.deinit();
    }
};

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------
test "utf8ToUtf16Buf and utf16ToUtf8Buf preflight exact-fit, overlong, and multibyte inputs" {
    // 1. Exact-fit and overlong ASCII (reproduces the 1024-byte into [1024]u16 review case).
    var u16_big: [1024]u16 = undefined;
    const ascii_exact: [1023]u8 = @splat('a');
    const ascii_over: [1024]u8 = @splat('a');
    const w_exact = try utf8ToUtf16Buf(&u16_big, &ascii_exact);
    try std.testing.expectEqual(@as(usize, 1023), w_exact.len);
    try std.testing.expectEqual(@as(u16, 0), u16_big[1023]);
    try std.testing.expectError(error.NameTooLong, utf8ToUtf16Buf(&u16_big, &ascii_over));

    // Empty output buffer must never panic.
    var u16_empty: [0]u16 = undefined;
    try std.testing.expectError(error.NameTooLong, utf8ToUtf16Buf(&u16_empty, ""));

    // Reverse direction: 1023 UTF-16 units into a 256-byte buffer must return NameTooLong.
    var u8_small: [256]u8 = undefined;
    try std.testing.expectError(error.NameTooLong, utf16ToUtf8Buf(&u8_small, w_exact));
    const u8_256 = try utf16ToUtf8Buf(&u8_small, w_exact[0..256]);
    try std.testing.expectEqual(@as(usize, 256), u8_256.len);
    try std.testing.expectError(error.NameTooLong, utf16ToUtf8Buf(&u8_small, w_exact[0..257]));

    // 2. Multibyte UTF-8 + UTF-16 surrogate pair:
    // "é" (U+00E9): 2 UTF-8 bytes, 1 UTF-16 unit
    // "中" (U+4E2D): 3 UTF-8 bytes, 1 UTF-16 unit
    // "😀" (U+1F600): 4 UTF-8 bytes, 2 UTF-16 units (surrogate pair)
    // Total: 9 UTF-8 bytes, 4 UTF-16 code units (+1 NUL => needs 5 u16s).
    const multi = "é中😀";
    try std.testing.expectEqual(@as(usize, 9), multi.len);

    var u16_fit: [5]u16 = undefined;
    var u16_short: [4]u16 = undefined;
    const w_multi = try utf8ToUtf16Buf(&u16_fit, multi);
    try std.testing.expectEqual(@as(usize, 4), w_multi.len);
    try std.testing.expectEqual(@as(u16, 0), u16_fit[4]);
    try std.testing.expectError(error.NameTooLong, utf8ToUtf16Buf(&u16_short, multi));

    // Reverse round-trip: exact 9-byte buffer succeeds, 8-byte buffer fails cleanly.
    var u8_fit: [9]u8 = undefined;
    var u8_short: [8]u8 = undefined;
    const roundtrip = try utf16ToUtf8Buf(&u8_fit, w_multi);
    try std.testing.expectEqualStrings(multi, roundtrip);
    try std.testing.expectError(error.NameTooLong, utf16ToUtf8Buf(&u8_short, w_multi));

    // Invalid UTF-8 and unpaired UTF-16 surrogate are rejected cleanly.
    try std.testing.expectError(error.InvalidUtf8, utf8ToUtf16Buf(&u16_fit, &[_]u8{ 0xFF, 0xFE }));
    const bad_surrogate = [_]u16{0xD800};
    try std.testing.expectError(error.InvalidUtf16, utf16ToUtf8Buf(&u8_fit, &bad_surrogate));
}

test "hashNormalizedPath64 normalizes slashes, drive case, and trailing separators" {
    const h1 = hashNormalizedPath64("C:\\Temp\\layersplice-s1\\drv2a.shm");
    const h2 = hashNormalizedPath64("c:/temp/layersplice-s1/drv2a.shm");
    const h3 = hashNormalizedPath64("\\\\?\\C:\\Temp\\layersplice-s1\\drv2a.shm");
    try std.testing.expectEqual(h1, h2);
    try std.testing.expectEqual(h1, h3);

    var buf: [64]u8 = undefined;
    const ev = try formatEventName(&buf, h1, 'w');
    try std.testing.expect(std.mem.startsWith(u8, ev, "Local\\lsp1-"));
    try std.testing.expect(std.mem.endsWith(u8, ev, "-w"));
    try std.testing.expectEqual(@as(usize, 29), ev.len);
}

test "ulockTimeout and winWaitMs clamp edge cases" {
    try std.testing.expectEqual(@as(u32, 0), ulockTimeout(null));
    try std.testing.expectEqual(@as(u32, 1), ulockTimeout(1));
    try std.testing.expectEqual(@as(u32, 1), ulockTimeout(999));
    try std.testing.expectEqual(@as(u32, 0xffffffff), ulockTimeout(std.math.maxInt(u64)));

    try std.testing.expectEqual(@as(w32.DWORD, 0), winWaitMs(0));
    try std.testing.expectEqual(@as(w32.DWORD, 0), winWaitMs(-5));
    try std.testing.expectEqual(@as(w32.DWORD, 1), winWaitMs(1));
    try std.testing.expectEqual(@as(w32.DWORD, 1), winWaitMs(1_000_000));
    try std.testing.expectEqual(@as(w32.DWORD, 2), winWaitMs(1_000_001));
    try std.testing.expectEqual(w32.INFINITE - 1, winWaitMs(std.math.maxInt(i128)));
}

test "clocks are monotonic and sleepNs advances time" {
    const t0 = nowNs();
    sleepNs(1_000_000);
    const t1 = nowNs();
    try std.testing.expect(t1 > t0);
    try std.testing.expect(nowUs() > 0);
    try std.testing.expect(realUs() > 1_700_000_000_000_000);
    try std.testing.expect(getpid() > 0);
}

test "MappedFile create, openExisting, and FileHandle round-trip" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/os-compat-shm.bin", .{tmp.sub_path});
    defer alloc.free(path);

    var m1 = try MappedFile.create(path, 4096, true);
    defer m1.close();
    try std.testing.expectError(error.OpenFailed, MappedFile.create(path, 4096, true));
    @memcpy(m1.bytes[0..4], "LSP1");

    var m2 = try MappedFile.openExisting(path, 4096);
    defer m2.close();
    try std.testing.expectEqualStrings("LSP1", m2.bytes[0..4]);
    try std.testing.expectError(error.FileTooSmall, MappedFile.openExisting(path, 8192));

    const fpath = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/os-compat-file.txt", .{tmp.sub_path});
    defer alloc.free(fpath);
    const fh = try FileHandle.openWriteTrunc(fpath);
    try fh.writeAll("hello win32");
    fh.sync();
    fh.close();
    try std.testing.expect(pathExists(fpath));
    const read_back = try readFileAlloc(alloc, fpath, 1024);
    defer alloc.free(read_back);
    try std.testing.expectEqualStrings("hello win32", read_back);
    unlink(fpath);
    try std.testing.expect(!pathExists(fpath));
}
