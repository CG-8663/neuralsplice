// trace.zig — RSI-3 metacontroller trace emitter (Pillar D).
//
// Zero-blocking episode recorder for the serving path. The hot loop calls
// emit() — one atomic load + store into a fixed-capacity SPSC ring, no
// locks, no allocation, no syscalls. A flusher thread drains the ring and
// appends episodes to disk as JSONL (default) or raw binary records.
//
// Common episode wire fields:
//   features        [8]f32   MetaFeatures vector (see FEATURE_* indices)
//   action_id       u16      metacontroller action taken this step
//   accepted_tokens u16      tokens committed this step
//   step_ms         f32      wall-clock for the step
//   parity_ok       u8       1 = parity probe passed
//   coherence_ok    u8       1 = coherence probe passed
//   offered, matched u16    actual draft width and accepted prefix
// (record is 46 bytes + 2 pad = 48, fixed-size, alignment-stable)
//
// Binary format = little-endian Episode array, no header.
// JSONL format  = one object per line:
//   {"f":[f0..f7],"action_id":N,"accepted":N,"offered":N,"matched":N,"step_ms":F,"parity_ok":B,"coherence_ok":B,"request":N,"dropped":N}
//   ("dropped" appears only when >0 episodes were dropped since the
//    previous line — backpressure is never silent.)
//
// Feature vector layout (MetaFeatures, agreed with metacontroller_train.py):
//   [0] ctx_len_norm   context length / 8192
//   [1] draft_k        speculative width offered last step
//   [2] accept_rate    EMA of acceptance rate
//   [3] margin_mean    mean top-2 logit margin over the step (fp32)
//   [4] entropy        policy entropy estimate
//   [5] load           engine load factor 0..1
//   [6] drift_ratio    fast/slow latency EMA
//   [7] parity_risk_ema EMA of low margins
//
// Modular separation: trace.zig owns ONLY recording + flush. Feature
// extraction lives in telemetry.zig, decision logic in
// metacontroller.zig — neither is imported here.

const std = @import("std");

pub const N_FEATURES = 8;
pub const RING_CAP = 4096; // power of two

pub const FEAT_CTX_LEN: usize = 0;
pub const FEAT_DRAFT_K: usize = 1;
pub const FEAT_ACCEPT_RATE: usize = 2;
pub const FEAT_MARGIN: usize = 3;
pub const FEAT_ENTROPY: usize = 4;
pub const FEAT_LOAD: usize = 5;
pub const FEAT_DRIFT_RATIO: usize = 6;
pub const FEAT_PARITY_EMA: usize = 7;

pub const MetaFeatures = extern struct {
    v: [N_FEATURES]f32,
};

pub const Episode = extern struct {
    features: MetaFeatures, // 32 B
    action_id: u16, //  2 B
    accepted_tokens: u16, //  2 B
    step_ms: f32, //  4 B
    parity_ok: u8, //  1 B
    coherence_ok: u8, //  1 B
    offered: u16, // drafts actually evaluated
    matched: u16, // accepted drafts retained after intervention
    _pad: u16 = 0, // 48 B total
};

comptime {
    std.debug.assert(@sizeOf(Episode) == 48);
}

pub const SinkFormat = enum { jsonl, bin };

pub const Options = struct {
    format: SinkFormat = .jsonl,
    flush_ms: u64 = 50,
    /// false = caller drains via flushOnce() (tests, atexit-style use).
    spawn_flusher: bool = true,
};

fn sleepNs(ns: u64) void {
    var ts: std.c.timespec = .{ .sec = @intCast(ns / 1_000_000_000), .nsec = @intCast(ns % 1_000_000_000) };
    _ = std.c.nanosleep(&ts, null);
}

fn writeAll(fd: std.c.fd_t, bytes: []const u8) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = std.c.write(fd, bytes.ptr + off, bytes.len - off);
        if (n < 0 and std.c.errno(n) == .INTR) continue;
        if (n <= 0) return error.Write;
        off += @intCast(n);
    }
}

fn readAll(alloc: std.mem.Allocator, path: []const u8, max: usize) ![]u8 {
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

pub const Trace = struct {
    alloc: std.mem.Allocator,
    ring: []Episode, // RING_CAP entries
    request: u64 = 0,
    requests: [RING_CAP]u64 = undefined, // JSONL metadata; preserve the 48-byte binary ABI
    drain: std.atomic.Mutex = .unlocked,
    head: std.atomic.Value(u64) = .init(0), // next write (monotonic)
    tail: u64 = 0, // next read (flusher-owned, published)
    tail_pub: std.atomic.Value(u64) = .init(0),
    dropped: std.atomic.Value(u64) = .init(0),
    emitted: std.atomic.Value(u64) = .init(0),
    running: std.atomic.Value(bool) = .init(true),
    file: std.c.fd_t,
    format: SinkFormat,
    flush_ms: u64,
    thr: ?std.Thread = null,

    pub fn init(alloc: std.mem.Allocator, path: []const u8, opts: Options) !*Trace {
        const self = try alloc.create(Trace);
        errdefer alloc.destroy(self);
        const ring = try alloc.alloc(Episode, RING_CAP);
        errdefer alloc.free(ring);
        const pz = try std.posix.toPosixPath(path);
        const file = std.c.open(&pz, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (file < 0) return error.Open;
        errdefer _ = std.c.close(file);
        self.* = .{
            .alloc = alloc,
            .ring = ring,
            .file = file,
            .format = opts.format,
            .flush_ms = opts.flush_ms,
        };
        if (opts.spawn_flusher)
            self.thr = try std.Thread.spawn(.{}, flusherMain, .{self});
        return self;
    }

    pub fn beginRequest(self: *Trace) void {
        self.request += 1;
    }

    /// Hot path: never blocks, never allocates, never fails.
    /// Drops the episode (counted) only when the ring is full.
    pub fn emit(self: *Trace, f: MetaFeatures, action_id: u16, step_ms: f32, accepted_tokens: u16, offered: u16, matched: u16, parity_ok: bool, coherence_ok: bool) void {
        const h = self.head.raw; // single producer: raw read is safe
        if (h - self.tail_pub.load(.acquire) >= RING_CAP) {
            _ = self.dropped.fetchAdd(1, .monotonic);
            return;
        }
        self.requests[@intCast(h & (RING_CAP - 1))] = self.request;
        self.ring[@intCast(h & (RING_CAP - 1))] = .{
            .features = f,
            .action_id = action_id,
            .accepted_tokens = accepted_tokens,
            .offered = offered,
            .matched = matched,
            .step_ms = step_ms,
            .parity_ok = @intFromBool(parity_ok),
            .coherence_ok = @intFromBool(coherence_ok),
        };
        self.head.store(h + 1, .release);
        _ = self.emitted.fetchAdd(1, .monotonic);
    }

    /// Drain pending episodes to disk. Called by the flusher thread; also
    /// public so sync-mode users/tests can drive it.
    pub fn flushOnce(self: *Trace) !void {
        // A completed traced request must not race the periodic drain or lose its tail on exit.
        while (!self.drain.tryLock()) sleepNs(50 * std.time.ns_per_us);
        defer self.drain.unlock();
        var line_buf: [1024]u8 = undefined;
        var t = self.tail;
        const h = self.head.load(.acquire);
        // Take the drop count only when there is a line to attach it to;
        // swapping with an empty ring would lose unreported drops.
        var pending_drop: u64 = if (t != h) self.dropped.swap(0, .acq_rel) else 0;
        while (t != h) : (t += 1) {
            var ep = self.ring[@intCast(t & (RING_CAP - 1))];
            switch (self.format) {
                .bin => try writeAll(self.file, std.mem.asBytes(&ep)),
                .jsonl => {
                    for (&ep.features.v) |*v| {
                        if (!std.math.isFinite(v.*)) v.* = 0;
                    }
                    if (!std.math.isFinite(ep.step_ms)) ep.step_ms = 0;
                    const line = try std.fmt.bufPrint(&line_buf, "{{\"f\":[{d},{d},{d},{d},{d},{d},{d},{d}],\"action_id\":{d},\"accepted\":{d},\"offered\":{d},\"matched\":{d},\"step_ms\":{d},\"parity_ok\":{d},\"coherence_ok\":{d},\"request\":{d}", .{
                        ep.features.v[0], ep.features.v[1], ep.features.v[2], ep.features.v[3],
                        ep.features.v[4], ep.features.v[5], ep.features.v[6], ep.features.v[7],
                        ep.action_id, ep.accepted_tokens, ep.offered, ep.matched, ep.step_ms,
                        ep.parity_ok, ep.coherence_ok, self.requests[@intCast(t & (RING_CAP - 1))],
                    });
                    const end = if (pending_drop > 0)
                        try std.fmt.bufPrint(line_buf[line.len..], ",\"dropped\":{d}}}\n", .{pending_drop})
                    else
                        try std.fmt.bufPrint(line_buf[line.len..], "}}\n", .{});
                    pending_drop = 0;
                    try writeAll(self.file, line_buf[0 .. line.len + end.len]);
                },
            }
            self.tail = t + 1;
            self.tail_pub.store(t + 1, .release);
        }
    }

    fn flusherMain(self: *Trace) void {
        while (self.running.load(.acquire)) {
            self.flushOnce() catch {};
            sleepNs(self.flush_ms * std.time.ns_per_ms);
        }
        self.flushOnce() catch {};
        _ = std.c.fsync(self.file);
    }

    pub fn deinit(self: *Trace) void {
        self.running.store(false, .release);
        if (self.thr) |thr| thr.join() else {
            self.flushOnce() catch {};
            _ = std.c.fsync(self.file);
        }
        _ = std.c.close(self.file);
        self.alloc.free(self.ring);
        self.alloc.destroy(self);
    }

    pub const Stats = struct { emitted: u64, dropped: u64 };
    pub fn stats(self: *const Trace) Stats {
        return .{ .emitted = self.emitted.load(.monotonic), .dropped = self.dropped.load(.monotonic) };
    }
};

test "episode size + ring emit/drain round-trip" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const fpath = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/t.jsonl", .{tmp.sub_path});
    defer alloc.free(fpath);

    const tr = try Trace.init(alloc, fpath, .{ .spawn_flusher = false });
    var f = MetaFeatures{ .v = .{ 0.5, 4, 0.9, 1.25, 0.1, 0.3, 0.7, 0.0 } };
    tr.beginRequest();
    tr.emit(f, 3, 2.5, 4, 3, 3, true, true);
    tr.beginRequest();
    f.v[1] = 8;
    tr.emit(f, 7, 3.0, 2, 7, 1, false, true);
    try tr.flushOnce();
    const st = tr.stats();
    try std.testing.expectEqual(@as(u64, 2), st.emitted);
    try std.testing.expectEqual(@as(u64, 0), st.dropped);
    tr.deinit();

    const data = try readAll(alloc, fpath, 1 << 20);
    defer alloc.free(data);
    var it = std.mem.splitScalar(u8, data, '\n');
    const l1 = it.next().?;
    try std.testing.expect(std.mem.indexOf(u8, l1, "\"action_id\":3") != null);
    try std.testing.expect(std.mem.indexOf(u8, l1, "\"accepted\":4") != null);
    try std.testing.expect(std.mem.indexOf(u8, l1, "\"offered\":3,\"matched\":3") != null);
    try std.testing.expect(std.mem.indexOf(u8, l1, "\"parity_ok\":1") != null);
    const l2 = it.next().?;
    try std.testing.expect(std.mem.indexOf(u8, l1, "\"request\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, l2, "\"request\":2") != null);
    try std.testing.expect(std.mem.indexOf(u8, l2, "\"parity_ok\":0") != null);
}

test "ring full -> drop counted, never blocks" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const fpath = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/t.bin", .{tmp.sub_path});
    defer alloc.free(fpath);

    const tr = try Trace.init(alloc, fpath, .{ .format = .bin, .spawn_flusher = false });
    const f = MetaFeatures{ .v = @splat(1.0) };
    var i: usize = 0;
    while (i < RING_CAP + 64) : (i += 1) tr.emit(f, 1, 1.0, 1, 1, 0, true, true);
    const st = tr.stats();
    try std.testing.expectEqual(@as(u64, RING_CAP), st.emitted);
    try std.testing.expectEqual(@as(u64, 64), st.dropped);
    try tr.flushOnce();
    tr.deinit();
    const data = try readAll(alloc, fpath, 1 << 24);
    defer alloc.free(data);
    try std.testing.expectEqual(@as(usize, RING_CAP * @sizeOf(Episode)), data.len);
}

test "flusher thread drains concurrently without blocking emit" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const fpath = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/t.jsonl", .{tmp.sub_path});
    defer alloc.free(fpath);

    const tr = try Trace.init(alloc, fpath, .{ .flush_ms = 1 });
    const f = MetaFeatures{ .v = @splat(0.25) };
    var i: usize = 0;
    while (i < 2_000) : (i += 1) tr.emit(f, @intCast(i % 16), 1.0, 1, 1, 0, true, true);
    const st = tr.stats();
    try std.testing.expectEqual(@as(u64, 2_000), st.emitted);
    try std.testing.expectEqual(@as(u64, 0), st.dropped);
    tr.deinit(); // join flusher; final flush inside
}

test "JSONL drains subnormals and nonfinite telemetry once" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/trace", .{tmp.sub_path});
    defer alloc.free(path);
    const tr = try Trace.init(alloc, path, .{ .spawn_flusher = false });
    defer tr.deinit();
    const tiny: f32 = @bitCast(@as(u32, 1));
    tr.emit(.{ .v = @splat(0) }, 1, 1, 1, 1, 1, true, true);
    tr.emit(.{ .v = @splat(tiny) }, 2, tiny, 1, 1, 1, true, true);
    tr.emit(.{ .v = @splat(std.math.inf(f32)) }, 3, std.math.nan(f32), 1, 1, 1, true, true);
    try tr.flushOnce();
    try tr.flushOnce();
    const data = try readAll(alloc, path, 4096);
    defer alloc.free(data);
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, data, "\n"));
    try std.testing.expect(std.mem.indexOf(u8, data, "inf") == null and std.mem.indexOf(u8, data, "nan") == null);
}

test "drop count survives a drain with an empty ring" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const fpath = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/t.jsonl", .{tmp.sub_path});
    defer alloc.free(fpath);

    const tr = try Trace.init(alloc, fpath, .{ .spawn_flusher = false });
    defer tr.deinit();
    const f = MetaFeatures{ .v = @splat(0.5) };

    // 64 counted drops while the ring is empty must not be swapped away:
    // an empty drain leaves them in the counter (stats + next line).
    _ = tr.dropped.fetchAdd(64, .monotonic);
    try tr.flushOnce();
    try std.testing.expectEqual(@as(u64, 64), tr.stats().dropped);

    tr.emit(f, 1, 1.0, 1, 1, 1, true, true);
    try tr.flushOnce();
    try std.testing.expectEqual(@as(u64, 0), tr.stats().dropped);
    const data = try readAll(alloc, fpath, 1 << 20);
    defer alloc.free(data);
    try std.testing.expect(std.mem.indexOf(u8, data, "\"dropped\":64") != null);
}
