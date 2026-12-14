// splm.zig — SPLM metacontroller weight blob: loader + forward pass.
//
// Consumed by metacontroller.zig to score candidate actions
// during serving. Deliberately standalone: file bytes in, f32 weights +
// one forward() call out. Forward pass is a flat matvec pair — tens of
// nanoseconds per layer on any target, far under the 50us budget.
//
// SPLM v1 binary layout (little-endian, exactly mirrored by
// tools/metacontroller_splm.py and docs/metacontroller-formats.md):
//   offset  size  field
//   0       4     magic "SPLM"
//   4       4     u32 version (=1)
//   8       4     u32 in_dim      (features + one-hot action slots)
//   12      4     u32 hidden_dim
//   16      4     u32 out_dim     (1 = reward score)
//   20      4     u32 dtype       (0=f32, 1=f16 weights on disk)
//   24      4     u32 raw_feat_dim (leading inputs normalized; 0=none)
//   28      4     u32 flags       (bit0: has_norm block appended;
//                              bit1: `reserved` carries the oracle-covered
//                              action bitmask, bit a = action a covered)
//   32      4     u32 header_size (=40)
//   36      4     reserved / action_mask (0 unless flags bit1 set)
//   40      ...   W1 hidden*in_dim | b1 hidden | W2 out*hidden | b2 out
//   ...           (dtype-sized, row-major)
//   then, if flags&1: mean[raw_feat_dim] f32 | std[raw_feat_dim] f32
//
// C equivalent:
//   struct SplmHeader { char magic[4]; uint32_t version, in_dim, hidden_dim,
//       out_dim, dtype, raw_feat_dim, flags, header_size, reserved; };

const std = @import("std");

pub const max_in = 128;
pub const max_hidden = 256;
pub const max_out = 32;
pub const MAGIC = "SPLM";
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: u32 = 40;
pub const FLAG_HAS_NORM: u32 = 1;
pub const FLAG_HAS_ACTION_MASK: u32 = 2;

pub const Error = error{ BadMagic, UnsupportedVersion, Truncated, BadHeader, Dims, OutOfMemory };

fn rdU32(b: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, b[off..][0..4], .little);
}

pub const Splm = struct {
    in_dim: u32,
    hidden_dim: u32,
    out_dim: u32,
    raw_feat_dim: u32,
    /// Oracle-covered action bitmask from the header (`flags` bit1);
    /// null on pre-mask blobs - every action stays scoreable.
    action_mask: ?u32 = null,
    w1: []f32, // [hidden x in] row-major
    b1: []f32,
    w2: []f32, // [out x hidden]
    b2: []f32,
    mean: []const f32 = &.{}, // [raw_feat_dim] or empty
    istd: []const f32 = &.{}, // reciprocal std
    alloc: std.mem.Allocator,
    backing: []const u8 = &.{},

    pub fn deinit(self: *Splm) void {
        self.alloc.free(self.w1);
        self.alloc.free(self.b1);
        self.alloc.free(self.w2);
        self.alloc.free(self.b2);
        if (self.mean.len > 0) self.alloc.free(self.mean);
        if (self.istd.len > 0) self.alloc.free(self.istd);
        if (self.backing.len > 0) self.alloc.free(self.backing);
    }

    /// h = relu(W1 x + b1); y = W2 h + b2. Inputs [0..raw_feat_dim) are
    /// normalized by (x - mean) * istd when a norm block is present.
    /// `out` must have len >= out_dim. No allocation on this path.
    pub fn forward(self: *const Splm, x: []const f32, scratch: []f32, out: []f32) void {
        const IN: usize = self.in_dim;
        const H: usize = self.hidden_dim;
        const O: usize = self.out_dim;
        std.debug.assert(x.len == IN);
        std.debug.assert(scratch.len >= H);
        std.debug.assert(out.len >= O);
        var hn: usize = 0;
        while (hn < H) : (hn += 1) {
            const row = self.w1[hn * IN ..][0..IN];
            var acc: f32 = self.b1[hn];
            for (row, 0..) |w, i| acc += w * x[i];
            scratch[hn] = @max(acc, 0);
        }
        var o: usize = 0;
        while (o < O) : (o += 1) {
            const row = self.w2[o * H ..][0..H];
            var acc: f32 = self.b2[o];
            for (row, 0..) |w, j| acc += w * scratch[j];
            out[o] = acc;
        }
    }

    /// Share the context dot product; each one-hot action adds exactly one weight.
    pub fn scoreActions(self: *const Splm, features: []const f32, scores: []f32) void {
        std.debug.assert(self.out_dim == 1 and features.len + scores.len <= self.in_dim);
        @memset(scores, self.b2[0]);
        for (0..self.hidden_dim) |j| {
            const row = self.w1[j * self.in_dim ..][0..self.in_dim];
            var base = self.b1[j];
            for (features, 0..) |v, i| base += row[i] * v;
            for (scores, 0..) |*score, a| score.* += self.w2[j] * @max(base + row[features.len + a], 0);
        }
    }

    /// Apply stored normalization to the first raw_feat_dim inputs in place.
    pub fn normalize(self: *const Splm, x: []f32) void {
        const n = @min(@as(usize, self.raw_feat_dim), x.len);
        var i: usize = 0;
        while (i < n) : (i += 1) x[i] = (x[i] - self.mean[i]) * self.istd[i];
    }
};

fn loadF32s(alloc: std.mem.Allocator, bytes: []const u8, n: usize, off: *usize, esz: usize) ![]f32 {
    const out = try alloc.alloc(f32, n);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        out[i] = switch (esz) {
            4 => @bitCast(std.mem.readInt(u32, bytes[off.*..][0..4], .little)),
            2 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[off.*..][0..2], .little)))),
            else => unreachable,
        };
        off.* += esz;
    }
    return out;
}

/// Parse an SPLM blob from memory. Weights decode to f32 up front, so
/// `bytes` may be freed once load() returns.
pub fn load(alloc: std.mem.Allocator, bytes: []const u8) !Splm {
    if (bytes.len < HEADER_SIZE) return Error.Truncated;
    if (!std.mem.eql(u8, bytes[0..4], MAGIC)) return Error.BadMagic;
    const version = rdU32(bytes, 4);
    if (version != VERSION) return Error.UnsupportedVersion;
    const in_dim = rdU32(bytes, 8);
    const hidden_dim = rdU32(bytes, 12);
    const out_dim = rdU32(bytes, 16);
    const dtype = rdU32(bytes, 20);
    const raw_feat_dim = rdU32(bytes, 24);
    const flags = rdU32(bytes, 28);
    const header_size = rdU32(bytes, 32);
    if (header_size != HEADER_SIZE) return Error.BadHeader;
    if (in_dim == 0 or hidden_dim == 0 or out_dim == 0) return Error.Dims;
    if (in_dim > max_in or hidden_dim > max_hidden or out_dim > max_out or raw_feat_dim > in_dim) return Error.Dims;
    if (dtype > 1) return Error.BadHeader;

    const esz: usize = if (dtype == 1) 2 else 4;
    const need = HEADER_SIZE + esz * (hidden_dim * in_dim + hidden_dim + out_dim * hidden_dim + out_dim);
    if (bytes.len < need) return Error.Truncated;

    var off: usize = HEADER_SIZE;
    const w1 = try loadF32s(alloc, bytes, hidden_dim * in_dim, &off, esz);
    errdefer alloc.free(w1);
    const b1 = try loadF32s(alloc, bytes, hidden_dim, &off, esz);
    errdefer alloc.free(b1);
    const w2 = try loadF32s(alloc, bytes, out_dim * hidden_dim, &off, esz);
    errdefer alloc.free(w2);
    const b2 = try loadF32s(alloc, bytes, out_dim, &off, esz);
    errdefer alloc.free(b2);

    var mean: []const f32 = &.{};
    var istd: []const f32 = &.{};
    const has_norm = flags & FLAG_HAS_NORM != 0 and raw_feat_dim > 0;
    if (has_norm) {
        if (bytes.len < off + 8 * raw_feat_dim) return Error.Truncated;
        const mm = try alloc.alloc(f32, raw_feat_dim);
        errdefer alloc.free(mm);
        const ss = try alloc.alloc(f32, raw_feat_dim);
        errdefer alloc.free(ss);
        var i: usize = 0;
        while (i < raw_feat_dim) : (i += 1) {
            mm[i] = @bitCast(std.mem.readInt(u32, bytes[off..][0..4], .little));
            off += 4;
        }
        i = 0;
        while (i < raw_feat_dim) : (i += 1) {
            const s: f32 = @bitCast(std.mem.readInt(u32, bytes[off..][0..4], .little));
            if (!std.math.isFinite(mm[i]) or !std.math.isFinite(s) or s < 0 or (s != 0 and s < std.math.floatMin(f32))) return Error.BadHeader;
            ss[i] = if (s == 0) 1 else 1.0 / s;
            off += 4;
        }
        mean = mm;
        istd = ss;
    }

    return .{
        .in_dim = in_dim,
        .hidden_dim = hidden_dim,
        .out_dim = out_dim,
        .raw_feat_dim = if (has_norm) raw_feat_dim else 0,
        .action_mask = if (flags & FLAG_HAS_ACTION_MASK != 0) rdU32(bytes, 36) else null,
        .w1 = w1,
        .b1 = b1,
        .w2 = w2,
        .b2 = b2,
        .mean = mean,
        .istd = istd,
        .alloc = alloc,
    };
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

pub fn loadFile(alloc: std.mem.Allocator, path: []const u8, max_bytes: usize) !Splm {
    const data = try readAll(alloc, path, max_bytes);
    errdefer alloc.free(data);
    var m = try load(alloc, data);
    m.backing = data;
    return m;
}

// ---------------------------------------------------------------- tests

fn buildBlob(alloc: std.mem.Allocator, dtype: u32) ![]u8 {
    // in=3, hidden=2, out=1, raw_feat_dim=2, has_norm
    const wsize: usize = if (dtype == 1) 2 else 4;
    const nw = 2 * 3 + 2 + 1 * 2 + 1; // 11 weights
    const total = HEADER_SIZE + nw * wsize + 4 * 4;
    const buf = try alloc.alloc(u8, total);
    @memset(buf, 0);
    @memcpy(buf[0..4], MAGIC);
    const hdr: [9]u32 = .{ 1, 3, 2, 1, dtype, 2, FLAG_HAS_NORM, HEADER_SIZE, 0 };
    for (hdr, 0..) |v, i| std.mem.writeInt(u32, buf[4 + 4 * i ..][0..4], v, .little);
    const weights_f32: [11]f32 = .{ 1, 0, 0, 0, 1, 0, 0.5, -0.5, 1, 1, 0.25 };
    var off: usize = HEADER_SIZE;
    if (dtype == 1) {
        for (weights_f32) |w| {
            const h: u16 = @bitCast(@as(f16, @floatCast(w)));
            std.mem.writeInt(u16, buf[off..][0..2], h, .little);
            off += 2;
        }
    } else {
        for (weights_f32) |w| {
            std.mem.writeInt(u32, buf[off..][0..4], @bitCast(w), .little);
            off += 4;
        }
    }
    // mean = [10, 20], std = [5, 2]
    const norm: [4]f32 = .{ 10, 20, 5, 2 };
    for (norm) |v| {
        std.mem.writeInt(u32, buf[off..][0..4], @bitCast(v), .little);
        off += 4;
    }
    return buf;
}

test "splm load + forward + normalize (f32)" {
    const alloc = std.testing.allocator;
    const blob = try buildBlob(alloc, 0);
    defer alloc.free(blob);
    var m = try load(alloc, blob);
    defer m.deinit();
    try std.testing.expectEqual(@as(u32, 3), m.in_dim);
    try std.testing.expectEqual(@as(u32, 2), m.raw_feat_dim);

    var x = [3]f32{ 15, 26, 1.0 };
    m.normalize(&x);
    // x' = [(15-10)/5, (26-20)/2, 1] = [1, 3, 1]
    var scratch: [8]f32 = undefined;
    var out: [1]f32 = undefined;
    m.forward(&x, &scratch, &out);
    // h = relu([1, 3] + [0.5,-0.5]) = [1.5, 2.5]; y = 1.5 + 2.5 + 0.25 = 4.25
    try std.testing.expectApproxEqAbs(@as(f32, 4.25), out[0], 1e-6);
}

test "splm f16 weights decode to same forward result" {
    const alloc = std.testing.allocator;
    const blob = try buildBlob(alloc, 1);
    defer alloc.free(blob);
    var m = try load(alloc, blob);
    defer m.deinit();
    var x = [3]f32{ 15, 26, 1.0 };
    m.normalize(&x);
    var scratch: [8]f32 = undefined;
    var out: [1]f32 = undefined;
    m.forward(&x, &scratch, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 4.25), out[0], 1e-3);
}

test "splm rejects bad magic / truncation" {
    const alloc = std.testing.allocator;
    const blob = try buildBlob(alloc, 0);
    defer alloc.free(blob);
    blob[0] = 'X';
    try std.testing.expectError(Error.BadMagic, load(alloc, blob));
    blob[0] = 'S';
    try std.testing.expectError(Error.Truncated, load(alloc, blob[0 .. HEADER_SIZE + 4]));
}

test "reject impossible dimensions and unusable reciprocal scales" {
    const alloc = std.testing.allocator;
    const blob = try buildBlob(alloc, 0);
    defer alloc.free(blob);
    std.mem.writeInt(u32, blob[blob.len - 4 ..][0..4], 1, .little);
    try std.testing.expectError(Error.BadHeader, load(alloc, blob));
    @memset(blob[8..20], 0xff);
    try std.testing.expectError(Error.Dims, load(alloc, blob));
}
