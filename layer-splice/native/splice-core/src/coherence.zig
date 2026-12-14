// coherence.zig — Coherence Watchdog.
//
// The watchdog inspects the rolling token stream and emits intervention
// actions: repetition loops, degenerate token collapse, and spec-acceptance
// collapse are detected in O(1) per step over a fixed window.
//
// All state is fixed-size and allocation-free after init.
const std = @import("std");

/// Intervention the watchdog asks the driver to apply.
pub const Action = union(enum) {
    none,
    /// Speculative shortcut is hurting (acceptance collapse / draft-loop
    /// oscillation): fall back to plain decode for the rest of the request.
    disable_spec_shortcut,
    /// Confirmed repetition loop: roll back `n` tokens to the anchor that
    /// preceded the loop and resume decode from there.
    rollback_anchor: usize,
};

/// Per-step observation produced by the driver's consume path.
pub const Signal = struct {
    token: u32,
    /// spec mode: whether this token was a verified draft accept.
    draft_accepted: ?bool = null,
};

pub const WatchParams = struct {
    /// Rolling token window size (ring buffer capacity).
    window: usize = 128,
    /// Consecutive identical tokens before "degenerate collapse".
    collapse_run: usize = 16,
    /// Max n-gram period scanned for repetition loops.
    max_period: usize = 8,
    /// Min full repetitions of a period before a loop is confirmed.
    min_repeats: usize = 3,
    /// Max tokens a single rollback may unwind.
    rollback_cap: usize = 64,
    /// Rolling spec-acceptance floor over `accept_window` rounds.
    accept_floor: f32 = 0.15,
    accept_window: usize = 8,
    /// Steps to suppress repeat firing of the same action class.
    cooldown: usize = 8,
    /// Hard cap on rollbacks honored per request.
    max_rollbacks: usize = 2,
};

const Event = struct {
    step: usize,
    action: Action,
    reason: Reason,
};

pub const Reason = enum {
    none,
    repetition_loop,
    token_collapse,
    spec_acceptance_collapse,
};

test "advisory prefix ignores untested proposals and rewound tokens" {
    const alloc = std.testing.allocator;
    var w = try Watchdog.init(alloc, .{});
    defer w.deinit(alloc);
    for (0..8) |i| {
        _ = w.observe(alloc, .{ .token = @intCast(i % 2), .draft_accepted = if (i < 5) false else null });
    }
    try std.testing.expectEqual(5, w.prefix().misses);
    try std.testing.expectEqual(6, w.prefix().recurrence);
    try std.testing.expectEqual(@as(f32, 2), w.prefix().cycle_progress);
    _ = w.rewind(5);
    try std.testing.expectEqual(3, w.prefix().misses);
    try std.testing.expectEqual(1, w.prefix().recurrence);
}

/// O(1)/step watchdog over the rolling decode stream.
pub const Watchdog = struct {
    params: WatchParams,
    buf: []Signal, // ring buffer, len = params.window
    head: usize = 0,
    filled: usize = 0,
    step_n: usize = 0,
    run_len: usize = 1, // run-length of the most recent token
    // rolling spec-acceptance window (bitset over last accept_window rounds)
    accept_hist: u64 = 0,
    accept_rounds: usize = 0,
    last_action: Action = .none,
    last_reason: Reason = .none,
    rollback_count: usize = 0,
    cooldowns: [@as(usize, @intFromEnum(Reason.spec_acceptance_collapse)) + 1]usize = @splat(0),
    events: std.ArrayList(Event),

    pub fn init(alloc: std.mem.Allocator, params: WatchParams) !Watchdog {
        return .{
            .params = params,
            .buf = try alloc.alloc(Signal, params.window),
            .events = std.ArrayList(Event).empty,
        };
    }

    pub fn deinit(self: *Watchdog, alloc: std.mem.Allocator) void {
        alloc.free(self.buf);
        self.events.deinit(alloc);
    }

    fn push(self: *Watchdog, sig: Signal) void {
        self.buf[self.head % self.buf.len] = sig;
        self.head += 1;
        self.filled = @min(self.filled + 1, self.buf.len);
    }

    /// token at offset `back` from the newest (0 = newest).
    fn at(self: *const Watchdog, back: usize) u32 {
        return self.buf[(self.head - 1 - back) % self.buf.len].token;
    }

    pub const Prefix = struct { misses: u32 = 0, recurrence: u32 = 0, cycle_progress: f32 = 0 };

    /// Summarize only retained outputs. A target-only token is not a rejection.
    pub fn prefix(self: *const Watchdog) Prefix {
        var result = Prefix{};
        for (0..@min(8, self.accept_rounds)) |i| {
            if ((self.accept_hist >> @intCast(i)) & 1 == 0) result.misses += 1;
        }
        for (1..9) |lag| {
            var n: u32 = 0;
            while (n < @max(8, 2 * lag) and lag + n < self.filled and self.at(n) == self.at(lag + n)) n += 1;
            result.recurrence = @max(result.recurrence, @min(8, n));
            const progress = @as(f32, @floatFromInt(n)) / @as(f32, @floatFromInt(lag));
            result.cycle_progress = @max(result.cycle_progress, @min(2, progress));
        }
        return result;
    }

    /// Return draft credits revoked, including any from an earlier round.
    pub fn rewind(self: *Watchdog, n: usize) usize {
        var hits: usize = 0;
        for (0..n) |_| {
            self.head -= 1;
            self.filled -= 1;
            if (self.buf[self.head % self.buf.len].draft_accepted) |hit| {
                hits += @intFromBool(hit);
                self.accept_hist >>= 1;
                self.accept_rounds -= 1;
            }
        }
        self.run_len = 0;
        while (self.run_len < self.filled and self.at(self.run_len) == self.at(0)) self.run_len += 1;
        return hits;
    }

    /// Detect a period-p loop: the newest p tokens repeated >= min_repeats
    /// times contiguously. Returns (period, total loop tokens) or null.
    fn loopLen(self: *const Watchdog) ?struct { period: usize, len: usize } {
        var p: usize = 1;
        while (p <= self.params.max_period) : (p += 1) {
            const need = p * self.params.min_repeats;
            if (self.filled < need) continue;
            var reps: usize = 1;
            var back = p;
            while (back + p <= self.filled and reps < self.params.min_repeats + 2) : (back += p) {
                var match = true;
                for (0..p) |k| {
                    if (self.at(back + k) != self.at(k)) {
                        match = false;
                        break;
                    }
                }
                if (!match) break;
                reps += 1;
            }
            if (reps >= self.params.min_repeats)
                return .{ .period = p, .len = reps * p };
        }
        return null;
    }

    fn fire(self: *Watchdog, alloc: std.mem.Allocator, reason: Reason, action: Action) void {
        const idx = @intFromEnum(reason);
        if (self.cooldowns[idx] > 0) return;
        self.cooldowns[idx] = self.params.cooldown;
        if (action == .rollback_anchor) self.rollback_count += 1;
        self.last_action = action;
        self.last_reason = reason;
        self.events.append(alloc, .{ .step = self.step_n, .action = action, .reason = reason }) catch {};
    }

    /// Feed one decode step. The driver calls this for every emitted token
    /// (spec mode: once per accepted/forced token in the emit slice).
    pub fn observe(self: *Watchdog, alloc: std.mem.Allocator, sig: Signal) Action {
        self.step_n += 1;
        for (&self.cooldowns) |*c| c.* -|= 1;
        self.last_action = .none;

        // repetition bookkeeping
        if (self.filled > 0 and self.at(0) == sig.token) {
            self.run_len += 1;
        } else {
            self.run_len = 1;
        }
        self.push(sig);

        // spec acceptance bookkeeping
        if (sig.draft_accepted) |acc| {
            self.accept_hist = (self.accept_hist << 1) | @intFromBool(acc);
            self.accept_rounds += 1;
        }

        // 1) degenerate single-token collapse
        if (self.run_len >= self.params.collapse_run and self.rollback_count < self.params.max_rollbacks) {
            self.fire(alloc, .token_collapse, .{ .rollback_anchor = @min(self.run_len, self.params.rollback_cap) });
            return self.last_action;
        }

        // 2) n-gram repetition loop
        if (self.loopLen()) |lp| {
            if (self.rollback_count < self.params.max_rollbacks) {
                // keep one loop iteration; unwind the repeats
                const n = @min(lp.len - lp.period, self.params.rollback_cap);
                self.fire(alloc, .repetition_loop, .{ .rollback_anchor = n });
                return self.last_action;
            }
        }

        // 3) spec acceptance collapse -> disable the shortcut
        if (self.accept_rounds >= self.params.accept_window) {
            // accept_hist holds at most 64 rounds; an accept_window beyond
            // that degenerates to the full bitset (and must never feed a
            // u64 shift directly).
            const w: u64 = @intCast(@min(self.params.accept_window, 64));
            const mask: u64 = if (w >= 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(w)) - 1;
            const acc: f32 = @floatFromInt(@popCount(self.accept_hist & mask));
            if (acc / @as(f32, @floatFromInt(w)) < self.params.accept_floor) {
                self.fire(alloc, .spec_acceptance_collapse, .disable_spec_shortcut);
                return self.last_action;
            }
        }

        self.last_reason = .none;
        return .none;
    }
};

// ---------- tests ----------

const testing = std.testing;

fn feedTokens(w: *Watchdog, alloc: std.mem.Allocator, toks: []const u32) Action {
    var a: Action = .none;
    for (toks) |t| a = w.observe(alloc, .{ .token = t });
    return a;
}

test "watchdog: diverse stream stays quiet" {
    var w = try Watchdog.init(testing.allocator, .{});
    defer w.deinit(testing.allocator);
    var seq: [256]u32 = undefined;
    for (&seq, 0..) |*t, i| t.* = @intCast((i * 37 + 11) % 1000);
    const a = feedTokens(&w, testing.allocator, &seq);
    try testing.expect(a == .none);
    try testing.expect(w.events.items.len == 0);
}

test "watchdog: token collapse -> rollback_anchor" {
    var w = try Watchdog.init(testing.allocator, .{});
    defer w.deinit(testing.allocator);
    var seq: [300]u32 = undefined;
    for (&seq, 0..) |*t, i| t.* = if (i < 8) @intCast(i) else 7;
    var a: Action = .none;
    for (seq) |t| {
        const r = w.observe(testing.allocator, .{ .token = t });
        if (r != .none) a = r;
    }
    try testing.expect(a == .rollback_anchor);
}

test "watchdog: n-gram loop -> rollback_anchor with loop len" {
    var w = try Watchdog.init(testing.allocator, .{});
    defer w.deinit(testing.allocator);
    var seq = std.ArrayList(u32).empty;
    defer seq.deinit(testing.allocator);
    for (0..10) |i| try seq.append(testing.allocator, @intCast(i + 100));
    for (0..4) |_| for ([3]u32{ 5, 6, 7 }) |t| try seq.append(testing.allocator, t);
    var last: Action = .none;
    for (seq.items) |t| {
        const r = w.observe(testing.allocator, .{ .token = t });
        if (r != .none) last = r;
    }
    try testing.expect(last == .rollback_anchor);
    try testing.expectEqual(@as(usize, 6), last.rollback_anchor); // 3 reps of period-3 -> unwind 6
    try testing.expect(w.events.items.len > 0);
}

test "watchdog: spec acceptance collapse -> disable_spec_shortcut" {
    var w = try Watchdog.init(testing.allocator, .{ .accept_window = 4 });
    defer w.deinit(testing.allocator);
    var a: Action = .none;
    for (0..4) |i| {
        const r = w.observe(testing.allocator, .{ .token = @intCast(i + 1), .draft_accepted = false });
        if (r != .none) a = r;
    }
    try testing.expect(a == .disable_spec_shortcut);
}

test "watchdog: cooldown suppresses refire" {
    var w = try Watchdog.init(testing.allocator, .{ .accept_window = 4, .cooldown = 5 });
    defer w.deinit(testing.allocator);
    var fires: usize = 0;
    for (0..30) |i| {
        const a = w.observe(testing.allocator, .{ .token = @intCast(i + 1), .draft_accepted = false });
        if (a == .disable_spec_shortcut) fires += 1;
    }
    try testing.expect(fires >= 2 and fires <= 6);
}

test "collapse honors rollback cap even after cooldown" {
    var w = try Watchdog.init(testing.allocator, .{ .collapse_run = 3, .max_rollbacks = 1, .cooldown = 1 });
    defer w.deinit(testing.allocator);
    for (0..12) |_| _ = w.observe(testing.allocator, .{ .token = 7 });
    try testing.expectEqual(@as(usize, 1), w.events.items.len);
}

test "watchdog: accept_window beyond the bitset clamps instead of panicking" {
    var w = try Watchdog.init(testing.allocator, .{ .accept_window = 100 });
    defer w.deinit(testing.allocator);
    var a: Action = .none;
    for (0..110) |i| {
        const r = w.observe(testing.allocator, .{ .token = @intCast(i + 1), .draft_accepted = false });
        if (r != .none) a = r;
    }
    // 0 accepted over the full 64-bit history must collapse the shortcut.
    try testing.expect(a == .disable_spec_shortcut);
}
