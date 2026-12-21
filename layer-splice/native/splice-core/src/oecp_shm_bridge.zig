// oecp_shm_bridge.zig — Zig binding for the OECP-1 cxl_shm zero-copy
// shared-memory fabric (oecp/c/oecp_shm.h, SPEC.md sections 5.3 & 8).
//
// Region ownership is explicit and deterministic: every open/create must be
// paired with close(), which unmaps the region and frees the handle. The
// fabric file itself is unlinked by the creator's owner contract, not by
// close(). POSIX-only (mmap/flock/msync); callers gate on
// `builtin.os.tag != .windows`.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os_compat.zig");
pub const abi = @import("oecp_shm");

pub const supported = builtin.os.tag != .windows;

pub const Error = error{
    Unsupported,
    InvalidArg,
    VocabMismatch,
    ExactnessLimit,
    RollbackRange,
    StateFormat,
    Integrity,
    CarrierMismatch,
    Capacity,
    Busy,
    Internal,
};

pub fn check(status: abi.oecp_status_t) Error!void {
    return switch (status) {
        abi.OECP_OK => {},
        abi.OECP_ERR_UNSUPPORTED => error.Unsupported,
        abi.OECP_ERR_INVALID_ARG => error.InvalidArg,
        abi.OECP_ERR_VOCAB_MISMATCH => error.VocabMismatch,
        abi.OECP_ERR_EXACTNESS_LIMIT => error.ExactnessLimit,
        abi.OECP_ERR_ROLLBACK_RANGE => error.RollbackRange,
        abi.OECP_ERR_STATE_FORMAT => error.StateFormat,
        abi.OECP_ERR_INTEGRITY => error.Integrity,
        abi.OECP_ERR_CARRIER_MISMATCH => error.CarrierMismatch,
        abi.OECP_ERR_CAPACITY => error.Capacity,
        abi.OECP_ERR_BUSY => error.Busy,
        else => error.Internal,
    };
}

pub const HeaderInfo = abi.oecp_cxl_header_info_t;
pub const SlotInfo = abi.oecp_cxl_slot_info_t;

pub const Region = struct {
    ptr: *abi.oecp_cxl_region_t,

    pub fn create(path: [:0]const u8, data_capacity: u64, max_slots: u32, unlink_existing: bool) Error!Region {
        var p: ?*abi.oecp_cxl_region_t = null;
        try check(abi.oecp_cxl_shm_create(path.ptr, data_capacity, max_slots, unlink_existing, &p));
        return .{ .ptr = p.? };
    }

    /// Open an existing region; require_private_mode enforces the 0600 contract.
    pub fn open(path: [:0]const u8, require_private_mode: bool) Error!Region {
        var p: ?*abi.oecp_cxl_region_t = null;
        try check(abi.oecp_cxl_shm_open(path.ptr, require_private_mode, &p));
        return .{ .ptr = p.? };
    }

    /// Unmap + free the handle. The backing fabric file is left for the owner.
    pub fn close(self: *Region) void {
        abi.oecp_cxl_shm_close(self.ptr);
    }

    pub fn header(self: *Region) Error!HeaderInfo {
        var info: HeaderInfo = undefined;
        try check(abi.oecp_cxl_shm_header(self.ptr, &info));
        return info;
    }

    pub fn leaseAcquire(self: *Region, owner_id: u64) Error!void {
        try check(abi.oecp_cxl_shm_lease_acquire(self.ptr, owner_id));
    }

    pub fn leaseRelease(self: *Region, owner_id: u64) Error!void {
        try check(abi.oecp_cxl_shm_lease_release(self.ptr, owner_id));
    }

    /// Publish `payload` under `slot_id`: cache-line aligned base-relative
    /// offset, dirty-line flush barrier, then epoch advance.
    pub fn publish(
        self: *Region,
        owner_id: u64,
        slot_id: u64,
        prefix_hash_lo: u64,
        layer_index: u32,
        token_count: u32,
        payload: []const u8,
    ) Error!SlotInfo {
        var slot: SlotInfo = undefined;
        try check(abi.oecp_cxl_shm_publish(
            self.ptr,
            owner_id,
            slot_id,
            prefix_hash_lo,
            layer_index,
            token_count,
            payload.ptr,
            payload.len,
            &slot,
        ));
        return slot;
    }

    /// Zero-copy view into the mapped region; `bytes` aliases the mmap and is
    /// valid until close(). Validates entry CRC, bounds, alignment, payload CRC.
    pub fn readView(self: *Region, slot_id: u64) Error!struct { info: SlotInfo, bytes: []const u8 } {
        var slot: SlotInfo = undefined;
        var ptr: [*c]const u8 = null;
        try check(abi.oecp_cxl_shm_read_view(self.ptr, slot_id, &slot, &ptr));
        const n: usize = @intCast(slot.payload_len);
        return .{ .info = slot, .bytes = if (n == 0) &.{} else ptr[0..n] };
    }

    /// Clear all slots and zero the data arena (cross-request state-leak guard).
    pub fn reset(self: *Region, owner_id: u64) Error!void {
        try check(abi.oecp_cxl_shm_reset(self.ptr, owner_id));
    }
};

fn testPath(buf: []u8, name: []const u8) ![:0]const u8 {
    var tbuf: [256]u8 = undefined;
    const dir = os.tempDir(&tbuf);
    return std.fmt.bufPrintSentinel(buf, "{s}/oecp-bridge-{s}-{d}.shm", .{ dir, name, os.getpid() }, 0);
}

test "cxl_shm round trip: writer publishes, reader views zero-copy" {
    if (!supported) return error.SkipZigTest;
    var pbuf: [512]u8 = undefined;
    const path = try testPath(&pbuf, "roundtrip");
    defer std.Io.Dir.deleteFileAbsolute(std.testing.io, path) catch {};

    var writer = try Region.create(path, 8192, 8, true);
    defer writer.close();
    const payload = "OECP-1 cxl_shm zero-copy KV block payload 0123456789";
    const wslot = try writer.publish(101, 1, 0xCAFEBABE, 3, 128, payload);
    try std.testing.expectEqual(@as(u64, 1), wslot.slot_id);
    try std.testing.expectEqual(@as(u64, 1), wslot.epoch);

    var reader = try Region.open(path, true);
    defer reader.close();
    const h = try reader.header();
    try std.testing.expectEqual(@as(u32, abi.OECP_CXL_VERSION), h.version);
    try std.testing.expectEqual(@as(u64, 1), h.publish_epoch);
    try std.testing.expectEqual(@as(u64, 1), h.active_slots);

    const view = try reader.readView(1);
    try std.testing.expectEqual(@as(u64, 0xCAFEBABE), view.info.prefix_hash_lo);
    try std.testing.expectEqual(@as(u32, 3), view.info.layer_index);
    try std.testing.expectEqual(@as(u32, 128), view.info.token_count);
    try std.testing.expectEqual(abi.OECP_CXL_SLOT_VALID | abi.OECP_CXL_SLOT_SEALED, view.info.state_flags);
    try std.testing.expectEqualStrings(payload, view.bytes);
}

test "cxl_shm fabric lease excludes other owners until released" {
    if (!supported) return error.SkipZigTest;
    var pbuf: [512]u8 = undefined;
    const path = try testPath(&pbuf, "lease");
    defer std.Io.Dir.deleteFileAbsolute(std.testing.io, path) catch {};

    var writer = try Region.create(path, 4096, 4, true);
    defer writer.close();
    var reader = try Region.open(path, true);
    defer reader.close();

    try writer.leaseAcquire(101);
    try std.testing.expectError(error.Busy, reader.leaseAcquire(202));
    try std.testing.expectError(error.Busy, reader.publish(202, 2, 0, 0, 0, "x"));
    try writer.leaseRelease(101);
    const slot = try reader.publish(202, 2, 0, 0, 0, "x");
    try std.testing.expectEqual(@as(u64, 1), slot.epoch);
}

test "cxl_shm capacity bound and reset reclaim the arena" {
    if (!supported) return error.SkipZigTest;
    var pbuf: [512]u8 = undefined;
    const path = try testPath(&pbuf, "reset");
    defer std.Io.Dir.deleteFileAbsolute(std.testing.io, path) catch {};

    var writer = try Region.create(path, 4096, 4, true);
    defer writer.close();
    var huge: [8192]u8 = @splat(0xAB);
    try std.testing.expectError(error.Capacity, writer.publish(1, 1, 0, 0, 0, &huge));
    _ = try writer.publish(1, 1, 0, 0, 0, "abc");
    try writer.reset(1);
    const h = try writer.header();
    try std.testing.expectEqual(@as(u64, 0), h.active_slots);
    try std.testing.expectEqual(@as(u64, 0), h.write_cursor);
    try std.testing.expectError(error.InvalidArg, writer.readView(1));
}
