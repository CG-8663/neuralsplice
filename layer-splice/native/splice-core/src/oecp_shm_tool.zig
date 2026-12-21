// oecp_shm_tool.zig — CLI helper for cross-process C99 <-> Zig <-> Python
// cxl_shm round-trip parity tests. One JSON object per invocation on stdout;
// {"ok":false,...} plus exit(1) on transport errors so tests can assert BUSY.
const std = @import("std");
const os = @import("os_compat.zig");
const cxl = @import("oecp_shm_bridge.zig");

fn hexEncode(alloc: std.mem.Allocator, bytes: []const u8) ![]u8 {
    const charset = "0123456789abcdef";
    const out = try alloc.alloc(u8, bytes.len * 2);
    for (bytes, 0..) |b, i| {
        out[i * 2] = charset[b >> 4];
        out[i * 2 + 1] = charset[b & 15];
    }
    return out;
}

fn hexDecode(alloc: std.mem.Allocator, text: []const u8) ![]u8 {
    if (text.len % 2 != 0) return error.BadHex;
    const out = try alloc.alloc(u8, text.len / 2);
    errdefer alloc.free(out);
    _ = try std.fmt.hexToBytes(out, text);
    return out;
}

fn writeLine(bytes: []const u8) void {
    os.FileHandle.stdout().writeAll(bytes) catch {};
    os.FileHandle.stdout().writeAll("\n") catch {};
}

fn failOut(comptime fmt: []const u8, args: anytype) void {
    var buf: [512]u8 = undefined;
    const msg = std.fmt.bufPrint(&buf, fmt, args) catch return;
    writeLine(msg);
    std.process.exit(1);
}

fn failErr(e: cxl.Error) void {
    failOut("{{\"ok\":false,\"error\":\"{s}\"}}", .{@errorName(e)});
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    var args_list = try os.ArgsList.init(alloc, init.minimal.args);
    defer args_list.deinit();
    const args = args_list.items;

    if (args.len < 3) {
        std.debug.print("usage: oecp-shm-tool <create|open|publish|read|header|lease|reset> <shm_path> ...\n", .{});
        return error.BadArgs;
    }
    const cmd = args[1];
    const path = try alloc.dupeSentinel(u8, args[2], 0);
    defer alloc.free(path);
    var buf: [1024]u8 = undefined;

    if (std.mem.eql(u8, cmd, "create")) {
        if (args.len < 4) return error.BadArgs;
        const cap = try std.fmt.parseInt(u64, args[3], 10);
        const slots: u32 = if (args.len >= 5) try std.fmt.parseInt(u32, args[4], 10) else 32;
        var r = cxl.Region.create(path, cap, slots, true) catch |e| return failErr(e);
        defer r.close();
        const h = r.header() catch |e| return failErr(e);
        const msg = std.fmt.bufPrint(&buf, "{{\"ok\":true,\"cmd\":\"create\",\"region_size\":{d},\"data_offset\":{d},\"data_capacity\":{d},\"max_slots\":{d}}}\n", .{ h.region_size, h.data_offset, h.data_capacity, h.max_slots }) catch return;
        writeLine(msg);
        return;
    }

    if (std.mem.eql(u8, cmd, "publish")) {
        // publish <path> <owner_id> <slot_id> <hex_payload> [prefix_hash_lo layer_index token_count]
        if (args.len < 6) return error.BadArgs;
        const owner = try std.fmt.parseInt(u64, args[3], 10);
        const slot_id = try std.fmt.parseInt(u64, args[4], 10);
        const payload = try hexDecode(alloc, args[5]);
        defer alloc.free(payload);
        const ph: u64 = if (args.len >= 7) try std.fmt.parseInt(u64, args[6], 0) else 0;
        const layer: u32 = if (args.len >= 8) try std.fmt.parseInt(u32, args[7], 10) else 0;
        const toks: u32 = if (args.len >= 9) try std.fmt.parseInt(u32, args[8], 10) else 0;
        var r = cxl.Region.open(path, true) catch |e| return failErr(e);
        defer r.close();
        const s = r.publish(owner, slot_id, ph, layer, toks, payload) catch |e| return failErr(e);
        const msg = std.fmt.bufPrint(&buf, "{{\"ok\":true,\"cmd\":\"publish\",\"slot_id\":{d},\"epoch\":{d},\"data_offset\":{d},\"payload_len\":{d},\"payload_crc32\":{d},\"state_flags\":{d},\"prefix_hash_lo\":{d},\"layer_index\":{d},\"token_count\":{d}}}\n", .{ s.slot_id, s.epoch, s.data_offset, s.payload_len, s.payload_crc32, s.state_flags, s.prefix_hash_lo, s.layer_index, s.token_count }) catch return;
        writeLine(msg);
        return;
    }

    if (std.mem.eql(u8, cmd, "read")) {
        if (args.len < 4) return error.BadArgs;
        const slot_id = try std.fmt.parseInt(u64, args[3], 10);
        var r = cxl.Region.open(path, true) catch |e| return failErr(e);
        defer r.close();
        const view = r.readView(slot_id) catch |e| return failErr(e);
        const hex = try hexEncode(alloc, view.bytes);
        defer alloc.free(hex);
        const msg = try std.fmt.allocPrint(alloc, "{{\"ok\":true,\"cmd\":\"read\",\"slot_id\":{d},\"prefix_hash_lo\":{d},\"epoch\":{d},\"payload_len\":{d},\"payload_crc32\":{d},\"state_flags\":{d},\"layer_index\":{d},\"token_count\":{d},\"payload_hex\":\"{s}\"}}\n", .{ view.info.slot_id, view.info.prefix_hash_lo, view.info.epoch, view.info.payload_len, view.info.payload_crc32, view.info.state_flags, view.info.layer_index, view.info.token_count, hex });
        defer alloc.free(msg);
        writeLine(msg);
        return;
    }

    if (std.mem.eql(u8, cmd, "header")) {
        var r = cxl.Region.open(path, true) catch |e| return failErr(e);
        defer r.close();
        const h = r.header() catch |e| return failErr(e);
        const msg = std.fmt.bufPrint(&buf, "{{\"ok\":true,\"cmd\":\"header\",\"version\":{d},\"cache_line_bytes\":{d},\"max_slots\":{d},\"region_size\":{d},\"dir_offset\":{d},\"data_offset\":{d},\"data_capacity\":{d},\"publish_epoch\":{d},\"fabric_lease_owner\":{d},\"write_cursor\":{d},\"active_slots\":{d}}}\n", .{ h.version, h.cache_line_bytes, h.max_slots, h.region_size, h.dir_offset, h.data_offset, h.data_capacity, h.publish_epoch, h.fabric_lease_owner, h.write_cursor, h.active_slots }) catch return;
        writeLine(msg);
        return;
    }

    if (std.mem.eql(u8, cmd, "lease")) {
        // lease <path> <acquire|release> <owner_id>
        if (args.len < 5) return error.BadArgs;
        const owner = try std.fmt.parseInt(u64, args[4], 10);
        var r = cxl.Region.open(path, true) catch |e| return failErr(e);
        defer r.close();
        if (std.mem.eql(u8, args[3], "acquire")) {
            r.leaseAcquire(owner) catch |e| return failErr(e);
        } else if (std.mem.eql(u8, args[3], "release")) {
            r.leaseRelease(owner) catch |e| return failErr(e);
        } else return error.BadArgs;
        const msg = std.fmt.bufPrint(&buf, "{{\"ok\":true,\"cmd\":\"lease\",\"op\":\"{s}\",\"owner\":{d}}}\n", .{ args[3], owner }) catch return;
        writeLine(msg);
        return;
    }

    if (std.mem.eql(u8, cmd, "reset")) {
        if (args.len < 4) return error.BadArgs;
        const owner = try std.fmt.parseInt(u64, args[3], 10);
        var r = cxl.Region.open(path, true) catch |e| return failErr(e);
        defer r.close();
        r.reset(owner) catch |e| return failErr(e);
        writeLine("{\"ok\":true,\"cmd\":\"reset\"}\n");
        return;
    }

    std.debug.print("oecp-shm-tool: unknown command {s}\n", .{cmd});
    return error.BadArgs;
}
