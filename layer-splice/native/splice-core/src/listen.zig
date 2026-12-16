//! The one way a splice door takes its port.
const std = @import("std");

/// Listen on `addr`, refusing a port another process already serves.
/// std's `reuse_address` sets SO_REUSEPORT beside SO_REUSEADDR, so two doors
/// would both bind the port and the kernel would split requests between a
/// stale route and the new one, with no error on either side.
/// shortcut: probe-then-bind races two doors started in the same instant;
/// bind a raw SO_REUSEADDR-only socket if a supervisor ever starts doors in parallel.
pub fn listenFree(io: std.Io, addr: *const std.Io.net.IpAddress) !std.Io.net.Server {
    if (addr.connect(io, .{ .mode = .stream })) |stream| {
        stream.close(io);
        return error.AddressInUse;
    } else |_| {}
    return addr.listen(io, .{ .reuse_address = true });
}

/// A TCP port from a command line: 1..65535, or null. A door never falls back
/// to another port, because the caller has already told the user which one.
pub fn parsePort(text: []const u8) ?u16 {
    const port = std.fmt.parseInt(u16, text, 10) catch return null;
    return if (port == 0) null else port;
}

test "a served port is refused, not shared" {
    const io = std.testing.io;
    const any = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var first = try any.listen(io, .{ .reuse_address = true });
    defer first.deinit(io);
    try std.testing.expectError(error.AddressInUse, listenFree(io, &first.socket.address));
}

test "a free port is taken" {
    const io = std.testing.io;
    const any = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var probe = try any.listen(io, .{ .reuse_address = true });
    const addr = probe.socket.address;
    probe.deinit(io);
    var server = try listenFree(io, &addr);
    server.deinit(io);
}

test "a port is 1..65535 and nothing else" {
    try std.testing.expectEqual(@as(?u16, 18092), parsePort("18092"));
    for ([_][]const u8{ "99999", "0", "-1", "abc", "" }) |bad| try std.testing.expectEqual(@as(?u16, null), parsePort(bad));
}
