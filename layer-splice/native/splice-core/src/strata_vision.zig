//! Local Strata vision handoff: image parts only, verbatim relay to a loopback
//! OpenAI chat endpoint. Text chat stays on the managed door; video/audio error.

const std = @import("std");

pub const MultimodalKind = enum {
    text_only,
    image,
    unsupported_media,
};

pub const VisionError = error{
    VisionNotConfigured,
    BadVisionUrl,
    RemoteVisionUrl,
    VisionRecursion,
    VisionRelayFailed,
    OutOfMemory,
    WriteFailed,
};

fn hostComponent(uri: std.Uri) ?[]const u8 {
    const host = uri.host orelse return null;
    return switch (host) {
        .raw, .percent_encoded => |s| s,
    };
}

fn isLoopbackHost(host: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(host, "localhost")) return true;
    if (std.mem.eql(u8, host, "127.0.0.1")) return true;
    return std.mem.eql(u8, host, "[::1]") or std.mem.eql(u8, host, "::1");
}

fn effectivePort(uri: std.Uri) u16 {
    if (uri.port) |p| return p;
    return if (std.mem.eql(u8, uri.scheme, "https")) 443 else 80;
}

pub fn isLoopbackBase(base: []const u8) bool {
    validateLocalBase(base) catch return false;
    return true;
}

pub fn validateLocalBase(base: []const u8) VisionError!void {
    if (base.len == 0) return error.BadVisionUrl;
    const uri = std.Uri.parse(base) catch return error.BadVisionUrl;
    if (!std.mem.eql(u8, uri.scheme, "http") and !std.mem.eql(u8, uri.scheme, "https")) return error.BadVisionUrl;
    if (uri.user != null or uri.password != null or uri.query != null or uri.fragment != null) return error.BadVisionUrl;
    const host = hostComponent(uri) orelse return error.BadVisionUrl;
    if (!isLoopbackHost(host)) return error.RemoteVisionUrl;
}

pub fn validateVisionTarget(base: []const u8, door_host: []const u8, door_port: u16) VisionError!void {
    try validateLocalBase(base);
    const uri = std.Uri.parse(base) catch return error.BadVisionUrl;
    const host = hostComponent(uri) orelse return error.BadVisionUrl;
    const up_port = effectivePort(uri);
    if (!isLoopbackHost(host)) return error.RemoteVisionUrl;
    const door_loopback = isLoopbackHost(door_host) or std.mem.eql(u8, door_host, "0.0.0.0");
    if (door_loopback and up_port == door_port) return error.VisionRecursion;
}

fn partIsUnsupportedMedia(part: std.json.Value) bool {
    if (part != .object) return false;
    const ty = part.object.get("type") orelse return false;
    if (ty != .string) return false;
    const s = ty.string;
    return std.mem.eql(u8, s, "video") or
        std.mem.eql(u8, s, "video_url") or
        std.mem.eql(u8, s, "audio") or
        std.mem.eql(u8, s, "audio_url") or
        std.mem.eql(u8, s, "input_audio") or
        std.mem.eql(u8, s, "input_video");
}

fn partIsImage(part: std.json.Value) bool {
    if (part != .object) return false;
    const ty = part.object.get("type") orelse return false;
    if (ty != .string) return false;
    return std.mem.eql(u8, ty.string, "image_url") or
        std.mem.eql(u8, ty.string, "image") or
        std.mem.eql(u8, ty.string, "input_image");
}

fn messageContentKind(message: std.json.Value) MultimodalKind {
    if (message != .object) return .text_only;
    const content = message.object.get("content") orelse return .text_only;
    if (content != .array) return .text_only;
    var saw_image = false;
    for (content.array.items) |part| {
        if (partIsUnsupportedMedia(part)) return .unsupported_media;
        if (partIsImage(part)) saw_image = true;
    }
    return if (saw_image) .image else .text_only;
}

pub fn classifyMessages(messages: ?std.json.Value) MultimodalKind {
    const msgs = messages orelse return .text_only;
    if (msgs != .array) return .text_only;
    var saw_image = false;
    for (msgs.array.items) |msg| {
        switch (messageContentKind(msg)) {
            .unsupported_media => return .unsupported_media,
            .image => saw_image = true,
            .text_only => {},
        }
    }
    return if (saw_image) .image else .text_only;
}

fn chatCompletionsUrl(alloc: std.mem.Allocator, base: []const u8) ![]const u8 {
    const trimmed = std.mem.trimEnd(u8, base, "/");
    const stripped = if (std.mem.endsWith(u8, trimmed, "/v1"))
        trimmed[0 .. trimmed.len - 3]
    else
        trimmed;
    return std.mem.concat(alloc, u8, &.{ stripped, "/v1/chat/completions" });
}

const FrameRelay = struct {
    down: *std.Io.Writer,
    gpa: std.mem.Allocator,
    done: bool = false,
    feed_buf: std.ArrayList(u8) = .empty,
    max_frame_bytes: usize = 8 * 1024 * 1024,

    fn feed(self: *FrameRelay, bytes: []const u8) !void {
        for (bytes) |c| {
            if (self.done) return;
            if (self.feed_buf.items.len >= self.max_frame_bytes) return error.FrameTooLarge;
            try self.feed_buf.append(self.gpa, c);
            if (c != '\n') continue;
            const frame = self.feed_buf.items;
            if (complete(frame)) try self.flushTail();
        }
    }

    fn complete(frame: []const u8) bool {
        return std.mem.endsWith(u8, frame, "\n\n") or std.mem.endsWith(u8, frame, "\n\r\n");
    }

    fn flushTail(self: *FrameRelay) !void {
        if (self.feed_buf.items.len == 0) return;
        const frame = self.feed_buf.items;
        self.done = std.mem.startsWith(u8, frame, "data:") and
            std.mem.eql(u8, std.mem.trim(u8, frame[5..], " \t\r\n"), "[DONE]");
        try self.down.writeAll(frame);
        if (!complete(frame)) try self.down.writeAll("\n\n");
        try self.down.flush();
        self.feed_buf.clearRetainingCapacity();
    }

    fn deinit(self: *FrameRelay) void {
        self.feed_buf.deinit(self.gpa);
    }
};

fn writeStatus(req: *std.http.Server.Request, status: std.http.Status, body: []const u8) !void {
    try req.respond(body, .{ .status = status, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
}

pub fn handoffVision(
    alloc: std.mem.Allocator,
    io: std.Io,
    vision_base: ?[]const u8,
    door_host: []const u8,
    door_port: u16,
    req: *std.http.Server.Request,
    body: []const u8,
    wants_stream: bool,
) VisionError!void {
    const base = vision_base orelse return error.VisionNotConfigured;
    try validateVisionTarget(base, door_host, door_port);
    const upstream = try chatCompletionsUrl(alloc, base);
    defer alloc.free(upstream);
    try relay(alloc, io, req, upstream, body, wants_stream);
}

fn relay(alloc: std.mem.Allocator, io: std.Io, req: *std.http.Server.Request, upstream_url: []const u8, body: []const u8, stream: bool) VisionError!void {
    var client: std.http.Client = .{ .io = io, .allocator = alloc };
    defer client.deinit();

    const uri = std.Uri.parse(upstream_url) catch return error.BadVisionUrl;
    var up_req = client.request(.POST, uri, .{
        .headers = .{
            .content_type = .{ .override = "application/json" },
            .accept_encoding = .{ .override = "identity" },
        },
        .redirect_behavior = .not_allowed,
        .keep_alive = false,
    }) catch return error.VisionRelayFailed;
    defer up_req.deinit();
    const body_mut = try alloc.dupe(u8, body);
    defer alloc.free(body_mut);
    up_req.sendBodyComplete(body_mut) catch return error.VisionRelayFailed;
    var resp = up_req.receiveHead(&.{}) catch return error.VisionRelayFailed;
    var transfer_buffer: [16 * 1024]u8 = undefined;
    const up_reader = resp.reader(&transfer_buffer);

    if (!stream or resp.head.status.class() != .success) {
        const limit: usize = if (resp.head.status.class() == .success) 32 << 20 else 1 << 20;
        const reply = up_reader.allocRemaining(alloc, .limited(limit)) catch return error.VisionRelayFailed;
        const ct = resp.head.content_type;
        var extra = [_]std.http.Header{.{ .name = "content-type", .value = ct orelse "application/json" }};
        req.respond(reply, .{ .status = resp.head.status, .extra_headers = &extra }) catch return error.VisionRelayFailed;
        return;
    }

    var sbuf: [8 * 1024]u8 = undefined;
    var bw = req.respondStreaming(&sbuf, .{ .respond_options = .{
        .extra_headers = &.{
            .{ .name = "content-type", .value = "text/event-stream" },
            .{ .name = "cache-control", .value = "no-cache" },
        },
    } }) catch return error.VisionRelayFailed;
    var frame_relay = FrameRelay{ .down = &bw.writer, .gpa = alloc };
    defer frame_relay.deinit();
    var fed = false;
    var stream_err: ?[]const u8 = null;
    while (!frame_relay.done) {
        up_reader.fill(1) catch |err| switch (err) {
            error.EndOfStream => {
                try frame_relay.flushTail();
                if (!fed) {
                    stream_err = "upstream closed without frames";
                } else if (!frame_relay.done) {
                    stream_err = "upstream closed before [DONE]";
                }
                break;
            },
            error.ReadFailed => {
                stream_err = "strata vision relay read failed";
                break;
            },
        };
        fed = true;
        frame_relay.feed(up_reader.buffered()) catch {
            stream_err = "upstream frame exceeded relay bound";
            break;
        };
        up_reader.tossBuffered();
        bw.flush() catch return error.VisionRelayFailed;
    }
    if (stream_err) |msg| {
        bw.writer.print("data: {{\"error\":{{\"message\":\"{s}\"}}}}\n\n", .{msg}) catch return error.VisionRelayFailed;
    }
    bw.end() catch return error.VisionRelayFailed;
}

test "classifyMessages distinguishes text, image, and video" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const text_root = try std.json.parseFromSliceLeaky(std.json.Value, alloc, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
    try std.testing.expectEqual(MultimodalKind.text_only, classifyMessages(text_root.object.get("messages")));
    const img_root = try std.json.parseFromSliceLeaky(std.json.Value, alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:x\"}}]}]}", .{});
    try std.testing.expectEqual(MultimodalKind.image, classifyMessages(img_root.object.get("messages")));
    const vid_root = try std.json.parseFromSliceLeaky(std.json.Value, alloc,
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"url\":\"file://x\"}}]}]}", .{});
    try std.testing.expectEqual(MultimodalKind.unsupported_media, classifyMessages(vid_root.object.get("messages")));
}

test "vision target rejects recursion and credentials" {
    try validateVisionTarget("http://127.0.0.1:18093", "127.0.0.1", 18092);
    try std.testing.expectError(error.VisionRecursion, validateVisionTarget("http://127.0.0.1:18092", "127.0.0.1", 18092));
    try std.testing.expectError(error.BadVisionUrl, validateLocalBase("http://user:pass@127.0.0.1:9"));
    try std.testing.expectError(error.RemoteVisionUrl, validateLocalBase("http://192.0.2.1:1"));
}
