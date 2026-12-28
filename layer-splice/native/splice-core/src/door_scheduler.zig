//! Per-engine admission control, priority queueing, single-flight prefix warmup,
//! and zero-DOM single-pass request body inspection for `splice-engine-door`.
//!
//! Designed for local continuous-batching backends (notably MLX-LM on Apple
//! Silicon Linux Vulkan behind port 18092 -> 18082) where:
//! - Sending 4x32K prompts simultaneously exceeds KV memory (`generation_failed`),
//!   while 2x32K succeeds cleanly at full batched throughput;
//! - Unordered concurrent arrival starves interactive `X-Darkhorse-Priority`
//!   (`p0/interactive`) and short 4K chats behind heavy 32K/background work;
//! - Cold-cache shared-prefix bursts stampede prefill 4x unless the first
//!   arrival warms the prefix;
//! - Parsing and re-stringifying 128 KB+ JSON bodies twice on the hot path
//!   wastes milliseconds per request.

const std = @import("std");
const os = @import("os_compat.zig");

/// Default per-engine active prompt-token ceiling (80K tokens).
/// Admits 4K/4 (16K) and 32K/2 (~64K-72K) concurrently while gating 32K/4
/// (~128K) to 2 active + 2 queued so KV memory never OOMs. Set to 0 to disable.
pub const DEFAULT_MAX_INFLIGHT_TOKENS: u64 = 81_920;

/// Minimum shared-prefix byte span (~256 tokens) eligible for single-flight
/// prefix warmup. Short prompts skip prefix tracking with zero overhead.
pub const MIN_PREFIX_BYTES: usize = 1024;

/// Number of consecutive clean completions before AIMD gently probes upward
/// after an adaptive overload clamp.
const AIMD_RECOVERY_STREAK: u32 = 8;

pub const Priority = enum(u8) {
    p0 = 0, // p0, p0/interactive, interactive, urgent, high
    p1 = 1, // p1, normal, default (absent)
    p2 = 2, // p2, low
    p3 = 3, // p3, background, batch, idle
};

pub const PrefixWarmupMode = enum(u8) {
    off = 0,
    prefill = 1, // release followers once leader emits first upstream byte/frame
    complete = 2, // release followers once leader finishes (engines caching on completion)
};

pub const SchedulerConfig = struct {
    /// Max concurrent active requests on this engine. 0 = unlimited.
    max_inflight: u32 = 0,
    /// Max concurrent active estimated prompt tokens. 0 = unlimited.
    max_inflight_tokens: u64 = DEFAULT_MAX_INFLIGHT_TOKENS,
    /// Max concurrent requests in the prefill phase (before first upstream byte).
    /// 0 = unlimited (bounded by max_inflight / max_inflight_tokens).
    max_prefill: u32 = 0,
    /// Single-flight prefix warmup mode for concurrent identical-prefix bursts.
    prefix_warmup: PrefixWarmupMode = .prefill,
    /// Queue wait interval that promotes effective priority by one tier (anti-starvation).
    aging_us: i128 = 5_000_000,
    /// How long a warmed prefix hash stays warm in the LRU ring (default 5 min).
    prefix_warm_ttl_us: i128 = 300_000_000,
};

/// Case-insensitive parser for `X-Darkhorse-Priority`.
pub fn parsePriority(header: ?[]const u8) Priority {
    const raw = header orelse return .p1;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return .p1;
    if (startsWithIgnoreCase(trimmed, "p0") or
        std.ascii.eqlIgnoreCase(trimmed, "interactive") or
        std.ascii.eqlIgnoreCase(trimmed, "urgent") or
        std.ascii.eqlIgnoreCase(trimmed, "high") or
        std.ascii.eqlIgnoreCase(trimmed, "realtime"))
    {
        return .p0;
    }
    if (startsWithIgnoreCase(trimmed, "p1") or
        std.ascii.eqlIgnoreCase(trimmed, "normal") or
        std.ascii.eqlIgnoreCase(trimmed, "default"))
    {
        return .p1;
    }
    if (startsWithIgnoreCase(trimmed, "p2") or
        std.ascii.eqlIgnoreCase(trimmed, "low"))
    {
        return .p2;
    }
    if (startsWithIgnoreCase(trimmed, "p3") or
        std.ascii.eqlIgnoreCase(trimmed, "background") or
        std.ascii.eqlIgnoreCase(trimmed, "batch") or
        std.ascii.eqlIgnoreCase(trimmed, "bulk") or
        std.ascii.eqlIgnoreCase(trimmed, "idle"))
    {
        return .p3;
    }
    return .p1;
}

pub fn parseWarmupMode(text: []const u8) ?PrefixWarmupMode {
    const t = std.mem.trim(u8, text, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(t, "off") or std.ascii.eqlIgnoreCase(t, "false") or std.mem.eql(u8, t, "0")) {
        return .off;
    }
    if (std.ascii.eqlIgnoreCase(t, "prefill") or std.ascii.eqlIgnoreCase(t, "true") or std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "first_byte")) {
        return .prefill;
    }
    if (std.ascii.eqlIgnoreCase(t, "complete") or std.ascii.eqlIgnoreCase(t, "finish")) {
        return .complete;
    }
    return null;
}

fn startsWithIgnoreCase(haystack: []const u8, prefix: []const u8) bool {
    if (haystack.len < prefix.len) return false;
    return std.ascii.eqlIgnoreCase(haystack[0..prefix.len], prefix);
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    const first_lo = std.ascii.toLower(needle[0]);
    const first_hi = std.ascii.toUpper(needle[0]);
    var i: usize = 0;
    const last = haystack.len - needle.len;
    while (i <= last) : (i += 1) {
        const c = haystack[i];
        if (c == first_lo or c == first_hi) {
            if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
        }
    }
    return false;
}

/// Detect upstream OOM / capacity overload errors that are safe to clamp and
/// retry before any bytes are written to the client.
pub fn isOverloadError(status: u16, body: []const u8) bool {
    if (status == 503 or status == 507) return true;
    if (status == 500 or status == 502 or status == 429) {
        return hasOverloadMarker(body);
    }
    return false;
}

/// Detect an overload error emitted as the very first frame of an HTTP 200 SSE stream
/// (e.g. MLX-LM emitting `data: {"error": ... "generation_failed" ...}`).
pub fn isStreamOverloadChunk(chunk: []const u8) bool {
    return hasOverloadMarker(chunk);
}

fn hasOverloadMarker(text: []const u8) bool {
    const markers = [_][]const u8{
        "generation_failed",
        "vk_error_out_of_device_memory",
        "out of memory",
        "insufficient memory",
        "kv cache full",
        "server busy",
        "overloaded",
    };
    for (markers) |m| {
        if (containsIgnoreCase(text, m)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Single-pass zero-DOM JSON validator + request inspector
// ---------------------------------------------------------------------------

pub const RequestMeta = struct {
    is_object: bool = false,
    has_model: bool = false,
    model_raw: []const u8 = "",
    /// Byte span of the model JSON string literal INCLUDING quotes (`"..."`).
    model_quote_start: usize = 0,
    model_quote_end: usize = 0,
    model_has_escapes: bool = false,

    wants_stream: bool = false,
    has_stream_key: bool = false,

    /// BPE-calibrated prompt token estimate (or exact `prompt_token_ids` length).
    est_prompt_tokens: u32 = 1,
    max_tokens: u32 = 0,

    /// Stable FNV-1a 64-bit hash of the shared prompt prefix (0 if shorter than MIN_PREFIX_BYTES).
    prefix_hash: u64 = 0,
    prefix_bytes: usize = 0,
};

pub const InspectError = error{BadJson};

const FNV_OFFSET: u64 = 14695981039346656037;
const FNV_PRIME: u64 = 1099511628211;

fn fnvUpdate(h: u64, data: []const u8) u64 {
    var out = h;
    for (data) |b| {
        out ^= b;
        out *%= FNV_PRIME;
    }
    return out;
}

const Scanner = struct {
    src: []const u8,
    pos: usize = 0,
    depth: u32 = 0,

    const MAX_DEPTH: u32 = 128;

    fn skipWs(self: *Scanner) void {
        while (self.pos < self.src.len) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\r', '\n' => self.pos += 1,
                else => return,
            }
        }
    }

    const StrSpan = struct {
        quote_start: usize,
        quote_end: usize,
        raw: []const u8,
        has_escapes: bool,
    };

    fn scanString(self: *Scanner) InspectError!StrSpan {
        if (self.pos >= self.src.len or self.src[self.pos] != '"') return error.BadJson;
        const qstart = self.pos;
        self.pos += 1;
        const content_start = self.pos;
        var has_escapes = false;
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == '"') {
                const content_end = self.pos;
                self.pos += 1;
                return .{
                    .quote_start = qstart,
                    .quote_end = self.pos,
                    .raw = self.src[content_start..content_end],
                    .has_escapes = has_escapes,
                };
            }
            if (c == '\\') {
                has_escapes = true;
                self.pos += 1;
                if (self.pos >= self.src.len) return error.BadJson;
                const esc = self.src[self.pos];
                switch (esc) {
                    '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => self.pos += 1,
                    'u' => {
                        if (self.pos + 5 > self.src.len) return error.BadJson;
                        for (self.src[self.pos + 1 .. self.pos + 5]) |hex| {
                            if (!std.ascii.isHex(hex)) return error.BadJson;
                        }
                        self.pos += 5;
                    },
                    else => return error.BadJson,
                }
            } else if (c < 0x20) {
                return error.BadJson;
            } else {
                self.pos += 1;
            }
        }
        return error.BadJson;
    }

    fn scanNumber(self: *Scanner) InspectError![]const u8 {
        const start = self.pos;
        if (self.pos < self.src.len and self.src[self.pos] == '-') self.pos += 1;
        if (self.pos >= self.src.len) return error.BadJson;
        if (self.src[self.pos] == '0') {
            self.pos += 1;
        } else if (self.src[self.pos] >= '1' and self.src[self.pos] <= '9') {
            self.pos += 1;
            while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') {
                self.pos += 1;
            }
        } else {
            return error.BadJson;
        }
        if (self.pos < self.src.len and self.src[self.pos] == '.') {
            self.pos += 1;
            if (self.pos >= self.src.len or self.src[self.pos] < '0' or self.src[self.pos] > '9') {
                return error.BadJson;
            }
            while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') {
                self.pos += 1;
            }
        }
        if (self.pos < self.src.len and (self.src[self.pos] == 'e' or self.src[self.pos] == 'E')) {
            self.pos += 1;
            if (self.pos < self.src.len and (self.src[self.pos] == '+' or self.src[self.pos] == '-')) {
                self.pos += 1;
            }
            if (self.pos >= self.src.len or self.src[self.pos] < '0' or self.src[self.pos] > '9') {
                return error.BadJson;
            }
            while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') {
                self.pos += 1;
            }
        }
        return self.src[start..self.pos];
    }

    fn skipLiteral(self: *Scanner, lit: []const u8) InspectError!void {
        if (self.pos + lit.len > self.src.len or !std.mem.eql(u8, self.src[self.pos .. self.pos + lit.len], lit)) {
            return error.BadJson;
        }
        self.pos += lit.len;
    }

    fn skipValue(self: *Scanner) InspectError!void {
        self.skipWs();
        if (self.pos >= self.src.len) return error.BadJson;
        switch (self.src[self.pos]) {
            '"' => {
                _ = try self.scanString();
            },
            '{' => {
                if (self.depth >= MAX_DEPTH) return error.BadJson;
                self.depth += 1;
                defer self.depth -= 1;
                self.pos += 1;
                self.skipWs();
                if (self.pos < self.src.len and self.src[self.pos] == '}') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    self.skipWs();
                    _ = try self.scanString();
                    self.skipWs();
                    if (self.pos >= self.src.len or self.src[self.pos] != ':') return error.BadJson;
                    self.pos += 1;
                    try self.skipValue();
                    self.skipWs();
                    if (self.pos >= self.src.len) return error.BadJson;
                    if (self.src[self.pos] == '}') {
                        self.pos += 1;
                        return;
                    }
                    if (self.src[self.pos] != ',') return error.BadJson;
                    self.pos += 1;
                }
            },
            '[' => {
                if (self.depth >= MAX_DEPTH) return error.BadJson;
                self.depth += 1;
                defer self.depth -= 1;
                self.pos += 1;
                self.skipWs();
                if (self.pos < self.src.len and self.src[self.pos] == ']') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    try self.skipValue();
                    self.skipWs();
                    if (self.pos >= self.src.len) return error.BadJson;
                    if (self.src[self.pos] == ']') {
                        self.pos += 1;
                        return;
                    }
                    if (self.src[self.pos] != ',') return error.BadJson;
                    self.pos += 1;
                }
            },
            't' => try self.skipLiteral("true"),
            'f' => try self.skipLiteral("false"),
            'n' => try self.skipLiteral("null"),
            '-', '0'...'9' => {
                _ = try self.scanNumber();
            },
            else => return error.BadJson,
        }
    }
};

const TextStats = struct {
    text_bytes: usize = 0,
    word_count: usize = 0,
    image_tokens: usize = 0,
    last_text_slice: []const u8 = "",
};

/// Count text bytes and whitespace-delimited words in a JSON string payload
/// without allocating. Inline `data:image/` payloads contribute a fixed 1024
/// visual tokens instead of inflating text bytes with base64.
fn accumulateTextString(stats: *TextStats, raw: []const u8) void {
    if (std.mem.startsWith(u8, raw, "data:image/")) {
        stats.image_tokens += 1024;
        return;
    }
    if (raw.len == 0) return;
    stats.text_bytes += raw.len;
    stats.last_text_slice = raw;
    stats.word_count += countRawWords(raw);
}

/// scanString rejects literal controls and leaves escapes encoded, so only
/// spaces separate words. Overlap adjacent loads by one byte across blocks.
fn countRawWords(raw: []const u8) usize {
    var count: usize = @intFromBool(raw[0] != ' ');
    var i: usize = 1;
    const lanes = std.simd.suggestVectorLength(u8) orelse 1;
    if (lanes > 1) {
        const V = @Vector(lanes, u8);
        const Mask = @Int(.unsigned, lanes);
        const spaces: V = @splat(' ');
        while (raw.len - i >= lanes) : (i += lanes) {
            const prev: V = raw[i - 1 ..][0..lanes].*;
            const curr: V = raw[i..][0..lanes].*;
            const prev_spaces: Mask = @bitCast(prev == spaces);
            const curr_spaces: Mask = @bitCast(curr == spaces);
            count += @popCount(prev_spaces & ~curr_spaces);
        }
    }
    while (i < raw.len) : (i += 1) {
        count += @intFromBool(raw[i - 1] == ' ' and raw[i] != ' ');
    }
    return count;
}

/// Recursively scan a `messages` value, validating JSON syntax while summing
/// text stats for content/text/arguments strings.
fn scanMessageSubtree(sc: *Scanner, stats: *TextStats, count_strings: bool) InspectError!void {
    sc.skipWs();
    if (sc.pos >= sc.src.len) return error.BadJson;
    switch (sc.src[sc.pos]) {
        '"' => {
            const s = try sc.scanString();
            if (count_strings) accumulateTextString(stats, s.raw);
        },
        '{' => {
            if (sc.depth >= Scanner.MAX_DEPTH) return error.BadJson;
            sc.depth += 1;
            defer sc.depth -= 1;
            sc.pos += 1;
            sc.skipWs();
            if (sc.pos < sc.src.len and sc.src[sc.pos] == '}') {
                sc.pos += 1;
                return;
            }
            while (true) {
                sc.skipWs();
                const k = try sc.scanString();
                sc.skipWs();
                if (sc.pos >= sc.src.len or sc.src[sc.pos] != ':') return error.BadJson;
                sc.pos += 1;
                const child_counts = count_strings or
                    std.mem.eql(u8, k.raw, "content") or
                    std.mem.eql(u8, k.raw, "text") or
                    std.mem.eql(u8, k.raw, "arguments") or
                    std.mem.eql(u8, k.raw, "reasoning_content");
                try scanMessageSubtree(sc, stats, child_counts);
                sc.skipWs();
                if (sc.pos >= sc.src.len) return error.BadJson;
                if (sc.src[sc.pos] == '}') {
                    sc.pos += 1;
                    return;
                }
                if (sc.src[sc.pos] != ',') return error.BadJson;
                sc.pos += 1;
            }
        },
        '[' => {
            if (sc.depth >= Scanner.MAX_DEPTH) return error.BadJson;
            sc.depth += 1;
            defer sc.depth -= 1;
            sc.pos += 1;
            sc.skipWs();
            if (sc.pos < sc.src.len and sc.src[sc.pos] == ']') {
                sc.pos += 1;
                return;
            }
            while (true) {
                try scanMessageSubtree(sc, stats, count_strings);
                sc.skipWs();
                if (sc.pos >= sc.src.len) return error.BadJson;
                if (sc.src[sc.pos] == ']') {
                    sc.pos += 1;
                    return;
                }
                if (sc.src[sc.pos] != ',') return error.BadJson;
                sc.pos += 1;
            }
        },
        't' => try sc.skipLiteral("true"),
        'f' => try sc.skipLiteral("false"),
        'n' => try sc.skipLiteral("null"),
        '-', '0'...'9' => {
            _ = try sc.scanNumber();
        },
        else => return error.BadJson,
    }
}

/// Validate JSON syntax and extract routing, admission-budget, and shared-prefix
/// metadata in a single zero-allocation linear pass over `body`.
pub fn inspectRequestBody(body: []const u8) InspectError!RequestMeta {
    var sc = Scanner{ .src = body };
    sc.skipWs();
    if (sc.pos >= body.len) return error.BadJson;

    var meta = RequestMeta{};
    if (body[sc.pos] != '{') {
        try sc.skipValue();
        sc.skipWs();
        if (sc.pos != body.len) return error.BadJson;
        return meta;
    }

    meta.is_object = true;
    sc.depth = 1;
    sc.pos += 1;
    sc.skipWs();

    var text_stats = TextStats{};
    var exact_prompt_tokens: ?u32 = null;
    var tools_bytes: usize = 0;
    var has_max_completion_tokens = false;

    // Prefix tracking across messages or single prompt.
    var msg_count: usize = 0;
    var msg_array_content_start: usize = 0;
    var last_msg_start: usize = 0;
    var prompt_str: []const u8 = "";

    if (sc.pos < body.len and body[sc.pos] == '}') {
        sc.pos += 1;
    } else {
        while (true) {
            sc.skipWs();
            const key = try sc.scanString();
            sc.skipWs();
            if (sc.pos >= body.len or body[sc.pos] != ':') return error.BadJson;
            sc.pos += 1;
            sc.skipWs();
            if (sc.pos >= body.len) return error.BadJson;

            if (!key.has_escapes and std.mem.eql(u8, key.raw, "model")) {
                if (body[sc.pos] == '"') {
                    const v = try sc.scanString();
                    meta.has_model = true;
                    meta.model_raw = v.raw;
                    meta.model_quote_start = v.quote_start;
                    meta.model_quote_end = v.quote_end;
                    meta.model_has_escapes = v.has_escapes;
                } else {
                    try sc.skipValue();
                }
            } else if (!key.has_escapes and std.mem.eql(u8, key.raw, "stream")) {
                meta.has_stream_key = true;
                if (body[sc.pos] == 't') {
                    try sc.skipLiteral("true");
                    meta.wants_stream = true;
                } else if (body[sc.pos] == 'f') {
                    try sc.skipLiteral("false");
                    meta.wants_stream = false;
                } else {
                    try sc.skipValue();
                    meta.wants_stream = false;
                }
            } else if (!key.has_escapes and std.mem.eql(u8, key.raw, "max_completion_tokens")) {
                if (body[sc.pos] >= '0' and body[sc.pos] <= '9') {
                    const num = try sc.scanNumber();
                    if (std.fmt.parseInt(u32, num, 10)) |n| {
                        meta.max_tokens = n;
                        has_max_completion_tokens = true;
                    } else |_| {}
                } else {
                    try sc.skipValue();
                }
            } else if (!key.has_escapes and std.mem.eql(u8, key.raw, "max_tokens")) {
                if (body[sc.pos] >= '0' and body[sc.pos] <= '9') {
                    const num = try sc.scanNumber();
                    if (!has_max_completion_tokens) {
                        if (std.fmt.parseInt(u32, num, 10)) |n| meta.max_tokens = n else |_| {}
                    }
                } else {
                    try sc.skipValue();
                }
            } else if (!key.has_escapes and std.mem.eql(u8, key.raw, "prompt_token_ids")) {
                if (body[sc.pos] == '[') {
                    sc.pos += 1;
                    sc.skipWs();
                    var count: u32 = 0;
                    if (sc.pos < body.len and body[sc.pos] == ']') {
                        sc.pos += 1;
                    } else {
                        while (true) {
                            try sc.skipValue();
                            count +|= 1;
                            sc.skipWs();
                            if (sc.pos >= body.len) return error.BadJson;
                            if (body[sc.pos] == ']') {
                                sc.pos += 1;
                                break;
                            }
                            if (body[sc.pos] != ',') return error.BadJson;
                            sc.pos += 1;
                        }
                    }
                    exact_prompt_tokens = count;
                } else {
                    try sc.skipValue();
                }
            } else if (!key.has_escapes and std.mem.eql(u8, key.raw, "prompt")) {
                if (body[sc.pos] == '"') {
                    const v = try sc.scanString();
                    prompt_str = v.raw;
                    accumulateTextString(&text_stats, v.raw);
                } else if (body[sc.pos] == '[') {
                    sc.pos += 1;
                    sc.skipWs();
                    var count: u32 = 0;
                    var all_ints = true;
                    if (sc.pos < body.len and body[sc.pos] == ']') {
                        sc.pos += 1;
                    } else {
                        while (true) {
                            sc.skipWs();
                            if (sc.pos >= body.len) return error.BadJson;
                            if (body[sc.pos] == '"') {
                                all_ints = false;
                                const s = try sc.scanString();
                                accumulateTextString(&text_stats, s.raw);
                            } else {
                                if (body[sc.pos] < '0' or body[sc.pos] > '9') all_ints = false;
                                try sc.skipValue();
                            }
                            count +|= 1;
                            sc.skipWs();
                            if (sc.pos >= body.len) return error.BadJson;
                            if (body[sc.pos] == ']') {
                                sc.pos += 1;
                                break;
                            }
                            if (body[sc.pos] != ',') return error.BadJson;
                            sc.pos += 1;
                        }
                    }
                    if (all_ints and count > 0 and exact_prompt_tokens == null) {
                        exact_prompt_tokens = count;
                    }
                } else {
                    try sc.skipValue();
                }
            } else if (!key.has_escapes and std.mem.eql(u8, key.raw, "messages")) {
                if (body[sc.pos] == '[') {
                    sc.pos += 1;
                    sc.skipWs();
                    msg_array_content_start = sc.pos;
                    if (sc.pos < body.len and body[sc.pos] == ']') {
                        sc.pos += 1;
                    } else {
                        while (true) {
                            sc.skipWs();
                            last_msg_start = sc.pos;
                            msg_count += 1;
                            try scanMessageSubtree(&sc, &text_stats, false);
                            sc.skipWs();
                            if (sc.pos >= body.len) return error.BadJson;
                            if (body[sc.pos] == ']') {
                                sc.pos += 1;
                                break;
                            }
                            if (body[sc.pos] != ',') return error.BadJson;
                            sc.pos += 1;
                        }
                    }
                } else {
                    try sc.skipValue();
                }
            } else if (!key.has_escapes and std.mem.eql(u8, key.raw, "tools")) {
                const tstart = sc.pos;
                try sc.skipValue();
                tools_bytes += sc.pos - tstart;
            } else {
                try sc.skipValue();
            }

            sc.skipWs();
            if (sc.pos >= body.len) return error.BadJson;
            if (body[sc.pos] == '}') {
                sc.pos += 1;
                break;
            }
            if (body[sc.pos] != ',') return error.BadJson;
            sc.pos += 1;
        }
    }

    sc.skipWs();
    if (sc.pos != body.len) return error.BadJson;

    // Estimate prompt tokens.
    if (exact_prompt_tokens) |exact| {
        meta.est_prompt_tokens = @max(@as(u32, 1), exact);
    } else {
        const by_bytes = (text_stats.text_bytes + 3) / 4;
        const by_words = text_stats.word_count;
        const text_est = @max(by_bytes, by_words);
        const tools_est = tools_bytes / 4;
        const total = text_est + text_stats.image_tokens + tools_est;
        meta.est_prompt_tokens = @intCast(@min(@as(usize, std.math.maxInt(u32)), @max(@as(usize, 1), total)));
    }

    // Compute stable shared-prefix fingerprint for single-flight warmup.
    if (msg_count >= 2 and last_msg_start > msg_array_content_start) {
        const prior = body[msg_array_content_start..last_msg_start];
        if (prior.len >= MIN_PREFIX_BYTES) {
            meta.prefix_hash = nonZeroHash(fnvUpdate(FNV_OFFSET, prior));
            meta.prefix_bytes = prior.len;
        } else if (text_stats.last_text_slice.len >= MIN_PREFIX_BYTES) {
            const win = prefixWindow(text_stats.last_text_slice.len);
            var h = fnvUpdate(FNV_OFFSET, prior);
            h = fnvUpdate(h, text_stats.last_text_slice[0..win]);
            meta.prefix_hash = nonZeroHash(h);
            meta.prefix_bytes = prior.len + win;
        }
    } else {
        const single = if (prompt_str.len > 0) prompt_str else text_stats.last_text_slice;
        if (single.len >= MIN_PREFIX_BYTES) {
            const win = prefixWindow(single.len);
            meta.prefix_hash = nonZeroHash(fnvUpdate(FNV_OFFSET, single[0..win]));
            meta.prefix_bytes = win;
        }
    }

    return meta;
}

fn prefixWindow(len: usize) usize {
    if (len >= 4096) return 2048;
    return MIN_PREFIX_BYTES;
}

fn nonZeroHash(h: u64) u64 {
    return if (h == 0) 1 else h;
}

/// Fast zero-DOM model rewrite when `default_body_fields == null` and the
/// caller used a route alias (e.g. `darkhorse/assistant` -> `swift-g32`).
/// Copies the raw JSON bytes verbatim around the `"model"` string span.
pub fn spliceModelFast(
    alloc: std.mem.Allocator,
    body: []const u8,
    meta: RequestMeta,
    wire_model: []const u8,
) ![]u8 {
    var out = std.Io.Writer.Allocating.init(alloc);
    errdefer out.deinit();
    try out.writer.writeAll(body[0..meta.model_quote_start]);
    try out.writer.print("{f}", .{std.json.fmt(wire_model, .{})});
    try out.writer.writeAll(body[meta.model_quote_end..]);
    return out.toOwnedSlice();
}

// ---------------------------------------------------------------------------
// Per-Engine Priority + Token-Budget + Prefix-Warmup Admission Scheduler
// ---------------------------------------------------------------------------

pub const AdmitRequest = struct {
    priority: Priority = .p1,
    est_tokens: u32 = 1,
    prefix_hash: u64 = 0,
    is_retry: bool = false,
};

pub const Lease = struct {
    est_tokens: u32 = 0,
    prefix_hash: u64 = 0,
    is_prefix_leader: bool = false,
    prefill_held: bool = false,
    /// Snapshot of total active requests & tokens at the instant this lease
    /// was admitted (used by adaptive overload clamping).
    active_at_dispatch: u32 = 1,
    tokens_at_dispatch: u64 = 0,
    queue_wait_us: i128 = 0,
};

pub const StatsSnapshot = struct {
    active: u32,
    active_tokens: u64,
    prefilling: u32,
    queued: u32,
    max_inflight: u32,
    max_inflight_tokens: u64,
    effective_max_tokens: u64,
    max_prefill: u32,
    admitted_total: u64,
    queued_total: u64,
    retries_total: u64,
    overload_clamps: u64,
    prefix_waits_total: u64,
};

const Waiter = struct {
    req: AdmitRequest,
    seq: u64,
    enqueued_us: i128,
    granted: bool = false,
    lease: Lease = .{},
    prev: ?*Waiter = null,
    next: ?*Waiter = null,
};

const WarmPrefixEntry = struct {
    hash: u64 = 0,
    warmed_at_us: i128 = 0,
};

const MAX_WARM_PREFIXES: usize = 64;
const MAX_WARMING_PREFIXES: usize = 32;

pub const EngineScheduler = struct {
    cfg: SchedulerConfig = .{},
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,

    active_count: u32 = 0,
    active_tokens: u64 = 0,
    prefilling_count: u32 = 0,
    queued_count: u32 = 0,
    next_seq: u64 = 0,

    /// Adaptive AIMD token ceiling (0 = unclamped, use cfg.max_inflight_tokens).
    adaptive_max_tokens: u64 = 0,
    clean_streak: u32 = 0,

    // Intrusive doubly-linked waiter list (nodes live on waiting threads' stacks).
    head: ?*Waiter = null,
    tail: ?*Waiter = null,

    // Single-flight prefix warmup tracking.
    warming_hashes: [MAX_WARMING_PREFIXES]u64 = @splat(0),
    warming_len: usize = 0,
    warm_ring: [MAX_WARM_PREFIXES]WarmPrefixEntry = @splat(WarmPrefixEntry{}),
    warm_cursor: usize = 0,

    // Telemetry counters.
    admitted_total: u64 = 0,
    queued_total: u64 = 0,
    retries_total: u64 = 0,
    overload_clamps: u64 = 0,
    prefix_waits_total: u64 = 0,

    pub fn init(cfg: SchedulerConfig) EngineScheduler {
        return .{ .cfg = cfg };
    }

    pub fn effectiveMaxTokensLocked(self: *const EngineScheduler) u64 {
        if (self.adaptive_max_tokens > 0) {
            if (self.cfg.max_inflight_tokens > 0) {
                return @min(self.cfg.max_inflight_tokens, self.adaptive_max_tokens);
            }
            return self.adaptive_max_tokens;
        }
        return self.cfg.max_inflight_tokens;
    }

    fn isPrefixWarmingLocked(self: *const EngineScheduler, hash: u64) bool {
        if (hash == 0) return false;
        for (self.warming_hashes[0..self.warming_len]) |h| {
            if (h == hash) return true;
        }
        return false;
    }

    fn isPrefixWarmLocked(self: *const EngineScheduler, hash: u64, now_us: i128) bool {
        if (hash == 0) return false;
        for (self.warm_ring) |entry| {
            if (entry.hash == hash and now_us - entry.warmed_at_us <= self.cfg.prefix_warm_ttl_us) {
                return true;
            }
        }
        return false;
    }

    fn markPrefixWarmingLocked(self: *EngineScheduler, hash: u64) bool {
        if (hash == 0 or self.warming_len >= MAX_WARMING_PREFIXES) return false;
        self.warming_hashes[self.warming_len] = hash;
        self.warming_len += 1;
        return true;
    }

    fn finishPrefixWarmingLocked(self: *EngineScheduler, hash: u64, warmed: bool, now_us: i128) void {
        if (hash == 0) return;
        for (self.warming_hashes[0..self.warming_len], 0..) |h, idx| {
            if (h == hash) {
                self.warming_len -= 1;
                self.warming_hashes[idx] = self.warming_hashes[self.warming_len];
                self.warming_hashes[self.warming_len] = 0;
                break;
            }
        }
        if (warmed) {
            // Refresh existing slot if present, else overwrite ring cursor.
            for (&self.warm_ring) |*entry| {
                if (entry.hash == hash) {
                    entry.warmed_at_us = now_us;
                    return;
                }
            }
            self.warm_ring[self.warm_cursor] = .{ .hash = hash, .warmed_at_us = now_us };
            self.warm_cursor = (self.warm_cursor + 1) % MAX_WARM_PREFIXES;
        }
    }

    fn canAdmitNowLocked(self: *const EngineScheduler, req: AdmitRequest) bool {
        if (self.cfg.max_inflight > 0 and self.active_count >= self.cfg.max_inflight) return false;
        if (self.cfg.max_prefill > 0 and self.prefilling_count >= self.cfg.max_prefill) return false;
        if (self.cfg.prefix_warmup != .off and req.prefix_hash != 0 and self.isPrefixWarmingLocked(req.prefix_hash)) {
            return false;
        }
        const cap = self.effectiveMaxTokensLocked();
        if (cap > 0 and self.active_count > 0) {
            if (self.active_tokens + req.est_tokens > cap) return false;
        }
        return true;
    }

    fn effectivePriorityLocked(self: *const EngineScheduler, w: *const Waiter, now_us: i128) u8 {
        var base: u8 = @intFromEnum(w.req.priority);
        if (w.req.is_retry and base > 0) base -= 1;
        if (self.cfg.aging_us <= 0) return base;
        const waited = @max(@as(i128, 0), now_us - w.enqueued_us);
        const promo: u8 = @intCast(@min(@as(i128, 3), @divTrunc(waited, self.cfg.aging_us)));
        return base -| promo;
    }

    fn effectiveTokensLocked(self: *const EngineScheduler, w: *const Waiter, now_us: i128) u32 {
        if (self.cfg.aging_us <= 0) return w.req.est_tokens;
        const waited = @max(@as(i128, 0), now_us - w.enqueued_us);
        const shift: u5 = @intCast(@min(@as(i128, 10), @divTrunc(waited, self.cfg.aging_us)));
        return w.req.est_tokens >> shift;
    }

    fn waiterBetterLocked(self: *const EngineScheduler, a: *const Waiter, b: *const Waiter, now_us: i128) bool {
        const pa = self.effectivePriorityLocked(a, now_us);
        const pb = self.effectivePriorityLocked(b, now_us);
        if (pa != pb) return pa < pb;
        const ta = self.effectiveTokensLocked(a, now_us);
        const tb = self.effectiveTokensLocked(b, now_us);
        if (ta != tb) return ta < tb;
        return a.seq < b.seq;
    }

    /// Admit `req` immediately, updating active counters and returning its Lease.
    fn grantLocked(self: *EngineScheduler, req: AdmitRequest, now_us: i128, enqueued_us: i128) Lease {
        self.active_count += 1;
        self.active_tokens += req.est_tokens;
        self.prefilling_count += 1;
        self.admitted_total += 1;
        if (req.is_retry) self.retries_total += 1;

        var is_leader = false;
        if (self.cfg.prefix_warmup != .off and req.prefix_hash != 0 and
            !self.isPrefixWarmLocked(req.prefix_hash, now_us) and
            !self.isPrefixWarmingLocked(req.prefix_hash))
        {
            is_leader = self.markPrefixWarmingLocked(req.prefix_hash);
        }

        return .{
            .est_tokens = req.est_tokens,
            .prefix_hash = req.prefix_hash,
            .is_prefix_leader = is_leader,
            .prefill_held = true,
            .active_at_dispatch = self.active_count,
            .tokens_at_dispatch = self.active_tokens,
            .queue_wait_us = @max(@as(i128, 0), now_us - enqueued_us),
        };
    }

    fn appendWaiterLocked(self: *EngineScheduler, w: *Waiter) void {
        w.prev = self.tail;
        w.next = null;
        if (self.tail) |t| {
            t.next = w;
        } else {
            self.head = w;
        }
        self.tail = w;
        self.queued_count += 1;
        self.queued_total += 1;
    }

    fn removeWaiterLocked(self: *EngineScheduler, w: *Waiter) void {
        if (w.prev) |p| {
            p.next = w.next;
        } else {
            self.head = w.next;
        }
        if (w.next) |n| {
            n.prev = w.prev;
        } else {
            self.tail = w.prev;
        }
        w.prev = null;
        w.next = null;
        self.queued_count -= 1;
    }

    /// Promote as many waiting requests as current capacity permits, respecting
    /// priority order, SRPT/SJF, budget backfilling, and headroom protection
    /// for higher-priority blocked waiters.
    fn promoteWaitersLocked(self: *EngineScheduler, io: std.Io, now_us: i128) void {
        var woke_any = false;
        const cap = self.effectiveMaxTokensLocked();
        while (self.head != null) {
            // Find highest-effective-priority blocked-by-budget waiter (if any)
            // so huge low-priority jobs don't steal its slot.
            var top_blocked_prio: ?u8 = null;
            var cur = self.head;
            while (cur) |w| : (cur = w.next) {
                const blocked_on_prefix = self.cfg.prefix_warmup != .off and w.req.prefix_hash != 0 and self.isPrefixWarmingLocked(w.req.prefix_hash);
                if (!blocked_on_prefix and !self.canAdmitNowLocked(w.req)) {
                    const p = self.effectivePriorityLocked(w, now_us);
                    if (top_blocked_prio == null or p < top_blocked_prio.?) {
                        top_blocked_prio = p;
                    }
                }
            }

            var best: ?*Waiter = null;
            cur = self.head;
            while (cur) |w| : (cur = w.next) {
                if (!self.canAdmitNowLocked(w.req)) continue;
                // Headroom protection: allow small interactive backfills (<= cap/4)
                // even when a higher-priority giant waits, but block another large
                // lower-priority request from stealing its next big slot.
                if (top_blocked_prio) |tp| {
                    const wp = self.effectivePriorityLocked(w, now_us);
                    if (wp > tp and cap > 0 and w.req.est_tokens > cap / 4) continue;
                }
                if (best == null or self.waiterBetterLocked(w, best.?, now_us)) {
                    best = w;
                }
            }

            const chosen = best orelse break;
            self.removeWaiterLocked(chosen);
            chosen.lease = self.grantLocked(chosen.req, now_us, chosen.enqueued_us);
            chosen.granted = true;
            woke_any = true;
        }
        if (woke_any) self.cond.broadcast(io);
    }

    /// Acquire an admission lease for `req`, blocking on the condition variable
    /// until admitted or `timeout_us` elapses (0 = wait indefinitely).
    pub fn acquire(self: *EngineScheduler, io: std.Io, req: AdmitRequest, timeout_us: i128) !Lease {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        const now_us = os.nowUs();
        // Fast path: empty queue (or nothing waiting ahead) and immediate capacity.
        if (self.head == null and self.canAdmitNowLocked(req)) {
            return self.grantLocked(req, now_us, now_us);
        }

        if (self.cfg.prefix_warmup != .off and req.prefix_hash != 0 and self.isPrefixWarmingLocked(req.prefix_hash)) {
            self.prefix_waits_total += 1;
        }

        const seq = self.next_seq;
        self.next_seq += 1;
        var waiter = Waiter{
            .req = req,
            .seq = seq,
            .enqueued_us = now_us,
        };
        self.appendWaiterLocked(&waiter);
        // If we are higher priority than queued waiters and capacity is open
        // right now (e.g. backfillable 4K arriving behind queued 32K), admit immediately.
        self.promoteWaitersLocked(io, now_us);
        if (waiter.granted) return waiter.lease;

        const deadline_us: ?i128 = if (timeout_us > 0) now_us + timeout_us else null;
        while (!waiter.granted) {
            const cur_us = os.nowUs();
            // Periodically re-evaluate aging if waiting long enough.
            var step_us: i128 = if (self.cfg.aging_us > 0) self.cfg.aging_us else 1_000_000;
            if (deadline_us) |dl| {
                const rem = dl - cur_us;
                if (rem <= 0) {
                    self.removeWaiterLocked(&waiter);
                    self.promoteWaitersLocked(io, cur_us);
                    return error.QueueTimeout;
                }
                if (rem < step_us) step_us = rem;
            }
            const ns: i96 = @intCast(@min(@as(i128, std.math.maxInt(i64)), @max(@as(i128, 1_000), step_us * 1000)));
            self.cond.waitTimeout(io, &self.mutex, .{
                .duration = .{
                    .raw = std.Io.Duration.fromNanoseconds(ns),
                    .clock = .awake,
                },
            }) catch |err| switch (err) {
                error.Timeout => {
                    // Re-check promotion on aging wake.
                    if (!waiter.granted) self.promoteWaitersLocked(io, os.nowUs());
                },
                error.Canceled => {
                    if (!waiter.granted) {
                        self.removeWaiterLocked(&waiter);
                        self.promoteWaitersLocked(io, os.nowUs());
                    }
                    return error.QueueTimeout;
                },
            };
        }
        return waiter.lease;
    }

    /// Called as soon as the upstream sends its first response byte/SSE frame.
    /// Releases the prefill permit immediately (while decode keeps the active
    /// token lease) and releases single-flight prefix followers in `.prefill` mode.
    pub fn onFirstByte(self: *EngineScheduler, io: std.Io, lease: *Lease) void {
        if (!lease.prefill_held and !(lease.is_prefix_leader and self.cfg.prefix_warmup == .prefill)) return;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        const now_us = os.nowUs();
        var changed = false;
        if (lease.prefill_held) {
            lease.prefill_held = false;
            if (self.prefilling_count > 0) self.prefilling_count -= 1;
            changed = true;
        }
        if (lease.is_prefix_leader and self.cfg.prefix_warmup == .prefill) {
            lease.is_prefix_leader = false;
            self.finishPrefixWarmingLocked(lease.prefix_hash, true, now_us);
            changed = true;
        }
        if (changed) self.promoteWaitersLocked(io, now_us);
    }

    /// True when other requests are (or were at dispatch) concurrently active
    /// alongside `lease`, so clamping concurrency and retrying can resolve OOM.
    pub fn isConcurrent(self: *EngineScheduler, io: std.Io, lease: *const Lease) bool {
        if (lease.active_at_dispatch > 1) return true;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.active_count > 1;
    }

    /// Record an upstream overload (`generation_failed` / OOM / 503) under
    /// concurrent load and multiplicatively clamp the adaptive active-token
    /// ceiling below the failing active total (AIMD).
    pub fn recordOverload(self: *EngineScheduler, io: std.Io, lease: *const Lease) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.clean_streak = 0;
        const conc_active = @max(self.active_count, lease.active_at_dispatch);
        if (conc_active <= 1) return;
        const conc_tokens = @max(self.active_tokens, lease.tokens_at_dispatch);
        const halved = @max(@as(u64, 1), conc_tokens / 2);
        const minus_one = @max(@as(u64, 1), conc_tokens -| lease.est_tokens);
        const safe_tokens = @min(halved, minus_one);
        const cur_cap = self.effectiveMaxTokensLocked();
        const next_cap = if (cur_cap > 0) @min(cur_cap, safe_tokens) else safe_tokens;
        self.adaptive_max_tokens = @max(@as(u64, 1), next_cap);
        self.overload_clamps += 1;
    }

    /// Release an admitted lease on completion or failure, waking queued waiters.
    pub fn release(self: *EngineScheduler, io: std.Io, lease: *Lease, succeeded: bool) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        const now_us = os.nowUs();
        if (lease.prefill_held) {
            lease.prefill_held = false;
            if (self.prefilling_count > 0) self.prefilling_count -= 1;
        }
        if (lease.is_prefix_leader) {
            lease.is_prefix_leader = false;
            self.finishPrefixWarmingLocked(lease.prefix_hash, succeeded, now_us);
        }
        if (self.active_count > 0) self.active_count -= 1;
        self.active_tokens -|= lease.est_tokens;

        if (succeeded and self.adaptive_max_tokens > 0) {
            self.clean_streak += 1;
            if (self.clean_streak >= AIMD_RECOVERY_STREAK) {
                self.clean_streak = 0;
                const step = @max(@as(u64, 4096), self.adaptive_max_tokens / 8);
                const grown = self.adaptive_max_tokens +| step;
                if (self.cfg.max_inflight_tokens > 0 and grown >= self.cfg.max_inflight_tokens) {
                    self.adaptive_max_tokens = 0; // fully recovered
                } else {
                    self.adaptive_max_tokens = grown;
                }
            }
        }

        self.promoteWaitersLocked(io, now_us);
    }

    pub fn snapshot(self: *EngineScheduler, io: std.Io) StatsSnapshot {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return .{
            .active = self.active_count,
            .active_tokens = self.active_tokens,
            .prefilling = self.prefilling_count,
            .queued = self.queued_count,
            .max_inflight = self.cfg.max_inflight,
            .max_inflight_tokens = self.cfg.max_inflight_tokens,
            .effective_max_tokens = self.effectiveMaxTokensLocked(),
            .max_prefill = self.cfg.max_prefill,
            .admitted_total = self.admitted_total,
            .queued_total = self.queued_total,
            .retries_total = self.retries_total,
            .overload_clamps = self.overload_clamps,
            .prefix_waits_total = self.prefix_waits_total,
        };
    }
};

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "parsePriority maps Darkhorse priority labels" {
    try std.testing.expectEqual(Priority.p0, parsePriority("p0/interactive"));
    try std.testing.expectEqual(Priority.p0, parsePriority("P0"));
    try std.testing.expectEqual(Priority.p0, parsePriority("interactive"));
    try std.testing.expectEqual(Priority.p1, parsePriority("p1"));
    try std.testing.expectEqual(Priority.p1, parsePriority(null));
    try std.testing.expectEqual(Priority.p2, parsePriority("p2"));
    try std.testing.expectEqual(Priority.p3, parsePriority("background"));
    try std.testing.expectEqual(Priority.p3, parsePriority("p3/batch"));
}

test "inspectRequestBody extracts fields, validates JSON, and estimates tokens in one pass" {
    const body = "{\"model\":\"qwen4-35b\",\"stream\":true,\"max_tokens\":128,\"messages\":[{\"role\":\"system\",\"content\":\"You are helpful.\"},{\"role\":\"user\",\"content\":\"hello world foo bar\"}]}";
    const m = try inspectRequestBody(body);
    try std.testing.expect(m.is_object);
    try std.testing.expect(m.has_model);
    try std.testing.expectEqualStrings("qwen4-35b", m.model_raw);
    try std.testing.expectEqualStrings("\"qwen4-35b\"", body[m.model_quote_start..m.model_quote_end]);
    try std.testing.expect(!m.model_has_escapes);
    try std.testing.expect(m.wants_stream);
    try std.testing.expect(m.has_stream_key);
    try std.testing.expectEqual(@as(u32, 128), m.max_tokens);
    try std.testing.expect(m.est_prompt_tokens >= 7 and m.est_prompt_tokens <= 20);
    try std.testing.expectEqual(@as(u64, 0), m.prefix_hash); // short prompt

    // Bad JSON is rejected cleanly.
    try std.testing.expectError(error.BadJson, inspectRequestBody("{\"model\":"));
    try std.testing.expectError(error.BadJson, inspectRequestBody("{\"a\":1} trailing"));
    try std.testing.expectError(error.BadJson, inspectRequestBody("{\"a\":true,}"));
}

test "admission counts words across vector boundaries, escapes and separate strings" {
    const alloc = std.testing.allocator;
    var text: [129]u8 = undefined;
    const unit = "x a b  c d e f ";
    for (&text, 0..) |*c, i| c.* = unit[i % unit.len];
    for (0..text.len + 1) |len| {
        const body = try std.fmt.allocPrint(alloc, "{{\"prompt\":[\"{s}\",\"a\\nb c d e f g h i j k\",\"\"]}}", .{text[0..len]});
        defer alloc.free(body);
        var words: u32 = 10;
        var it = std.mem.tokenizeScalar(u8, text[0..len], ' ');
        while (it.next() != null) words += 1;
        const meta = try inspectRequestBody(body);
        try std.testing.expectEqual(words, meta.est_prompt_tokens);
    }
    try std.testing.expectError(error.BadJson, inspectRequestBody("{\"prompt\":\"a\tb\"}"));
}

test "inspectRequestBody detects shared system prefix and splices aliases without DOM" {
    const alloc = std.testing.allocator;
    const unit = "Shared system context block for MLX-LM prefix cache warmup. ";
    var sys_list = std.ArrayList(u8).empty;
    defer sys_list.deinit(alloc);
    for (0..30) |_| try sys_list.appendSlice(alloc, unit);
    const sys = sys_list.items;
    const b1 = try std.fmt.allocPrint(alloc, "{{\"model\":\"darkhorse/assistant\",\"messages\":[{{\"role\":\"system\",\"content\":\"{s}\"}},{{\"role\":\"user\",\"content\":\"question 1\"}}],\"stream\":true}}", .{sys});
    defer alloc.free(b1);
    const b2 = try std.fmt.allocPrint(alloc, "{{\"model\":\"darkhorse/assistant\",\"messages\":[{{\"role\":\"system\",\"content\":\"{s}\"}},{{\"role\":\"user\",\"content\":\"question 2\"}}],\"stream\":true}}", .{sys});
    defer alloc.free(b2);

    const m1 = try inspectRequestBody(b1);
    const m2 = try inspectRequestBody(b2);
    try std.testing.expect(m1.prefix_hash != 0);
    try std.testing.expectEqual(m1.prefix_hash, m2.prefix_hash);
    try std.testing.expect(m1.prefix_bytes >= MIN_PREFIX_BYTES);

    const rewritten = try spliceModelFast(alloc, b1, m1, "qwen4-wire");
    defer alloc.free(rewritten);
    const rm = try inspectRequestBody(rewritten);
    try std.testing.expectEqualStrings("qwen4-wire", rm.model_raw);
    try std.testing.expectEqual(m1.prefix_hash, rm.prefix_hash);
}

test "EngineScheduler gates 32K/4 to 2 concurrent active while allowing solo oversized request" {
    const io = std.testing.io;
    var sched = EngineScheduler.init(.{
        .max_inflight = 0,
        .max_inflight_tokens = 81_920,
        .prefix_warmup = .off,
    });

    // Two 32K requests admit immediately (65536 <= 81920).
    var l1 = try sched.acquire(io, .{ .est_tokens = 32_768 }, 1_000_000);
    var l2 = try sched.acquire(io, .{ .est_tokens = 32_768 }, 1_000_000);
    try std.testing.expectEqual(@as(u32, 2), sched.snapshot(io).active);

    // A 3rd 32K request blocks because 98304 > 81920 (times out quickly here).
    try std.testing.expectError(error.QueueTimeout, sched.acquire(io, .{ .est_tokens = 32_768 }, 20_000));

    // Meanwhile a 4K interactive chat CAN backfill into the remaining 16K headroom!
    var l_small = try sched.acquire(io, .{ .priority = .p0, .est_tokens = 4_096 }, 1_000_000);
    try std.testing.expectEqual(@as(u32, 3), sched.snapshot(io).active);

    sched.release(io, &l_small, true);
    sched.release(io, &l1, true);
    sched.release(io, &l2, true);
    try std.testing.expectEqual(@as(u32, 0), sched.snapshot(io).active);

    // Solo oversized 240K prompt MUST still be admitted when engine is idle.
    var l_huge = try sched.acquire(io, .{ .est_tokens = 240_000 }, 1_000_000);
    try std.testing.expectEqual(@as(u32, 1), sched.snapshot(io).active);
    sched.release(io, &l_huge, true);
}

test "EngineScheduler wakes higher-priority p0 waiter ahead of background p3 waiter" {
    const io = std.testing.io;
    var sched = EngineScheduler.init(.{
        .max_inflight = 1,
        .max_inflight_tokens = 0,
        .prefix_warmup = .off,
        .aging_us = 60_000_000,
    });

    var hold = try sched.acquire(io, .{ .est_tokens = 4096 }, 1_000_000);

    var order_mu: std.Io.Mutex = .init;
    var order: [2]u8 = .{ 0, 0 };
    var order_idx: usize = 0;

    const WorkerCtx = struct {
        sched: *EngineScheduler,
        io: std.Io,
        prio: Priority,
        tag: u8,
        order_mu: *std.Io.Mutex,
        order: *[2]u8,
        order_idx: *usize,
    };
    const run = struct {
        fn entry(ctx: WorkerCtx) void {
            var lease = ctx.sched.acquire(ctx.io, .{ .priority = ctx.prio, .est_tokens = 4096 }, 5_000_000) catch return;
            ctx.order_mu.lockUncancelable(ctx.io);
            ctx.order[ctx.order_idx.*] = ctx.tag;
            ctx.order_idx.* += 1;
            ctx.order_mu.unlock(ctx.io);
            ctx.io.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
            ctx.sched.release(ctx.io, &lease, true);
        }
    }.entry;

    // Enqueue background first, then interactive p0.
    const t_bg = try std.Thread.spawn(.{}, run, .{WorkerCtx{
        .sched = &sched,
        .io = io,
        .prio = .p3,
        .tag = 3,
        .order_mu = &order_mu,
        .order = &order,
        .order_idx = &order_idx,
    }});
    while (sched.snapshot(io).queued < 1) {
        io.sleep(std.Io.Duration.fromMilliseconds(1), .awake) catch {};
    }
    const t_p0 = try std.Thread.spawn(.{}, run, .{WorkerCtx{
        .sched = &sched,
        .io = io,
        .prio = .p0,
        .tag = 0,
        .order_mu = &order_mu,
        .order = &order,
        .order_idx = &order_idx,
    }});
    while (sched.snapshot(io).queued < 2) {
        io.sleep(std.Io.Duration.fromMilliseconds(1), .awake) catch {};
    }

    // Release holder -> p0 must win before p3!
    sched.release(io, &hold, true);
    t_bg.join();
    t_p0.join();

    try std.testing.expectEqual(@as(u8, 0), order[0]);
    try std.testing.expectEqual(@as(u8, 3), order[1]);
}

test "EngineScheduler single-flight prefix warmup holds follower until leader first byte" {
    const io = std.testing.io;
    var sched = EngineScheduler.init(.{
        .max_inflight = 4,
        .max_inflight_tokens = 81_920,
        .prefix_warmup = .prefill,
    });

    const hash: u64 = 0xdeadbeefcafebabe;
    var leader = try sched.acquire(io, .{ .est_tokens = 4096, .prefix_hash = hash }, 1_000_000);
    try std.testing.expect(leader.is_prefix_leader);

    // Follower with identical prefix cannot enter while leader is still prefilling.
    try std.testing.expectError(error.QueueTimeout, sched.acquire(io, .{ .est_tokens = 4096, .prefix_hash = hash }, 20_000));

    // Once leader emits its first byte, prefix is warm and follower enters immediately!
    sched.onFirstByte(io, &leader);
    var follower = try sched.acquire(io, .{ .est_tokens = 4096, .prefix_hash = hash }, 1_000_000);
    try std.testing.expect(!follower.is_prefix_leader);

    sched.release(io, &follower, true);
    sched.release(io, &leader, true);
}

test "EngineScheduler drains an abandoned relay lease exactly-once in both first-byte orders" {
    const io = std.testing.io;
    // Order A — the relay's late upstream head wins first: onFirstByte drops
    // the prefill permit and marks the warmup finished, the later release
    // (relay end) must then skip both so the slot drains exactly once.
    var warm = EngineScheduler.init(.{ .max_inflight_tokens = 0, .prefix_warmup = .prefill });
    var leader = try warm.acquire(io, .{ .est_tokens = 4096, .prefix_hash = 0xfeedface }, 1_000_000);
    try std.testing.expect(leader.is_prefix_leader);
    warm.onFirstByte(io, &leader);
    warm.release(io, &leader, false);
    var st = warm.snapshot(io);
    try std.testing.expectEqual(@as(u32, 0), st.active);
    try std.testing.expectEqual(@as(u32, 0), st.prefilling);
    try std.testing.expectEqual(@as(u64, 0), st.active_tokens);
    // The one finished warmup makes the next same-prefix request an
    // immediate follower instead of a second cold prefill.
    var follower = try warm.acquire(io, .{ .est_tokens = 4096, .prefix_hash = 0xfeedface }, 1_000_000);
    try std.testing.expect(!follower.is_prefix_leader);
    warm.release(io, &follower, true);

    // Order B — the relay gave up on a silent engine, so release runs first:
    // the late onFirstByte must be a no-op (flags already cleared) — no
    // second prefill drop and no bogus warm mark from a failed prefill.
    var silent = EngineScheduler.init(.{ .max_inflight_tokens = 0, .prefix_warmup = .prefill });
    var l2 = try silent.acquire(io, .{ .est_tokens = 4096, .prefix_hash = 0xbeefcafe }, 1_000_000);
    try std.testing.expect(l2.is_prefix_leader);
    silent.release(io, &l2, false);
    silent.onFirstByte(io, &l2);
    st = silent.snapshot(io);
    try std.testing.expectEqual(@as(u32, 0), st.active);
    try std.testing.expectEqual(@as(u32, 0), st.prefilling);
    try std.testing.expectEqual(@as(u64, 0), st.active_tokens);
    // The failed prefill freed the single-flight entry exactly once and
    // never marked the prefix warm: the next request leads a fresh warmup.
    var next = try silent.acquire(io, .{ .est_tokens = 4096, .prefix_hash = 0xbeefcafe }, 1_000_000);
    try std.testing.expect(next.is_prefix_leader);
    silent.release(io, &next, true);
}

test "EngineScheduler adaptive AIMD clamps below failing active tokens and recovers" {
    const io = std.testing.io;
    var sched = EngineScheduler.init(.{
        .max_inflight = 0,
        .max_inflight_tokens = 128_000,
        .prefix_warmup = .off,
    });

    var l1 = try sched.acquire(io, .{ .est_tokens = 32_768 }, 1_000_000);
    var l2 = try sched.acquire(io, .{ .est_tokens = 32_768 }, 1_000_000);
    var l3 = try sched.acquire(io, .{ .est_tokens = 32_768 }, 1_000_000);
    // Simulate upstream OOM when 3rd 32K entered (tokens_at_dispatch = 98304).
    sched.recordOverload(io, &l3);
    sched.release(io, &l3, false);

    // Multiplicative decrease clamps to min(98304/2, 98304-32768) = 49152 (blocks 2nd/3rd 32K!).
    const st = sched.snapshot(io);
    try std.testing.expectEqual(@as(u64, 49_152), st.effective_max_tokens);
    try std.testing.expectEqual(@as(u64, 1), st.overload_clamps);
    try std.testing.expectError(error.QueueTimeout, sched.acquire(io, .{ .est_tokens = 32_768 }, 20_000));

    sched.release(io, &l1, true);
    sched.release(io, &l2, true);
}
