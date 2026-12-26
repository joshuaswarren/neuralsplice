//! Admission for the stock MLX-LM server. Prefill and decode retain the
//! same permit: a decoded prefix still occupies KV memory after the SSE head.
const std = @import("std");
const Io = std.Io;
const Admission = @This();

const capacity = 4;
const long_body_bytes = 24 * 1024;
const max_queued = 16;
const max_queued_bytes = 32 * 1024 * 1024;

mutex: Io.Mutex = .init,
interactive: std.DoublyLinkedList = .{},
background: std.DoublyLinkedList = .{},
used: usize = 0,
queued: usize = 0,
queued_bytes: usize = 0,

const Waiter = struct {
    node: std.DoublyLinkedList.Node = .{},
    ready: Io.Condition = .init,
    granted: bool = false,
    bytes: usize,
    weight: usize,
};

pub const Permit = struct {
    admission: *Admission,
    weight: usize,

    pub fn release(self: Permit, io: Io) void {
        const gate = self.admission;
        gate.mutex.lockUncancelable(io);
        defer gate.mutex.unlock(io);
        gate.used -= self.weight;
        gate.dispatch(io);
    }
};

pub fn acquire(gate: *Admission, io: Io, bytes: usize, priority: ?[]const u8) error{EngineBusy}!Permit {
    // Byte size deliberately overcounts template/JSON bytes. It is a
    // coarse admission class, not a tokenizer or a context-length check.
    const weight: usize = if (bytes >= long_body_bytes) 2 else 1;
    const p = priority orelse "";
    const is_bg = std.ascii.eqlIgnoreCase(p, "background") or
        std.ascii.eqlIgnoreCase(p, "p1") or std.ascii.eqlIgnoreCase(p, "p2");
    gate.mutex.lockUncancelable(io);
    defer gate.mutex.unlock(io);

    const limit: usize = if (is_bg) capacity - 1 else capacity;
    if (gate.interactive.first == null and (!is_bg or gate.background.first == null) and gate.used + weight <= limit) {
        gate.used += weight;
        return .{ .admission = gate, .weight = weight };
    }
    if (gate.queued == max_queued or bytes > max_queued_bytes - gate.queued_bytes) return error.EngineBusy;

    const queue = if (is_bg) &gate.background else &gate.interactive;
    var waiter = Waiter{ .bytes = bytes, .weight = weight };
    queue.append(&waiter.node);
    gate.queued += 1;
    gate.queued_bytes += bytes;
    const timeout: Io.Timeout = .{ .duration = .{ .clock = .awake, .raw = .fromSeconds(300) } };
    const deadline = timeout.toDeadline(io);
    while (!waiter.granted) waiter.ready.waitTimeout(io, &gate.mutex, deadline) catch {
        // A grant may win while a timed-out waiter is reacquiring the lock.
        if (waiter.granted) break;
        gate.remove(queue, &waiter);
        gate.dispatch(io);
        return error.EngineBusy;
    };
    return .{ .admission = gate, .weight = weight };
}

fn remove(gate: *Admission, queue: *std.DoublyLinkedList, waiter: *Waiter) void {
    queue.remove(&waiter.node);
    gate.queued -= 1;
    gate.queued_bytes -= waiter.bytes;
}

fn dispatch(gate: *Admission, io: Io) void {
    while (true) {
        const is_bg = gate.interactive.first == null;
        const queue = if (is_bg) &gate.background else &gate.interactive;
        const waiter: *Waiter = @fieldParentPtr("node", queue.first orelse return);
        const limit: usize = if (is_bg) capacity - 1 else capacity;
        if (gate.used + waiter.weight > limit) return;
        gate.remove(queue, waiter);
        gate.used += waiter.weight;
        waiter.granted = true;
        waiter.ready.signal(io);
    }
}
