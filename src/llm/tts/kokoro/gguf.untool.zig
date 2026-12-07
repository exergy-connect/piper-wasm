//! The GGUF v3 subset written by convert.py.
const std = @import("std");

const Reader = struct {
    remaining: []const u8,

    fn take(r: *Reader, n: usize) ![]const u8 {
        if (n > r.remaining.len) return error.TruncatedWeights;
        const bytes = r.remaining[0..n];
        r.remaining = r.remaining[n..];
        return bytes;
    }

    fn number(r: *Reader, comptime T: type) !T {
        return std.mem.readInt(T, (try r.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn count(r: *Reader) !usize {
        return std.math.cast(usize, try r.number(u64)) orelse error.InvalidWeights;
    }

    fn string(r: *Reader) ![]const u8 {
        return r.take(try r.count());
    }
};

pub const Tensor = struct {
    name: []const u8,
    rank: u32,
    shape: [3]usize = @splat(1),
    kind: enum { f32, f16 },
    offset: usize,
    bytes: []align(4) const u8 = &.{},

    pub fn floats(t: Tensor) ![]const f32 {
        if (t.kind != .f32) return error.InvalidWeightType;
        return std.mem.bytesAsSlice(f32, t.bytes);
    }

    pub fn halves(t: Tensor) ![]const f16 {
        if (t.kind != .f16) return error.InvalidWeightType;
        return std.mem.bytesAsSlice(f16, t.bytes);
    }
};

pub const Model = struct {
    storage: [512]Tensor = undefined,
    len: usize = 0,
    metadata: [16][2][]const u8 = undefined,
    metadata_len: usize = 0,

    /// Kokoro v1.0 weights, as written by kokoro/convert.py.
    pub fn load(model: *Model, data: []const u8) !void {
        return model.loadArchitecture(data, "kokoro", "1.0");
    }

    /// Weights whose general.architecture is `architecture` and whose
    /// `<architecture>.version` is `version`. Metadata values are strings.
    pub fn loadArchitecture(model: *Model, data: []const u8, architecture: []const u8, version: []const u8) !void {
        model.len = 0;
        model.metadata_len = 0;
        var reader: Reader = .{ .remaining = data };
        if (!std.mem.eql(u8, try reader.take(4), "GGUF") or try reader.number(u32) != 3)
            return error.InvalidWeights;
        const tensors = try reader.count();
        const metadata = try reader.count();
        if (tensors == 0 or tensors > model.storage.len or metadata > model.metadata.len)
            return error.InvalidWeights;
        for (model.metadata[0..metadata]) |*entry| {
            const key = try reader.string();
            if (try reader.number(u32) != 8) return error.InvalidWeights; // string
            entry.* = .{ key, try reader.string() };
        }
        model.metadata_len = metadata;
        const declared = model.string("general.architecture") orelse return error.InvalidWeights;
        if (!std.mem.eql(u8, declared, architecture)) return error.InvalidWeights;
        var key: [64]u8 = undefined;
        const version_key = std.fmt.bufPrint(&key, "{s}.version", .{architecture}) catch return error.InvalidWeights;
        if (!std.mem.eql(u8, model.string(version_key) orelse "", version)) return error.InvalidWeights;
        for (model.storage[0..tensors]) |*tensor| {
            const name = try reader.string();
            const dimensions = try reader.number(u32);
            if (dimensions == 0 or dimensions > 3) return error.InvalidWeights;
            var shape: [3]usize = @splat(1);
            for (shape[0..dimensions]) |*size| {
                size.* = try reader.count();
                if (size.* == 0 or size.* > 4096) return error.InvalidWeights;
            }
            tensor.* = .{
                .name = name,
                .rank = dimensions,
                .shape = shape,
                .kind = switch (try reader.number(u32)) {
                    0 => .f32,
                    1 => .f16,
                    else => return error.InvalidWeightType,
                },
                .offset = try reader.count(),
            };
        }
        const base = std.mem.alignForward(usize, data.len - reader.remaining.len, 32);
        if (base > data.len) return error.TruncatedWeights;
        const weights = data[base..];
        for (model.storage[0..tensors]) |*tensor| {
            const count = try std.math.mul(usize, try std.math.mul(usize, tensor.shape[0], tensor.shape[1]), tensor.shape[2]);
            const size = try std.math.mul(usize, count, if (tensor.kind == .f32) 4 else 2);
            if (tensor.offset % 32 != 0 or tensor.offset > weights.len or size > weights.len - tensor.offset)
                return error.TruncatedWeights;
            const bytes = weights[tensor.offset..][0..size];
            if (@intFromPtr(bytes.ptr) % 4 != 0) return error.InvalidWeights;
            tensor.bytes = @alignCast(bytes);
        }
        model.len = tensors;
    }

    /// The string metadata value for `key`.
    pub fn string(model: *const Model, key: []const u8) ?[]const u8 {
        for (model.metadata[0..model.metadata_len]) |entry| {
            if (std.mem.eql(u8, entry[0], key)) return entry[1];
        }
        return null;
    }

    pub fn get(model: *const Model, name: []const u8) !Tensor {
        for (model.storage[0..model.len]) |tensor| {
            if (std.mem.eql(u8, tensor.name, name)) return tensor;
        }
        return error.MissingWeight;
    }
};
