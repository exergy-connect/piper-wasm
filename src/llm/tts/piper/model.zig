//! Piper VITS inference on the CPU: a single-speaker voice with the
//! stochastic duration predictor and HiFi-GAN ResBlock1 and ResBlock2
//! decoders. Weights come from convert.py; the
//! convolutions, norms and transposed convolutions are Kokoro's CPU ops.
//!
//! Text encoder (relative-position attention) -> durations (reverse spline
//! flows over noise) -> frames of the prior -> coupling flows in reverse ->
//! decoder upsampling by the hop length.
const std = @import("std");
const gguf = @import("gguf.zig");
const kernels = @import("ops.zig");
const vector = @import("kernels.zig");
const winograd = @import("winograd.zig");
const direct = @import("direct.zig");
pub const phonemes = @import("phonemes.zig");
const cpu = @import("../../../arch.zig").cpu;
const Matrix = kernels.Matrix;
const Ops = kernels.Ops;

pub const Model = gguf.Model;
/// Phoneme IDs in one synthesis, BOS, PADs and EOS included.
pub const max_ids = vector.max_rows;
/// Decoder frames in one synthesis (hop 256: 8.9 s at 22,050 Hz).
pub const max_frames = 768;
pub const scratch_bytes = 192 * 1024 * 1024;
pub const max_weight_bytes = 64 * 1024 * 1024;
pub const default_voice = "it_IT-paola-medium";

pub fn assetPath(comptime voice: []const u8) []const u8 {
    comptime {
        for (voice) |c| {
            if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '-')
                @compileError("piper.voice must contain only ASCII letters, digits, '_' or '-'");
        }
    }
    return comptime "/firmware/piper-" ++ voice ++ ".gguf";
}

/// Piper's sampling scales; the voice's defaults come with its weights.
pub const Scales = struct {
    noise: f32,
    length: f32,
    noise_w: f32,
};

pub const Voice = struct {
    model: Model = .{},
    table: phonemes.Table = .{},
    sample_rate: u32 = 0,
    scales: Scales = undefined,

    /// `data` stays in use: the convolutions repack their weights in place.
    pub fn load(v: *Voice, data: []const u8) !void {
        try v.model.loadArchitecture(data, "piper", "2");
        try v.table.parse(v.model.string("piper.phonemes") orelse return error.InvalidWeights);
        v.sample_rate = std.fmt.parseInt(u32, v.model.string("piper.sample-rate") orelse "", 10) catch return error.InvalidWeights;
        v.scales = .{
            .noise = try number(&v.model, "piper.noise-scale"),
            .length = try number(&v.model, "piper.length-scale"),
            .noise_w = try number(&v.model, "piper.noise-w"),
        };
        _ = v.model.get("dec.resblocks.0.convs.0.weight") catch
            try v.model.get("dec.resblocks.0.convs1.0.weight");
        winograd.reset();
        wide_len = 0;
        try prepareUpsampling(&v.model);
        // The decoder and the flow run on Winograd (see spatial). The
        // encoder's few rows gain nothing from it: its transformed weights
        // stream from memory in about the time the products save.
        // The rest runs on the direct convolution with F32 weights.
        direct.reset();
        for (v.model.storage[0..v.model.len]) |tensor| {
            const decoder = std.mem.startsWith(u8, tensor.name, "dec.");
            if (decoder or std.mem.startsWith(u8, tensor.name, "flow.")) try winograd.prepare(tensor);
            const spatial_flow = std.mem.startsWith(u8, tensor.name, "flow.") and tensor.rank == 3 and winograd.handles(tensor.shape[1], tensor.shape[0], tensor.shape[2]);
            // Wide residual kernels and two-tap upsampling phases need F32
            // packing too: Wasm otherwise converts F16 in every inner loop.
            const direct_decoder = decoder and tensor.rank == 3 and
                !winograd.handles(tensor.shape[1], tensor.shape[0], tensor.shape[2]) and
                !try prepareWide(tensor);
            if ((!decoder and !spatial_flow) or direct_decoder) try direct.prepare(tensor);
        }
    }

    /// Speak `ipa` (one sentence) as samples in [-1, 1] at `sample_rate`,
    /// peak-normalized as Piper does. The samples live in `scratch`.
    pub fn speak(v: *const Voice, scratch: *std.heap.FixedBufferAllocator, ipa: []const u8, scales: Scales, seed: u64) ![]f32 {
        var buffer: [max_ids]u16 = undefined;
        const ids = try v.table.encode(ipa, &buffer);
        const pcm = try synthesize(&v.model, scratch, ids, scales, seed);
        var peak: f32 = 0;
        for (pcm) |sample| peak = @max(peak, @abs(sample));
        if (peak < 1e-8) return error.SilentAudio;
        for (pcm) |*sample| sample.* /= peak;
        return pcm;
    }
};

fn number(model: *const Model, entry: []const u8) !f32 {
    return std.fmt.parseFloat(f32, model.string(entry) orelse "") catch error.InvalidWeights;
}

/// Standard normal samples (Box-Muller).
const Noise = struct {
    prng: std.Random.DefaultPrng,
    spare: ?f32 = null,

    fn next(n: *Noise) f32 {
        if (n.spare) |value| {
            n.spare = null;
            return value;
        }
        const random = n.prng.random();
        const u = 1.0 - random.float(f32); // (0, 1]
        const r = @sqrt(-2.0 * @log(u));
        const angle = 2.0 * std.math.pi * random.float(f32);
        n.spare = r * @sin(angle);
        return r * @cos(angle);
    }
};

/// The waveform for phoneme `ids`; `scales` of zero noise make it repeatable.
pub fn synthesize(model: *const Model, scratch: *std.heap.FixedBufferAllocator, ids: []const u16, scales: Scales, seed: u64) ![]f32 {
    if (ids.len == 0 or ids.len > max_ids) return error.TooManyPhonemes;
    const o: Ops = .{ .model = model, .scratch = scratch };
    var noise: Noise = .{ .prng = .init(seed) };
    var t = cpu.rdtsc();
    const hidden, const stats = try encode(o, ids);
    phase(&profile.encoder, &t);
    var frames: [max_ids]u16 = undefined;
    const total = try durations(o, hidden, scales, &noise, frames[0..ids.len]);
    phase(&profile.durations, &t);
    const z = try prior(o, stats, frames[0..ids.len], total, scales.noise, &noise);
    try flow(o, z);
    phase(&profile.flow, &t);
    profile.ids += ids.len;
    profile.frames += total;
    return decode(o, z);
}

/// TSC cycles spent in each part of synthesis since the last reset.
pub const Profile = struct {
    encoder: u64 = 0,
    durations: u64 = 0,
    flow: u64 = 0,
    /// The decoder's input convolution and its three upsampling stages;
    /// the last stage includes the output convolution.
    decoder: [4]u64 = @splat(0),
    ids: usize = 0,
    frames: usize = 0,
};
pub var profile: Profile = .{};

fn phase(counter: *u64, t: *u64) void {
    const now = cpu.rdtsc();
    counter.* += now -% t.*;
    t.* = now;
}

// --- Text encoder ------------------------------------------------------------

fn key(buffer: []u8, comptime format: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buffer, format, args) catch error.InvalidWeightShape;
}

fn has(o: Ops, comptime format: []const u8, args: anytype) bool {
    _ = o.tensor(format, args) catch return false;
    return true;
}

/// The encoder's hidden states and its prior statistics (means, then log
/// deviations), one row per ID.
fn encode(o: Ops, ids: []const u16) !struct { Matrix, Matrix } {
    const emb = try o.tensor("enc_p.emb.weight", .{});
    const channels, const vocabulary = .{ emb.shape[0], emb.shape[1] };
    if (emb.rank != 2) return error.InvalidWeightShape;
    const table = try emb.floats();
    const x = try o.matrix(ids.len, channels);
    const gain = @sqrt(@as(f32, @floatFromInt(channels)));
    for (ids, 0..) |id, t| {
        if (id >= vocabulary) return error.InvalidPhoneme;
        for (x.row(t), table[@as(usize, id) * channels ..][0..channels]) |*value, weight| value.* = weight * gain;
    }
    var name: [96]u8 = undefined;
    var layer: usize = 0;
    while (has(o, "enc_p.encoder.attn_layers.{d}.conv_q.weight", .{layer})) : (layer += 1) {
        const saved = o.mark();
        defer o.rewind(saved);
        vector.add(x, try attention(o, x, layer));
        try norm(o, x, try key(&name, "enc_p.encoder.norm_layers_1.{d}", .{layer}));
        const inner = try direct.conv(o, x, try key(&name, "enc_p.encoder.ffn_layers.{d}.conv_1", .{layer}), 1, 1);
        vector.relu(inner);
        vector.add(x, try direct.conv(o, inner, try key(&name, "enc_p.encoder.ffn_layers.{d}.conv_2", .{layer}), 1, 1));
        try norm(o, x, try key(&name, "enc_p.encoder.norm_layers_2.{d}", .{layer}));
    }
    if (layer == 0) return error.MissingWeight;
    return .{ x, try direct.conv(o, x, "enc_p.proj", 0, 1) };
}

/// Multi-head self-attention with relative position embeddings within a
/// window, shared by the heads.
fn attention(o: Ops, x: Matrix, layer: usize) !Matrix {
    var name: [96]u8 = undefined;
    const q = try direct.conv(o, x, try key(&name, "enc_p.encoder.attn_layers.{d}.conv_q", .{layer}), 0, 1);
    const k = try direct.conv(o, x, try key(&name, "enc_p.encoder.attn_layers.{d}.conv_k", .{layer}), 0, 1);
    const v = try direct.conv(o, x, try key(&name, "enc_p.encoder.attn_layers.{d}.conv_v", .{layer}), 0, 1);
    const rel_k = try o.tensor("enc_p.encoder.attn_layers.{d}.emb_rel_k", .{layer});
    const rel_v = try (try o.tensor("enc_p.encoder.attn_layers.{d}.emb_rel_v", .{layer})).floats();
    const depth, const span = .{ rel_k.shape[0], rel_k.shape[1] };
    if (rel_k.rank != 2 or !vector.attends(depth) or x.cols % depth != 0 or span % 2 != 1 or rel_v.len != depth * span)
        return error.InvalidWeightShape;
    const mix = try o.matrix(x.rows, x.cols);
    const kt = try o.matrix(x.cols, (x.rows + 7) / 8 * 8);
    vector.attention(mix, q, k, v, try rel_k.floats(), rel_v, depth, span / 2, kt.data);
    return direct.conv(o, mix, try key(&name, "enc_p.encoder.attn_layers.{d}.conv_o", .{layer}), 0, 1);
}

// --- Durations -----------------------------------------------------------------

/// Frames for each ID from the stochastic duration predictor run in
/// reverse over noise; returns their sum.
fn durations(o: Ops, hidden: Matrix, scales: Scales, noise: *Noise, frames: []u16) !usize {
    const saved = o.mark();
    defer o.rewind(saved);
    var h = try direct.conv(o, hidden, "dp.pre", 0, 1);
    h = try dds(o, h, null, "dp.convs");
    h = try direct.conv(o, h, "dp.proj", 0, 1);
    const rows = hidden.rows;
    var z0 = (try o.matrix(rows, 1)).data;
    var z1 = (try o.matrix(rows, 1)).data;
    for (z0, z1) |*a, *b| {
        a.* = noise.next() * scales.noise_w;
        b.* = noise.next() * scales.noise_w;
    }
    // Flows in reverse: each spline flow after a flip, then the affine flow.
    var flows: usize = 0;
    var index: usize = 9;
    while (index > 1) : (index -= 1) {
        if (!has(o, "dp.flows.{d}.proj.weight", .{index})) continue;
        std.mem.swap([]f32, &z0, &z1);
        try splineFlow(o, index, z0, z1, h);
        flows += 1;
    }
    if (flows == 0) return error.MissingWeight;
    std.mem.swap([]f32, &z0, &z1);
    const m = try (try o.tensor("dp.flows.0.m", .{})).floats();
    const inverse = try (try o.tensor("dp.flows.0.inverse_scale", .{})).floats();
    if (m.len != 2 or inverse.len != 2) return error.InvalidWeightShape;
    var total: usize = 0;
    for (z0, frames) |log_w, *count| {
        const w = @exp((log_w - m[0]) * inverse[0]) * scales.length;
        const n = @ceil(w);
        count.* = if (n > 0) @intFromFloat(@min(n, max_frames)) else 0;
        total += count.*;
    }
    if (total > max_frames) return error.TooManyFrames;
    return @max(total, 1);
}

/// One coupling flow of the duration predictor, inverted: a rational
/// quadratic spline of x1 whose knots come from x0 and the conditioning.
fn splineFlow(o: Ops, index: usize, x0: []const f32, x1: []f32, condition: Matrix) !void {
    const saved = o.mark();
    defer o.rewind(saved);
    var name: [64]u8 = undefined;
    const input = try o.matrix(x0.len, 1);
    @memcpy(input.data, x0);
    var h = try direct.conv(o, input, try key(&name, "dp.flows.{d}.pre", .{index}), 0, 1);
    h = try dds(o, h, condition, try key(&name, "dp.flows.{d}.convs", .{index}));
    const filters = h.cols;
    const knots = try direct.conv(o, h, try key(&name, "dp.flows.{d}.proj", .{index}), 0, 1);
    if (knots.cols % 3 != 2 or knots.cols > 3 * max_bins) return error.InvalidWeightShape;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(filters)));
    for (x1, 0..) |*value, t| value.* = splineInverse(value.*, knots.row(t), scale);
}

const max_bins = 16;
const tail_bound = 5.0;
const min_bin = 1e-3;
const min_derivative = 1e-3;

/// The inverse of the rational quadratic spline on [-5, 5] with linear tails
/// (Durkan et al., Neural Spline Flows): bin widths, heights and inner
/// derivatives come from `p`, the widths and heights scaled by `scale`.
fn splineInverse(x: f32, p: []const f32, scale: f32) f32 {
    if (x < -tail_bound or x > tail_bound) return x;
    const bins = (p.len + 1) / 3;
    var cum_w: [max_bins + 1]f32 = undefined;
    var cum_h: [max_bins + 1]f32 = undefined;
    knotPositions(cum_w[0 .. bins + 1], p[0..bins], scale);
    knotPositions(cum_h[0 .. bins + 1], p[bins .. 2 * bins], scale);
    var derivatives: [max_bins + 1]f32 = undefined;
    derivatives[0] = 1;
    derivatives[bins] = 1;
    for (1..bins) |k| derivatives[k] = min_derivative + softplus(p[2 * bins + k - 1]);
    // searchsorted over the heights, the last edge nudged up as in Piper.
    var bin: usize = 0;
    for (1..bins + 1) |k| {
        const edge = if (k == bins) cum_h[k] + 1e-6 else cum_h[k];
        if (x >= edge) bin = k;
    }
    bin = @min(bin, bins - 1);
    const width = cum_w[bin + 1] - cum_w[bin];
    const height = cum_h[bin + 1] - cum_h[bin];
    const delta = height / width;
    const d0 = derivatives[bin];
    const d1 = derivatives[bin + 1];
    const y = x - cum_h[bin];
    const curve = d0 + d1 - 2 * delta;
    const a = y * curve + height * (delta - d0);
    const b = height * d0 - y * curve;
    const c = -delta * y;
    const discriminant = @max(b * b - 4 * a * c, 0);
    const root = (2 * c) / (-b - @sqrt(discriminant));
    return root * width + cum_w[bin];
}

/// Knot positions on [-5, 5] from unnormalized bin sizes.
fn knotPositions(edges: []f32, raw: []const f32, scale: f32) void {
    const bins = raw.len;
    var top: f32 = -std.math.inf(f32);
    for (raw) |r| top = @max(top, r * scale);
    var sum: f32 = 0;
    for (raw) |r| sum += @exp(r * scale - top);
    var cumulative: f32 = 0;
    edges[0] = -tail_bound;
    for (raw, 1..) |r, k| {
        const size = min_bin + (1 - min_bin * @as(f32, @floatFromInt(bins))) * (@exp(r * scale - top) / sum);
        cumulative += size;
        edges[k] = 2 * tail_bound * cumulative - tail_bound;
    }
    edges[bins] = tail_bound;
}

fn softplus(x: f32) f32 {
    return if (x > 20) x else @log(1 + @exp(x));
}

/// Dilated depth-separable convolutions: per layer a depthwise convolution
/// (dilation kernel^layer), norm, GELU, 1x1 convolution, norm, GELU, added
/// to the input. `condition` is added first.
fn dds(o: Ops, input: Matrix, condition: ?Matrix, prefix: []const u8) !Matrix {
    const x = try o.matrix(input.rows, input.cols);
    @memcpy(x.data, input.data);
    if (condition) |g| {
        if (g.rows != x.rows or g.cols != x.cols) return error.InvalidWeightShape;
        vector.add(x, g);
    }
    var name: [96]u8 = undefined;
    var layer: usize = 0;
    var dilation: usize = 1;
    while (has(o, "{s}.convs_sep.{d}.weight", .{ prefix, layer })) : (layer += 1) {
        const saved = o.mark();
        defer o.rewind(saved);
        const w = try o.tensor("{s}.convs_sep.{d}.weight", .{ prefix, layer });
        const b = try (try o.tensor("{s}.convs_sep.{d}.bias", .{ prefix, layer })).floats();
        const kernel = w.shape[0];
        if (w.rank != 2 or w.shape[1] != x.cols or b.len != x.cols or kernel % 2 != 1) return error.InvalidWeightShape;
        var y = try depthwise(o, x, try w.floats(), b, kernel, dilation);
        try norm(o, y, try key(&name, "{s}.norms_1.{d}", .{ prefix, layer }));
        gelu(y);
        y = try direct.conv(o, y, try key(&name, "{s}.convs_1x1.{d}", .{ prefix, layer }), 0, 1);
        try norm(o, y, try key(&name, "{s}.norms_2.{d}", .{ prefix, layer }));
        gelu(y);
        vector.add(x, y);
        dilation *= kernel;
    }
    if (layer == 0) return error.MissingWeight;
    return x;
}

/// Per-channel convolution, weights [channel][kernel], "same" padding.
fn depthwise(o: Ops, x: Matrix, weights: []const f32, bias: []const f32, kernel: usize, dilation: usize) !Matrix {
    const y = try o.matrix(x.rows, x.cols);
    const reach = (kernel / 2) * dilation;
    for (0..x.rows) |t| {
        const out = y.row(t);
        @memcpy(out, bias);
        for (0..kernel) |tap| {
            const source = (t + tap * dilation) -% reach;
            if (source >= x.rows) continue;
            for (out, x.row(source), 0..) |*value, input, c| value.* += weights[c * kernel + tap] * input;
        }
    }
    return y;
}

fn gelu(m: Matrix) void {
    vector.gelu(m);
}

/// A layer norm's gamma and beta under `prefix`, applied in place.
fn norm(o: Ops, x: Matrix, prefix: []const u8) !void {
    const gamma = try (try o.tensor("{s}.gamma", .{prefix})).floats();
    const beta = try (try o.tensor("{s}.beta", .{prefix})).floats();
    if (gamma.len != x.cols or beta.len != x.cols) return error.InvalidWeightShape;
    vector.layerNorm(x, gamma, beta, 1e-5);
}

// --- Prior and flow ------------------------------------------------------------

/// Frames of the prior: each ID's mean and deviation repeated for its
/// frames, sampled with `noise_scale`.
fn prior(o: Ops, stats: Matrix, frames: []const u16, total: usize, noise_scale: f32, noise: *Noise) !Matrix {
    if (total > max_frames) return error.TooManyFrames;
    var ids: [max_frames]u16 = undefined;
    var f: usize = 0;
    for (frames, 0..) |count, t| {
        @memset(ids[f..][0..count], @intCast(t));
        f += count;
    }
    const z = try o.matrix(total, stats.cols / 2);
    vector.sample(z, stats, ids[0..total], noise_scale, noise.prng.random().int(u64));
    return z;
}

/// The residual coupling flows in reverse, each after a channel flip.
fn flow(o: Ops, z: Matrix) !void {
    var index: usize = 8;
    var flows: usize = 0;
    while (index > 0) {
        index -= 1;
        if (!has(o, "flow.flows.{d}.pre.weight", .{index})) continue;
        vector.reverseRows(z);
        try coupling(o, z, index);
        flows += 1;
    }
    if (flows == 0) return error.MissingWeight;
}

/// x1 -= mean(x0): a mean-only coupling layer inverted.
fn coupling(o: Ops, z: Matrix, index: usize) !void {
    const saved = o.mark();
    defer o.rewind(saved);
    var name: [64]u8 = undefined;
    const half = z.cols / 2;
    const x0 = try o.matrix(z.rows, half);
    vector.copyColumns(x0, z, 0);
    var h = try direct.conv(o, x0, try key(&name, "flow.flows.{d}.pre", .{index}), 0, 1);
    h = try wavenet(o, h, try key(&name, "flow.flows.{d}.enc", .{index}));
    const m = try direct.conv(o, h, try key(&name, "flow.flows.{d}.post", .{index}), 0, 1);
    if (m.cols != half) return error.InvalidWeightShape;
    vector.addColumns(z, half, m, 0, half, -1);
}

/// WaveNet-style stack: gated dilated convolutions with residual and skip outputs.
fn wavenet(o: Ops, input: Matrix, prefix: []const u8) !Matrix {
    const channels = input.cols;
    const out = try o.matrix(input.rows, channels);
    @memset(out.data, 0);
    const x = try o.matrix(input.rows, channels);
    @memcpy(x.data, input.data);
    var name: [96]u8 = undefined;
    var layer: usize = 0;
    while (has(o, "{s}.in_layers.{d}.weight", .{ prefix, layer })) : (layer += 1) {
        const saved = o.mark();
        defer o.rewind(saved);
        const in_name = try key(&name, "{s}.in_layers.{d}", .{ prefix, layer });
        const w = try o.tensor("{s}.weight", .{in_name});
        if (w.shape[2] != 2 * channels) return error.InvalidWeightShape;
        const acts = try o.matrix(x.rows, channels);
        if (winograd.handles(w.shape[1], w.shape[0], w.shape[2]) and channels % 8 == 0) {
            // The gate runs in the convolution's output transform.
            try winograd.convInto(o, x, w, try o.biasOf(in_name, w.shape[2]), w.shape[1] / 2, 1, .{ .gate = .{ .acts = acts } });
        } else vector.gate(acts, try direct.conv(o, x, in_name, w.shape[1] / 2, 1));
        const rs = try direct.conv(o, acts, try key(&name, "{s}.res_skip_layers.{d}", .{ prefix, layer }), 0, 1);
        if (rs.cols == 2 * channels) {
            vector.addColumns(x, 0, rs, 0, channels, 1);
            vector.addColumns(out, 0, rs, channels, channels, 1);
        } else if (rs.cols == channels) {
            vector.add(out, rs);
        } else return error.InvalidWeightShape;
    }
    if (layer == 0) return error.MissingWeight;
    return out;
}

// --- Decoder -------------------------------------------------------------------

/// ResBlock2 dilations for each kernel of a stage (Piper medium and low).
const block_dilations = [_][2]usize{ .{ 1, 2 }, .{ 2, 6 }, .{ 3, 12 } };
const slope = 0.1;

/// HiFi-GAN: upsample by each transposed convolution, average the stage's
/// residual blocks, and end with a tanh. Each stage's average comes out
/// already activated for the next layer.
fn decode(o: Ops, z: Matrix) ![]f32 {
    var name: [64]u8 = undefined;
    const pre = try o.tensor("dec.conv_pre.weight", .{});
    var t = cpu.rdtsc();
    var x = try o.matrix(z.rows, pre.shape[2]);
    if (winograd.handles(pre.shape[1], pre.shape[0], pre.shape[2])) {
        try winograd.convInto(o, z, pre, try o.biasOf("dec.conv_pre", pre.shape[2]), pre.shape[1] / 2, 1, .{ .leaky = .{ .y = x, .slope = slope } });
    } else {
        x = try o.conv(z, "dec.conv_pre", 1, pre.shape[1] / 2, 1, true);
        vector.leakyInto(x, x, slope);
    }
    phase(&profile.decoder[0], &t);
    var stage: usize = 0;
    while (has(o, "dec.ups.{d}.phase.0.weight", .{stage})) : (stage += 1) {
        defer phase(&profile.decoder[@min(stage + 1, profile.decoder.len - 1)], &t);
        // Upsample chunk by chunk unless that would read large transformed
        // weights once per chunk.
        const source: Source = if (upsampling[stage]) |u|
            if (winograd.transformedBytes(u.weight.shape[0], u.weight.shape[2]) <= upsample_chunked_bytes)
                .{ .upsampled = .{ .previous = x, .upsampling = u } }
            else blk: {
                const y = try winograd.conv(o, x, u.weight, u.bias, 1, 1);
                break :blk .{ .whole = .{ .data = y.data, .rows = y.rows * u.stride, .cols = y.cols / u.stride } };
            }
        else
            .{ .whole = try upsample(o, x, try key(&name, "dec.ups.{d}", .{stage})) };
        const last = !has(o, "dec.ups.{d}.phase.0.weight", .{stage + 1});
        const sum = try o.matrix(source.rows(), source.cols());
        // The last stage's chunks also run the output convolution while
        // they are in the caches.
        var output: ?Output = null;
        if (last) {
            const post = try o.tensor("dec.conv_post.weight", .{});
            if (post.shape[2] != 1 or post.shape[0] != sum.cols or post.kind != .f16 or post.shape[1] % 2 != 1) return error.InvalidWeightShape;
            output = .{ .waveform = (try o.matrix(sum.rows, 1)).data, .weights = try post.halves(), .kernel = post.shape[1] };
        }
        try blocks(o, source, sum, stage, if (last) 0.01 else slope, output);
        x = sum;
        if (output) |out| return out.waveform;
    }
    return error.MissingWeight;
}

/// A transposed convolution as one convolution of three taps whose output
/// channels are its s phases side by side: its row q, phase r is output
/// row q * s + r, so its output is the upsampled matrix as it stands. Phase
/// r's two taps (see upsample) sit on taps 0 and 1, or on 1 and 2 for the
/// phases whose rows are offset by one.
const Upsampling = struct { weight: gguf.Tensor, bias: []const f32, stride: usize };
var upsampling: [4]?Upsampling = @splat(null);
var upsampling_halves: [2 * 1024 * 1024]f16 align(32) = undefined;
var upsampling_bias: [8192]f32 = undefined;

/// Build the decoder's Upsampling weights and their Winograd transforms.
fn prepareUpsampling(model: *const Model) !void {
    upsampling = @splat(null);
    var halves_used: usize = 0;
    var bias_used: usize = 0;
    var name: [64]u8 = undefined;
    for (&upsampling, 0..) |*slot, stage| {
        var stride: usize = 0;
        while (true) : (stride += 1) _ = model.get(try key(&name, "dec.ups.{d}.phase.{d}.weight", .{ stage, stride })) catch break;
        if (stride == 0) break;
        const first = try model.get(try key(&name, "dec.ups.{d}.phase.0.weight", .{stage}));
        const in, const taps, const out = first.shape;
        if (taps != 2 or first.kind != .f16 or !winograd.handles(3, in, stride * out)) continue;
        const size = stride * out * 3 * in;
        if (halves_used + size > upsampling_halves.len or bias_used + stride * out > upsampling_bias.len) continue;
        const weights = upsampling_halves[halves_used..][0..size];
        const bias = upsampling_bias[bias_used..][0 .. stride * out];
        @memset(weights, 0);
        for (0..stride) |r| {
            const w = try model.get(try key(&name, "dec.ups.{d}.phase.{d}.weight", .{ stage, r }));
            const b = try (try model.get(try key(&name, "dec.ups.{d}.phase.{d}.bias", .{ stage, r }))).floats();
            if (w.shape[0] != in or w.shape[1] != 2 or w.shape[2] != out or b.len != out) return error.InvalidWeightShape;
            const source = try w.halves();
            const tap0 = @intFromBool(r + stride / 2 >= stride);
            for (0..out) |o| {
                for (0..2) |k| {
                    const dst = weights[((r * out + o) * 3 + tap0 + k) * in ..][0..in];
                    @memcpy(dst, source[(o * 2 + k) * in ..][0..in]);
                }
            }
            @memcpy(bias[r * out ..][0..out], b);
        }
        const tensor: gguf.Tensor = .{
            .name = "",
            .rank = 3,
            .shape = .{ in, 3, stride * out },
            .kind = .f16,
            .offset = 0,
            .bytes = @alignCast(std.mem.sliceAsBytes(weights)),
        };
        try winograd.prepare(tensor);
        slot.* = .{ .weight = tensor, .bias = bias, .stride = stride };
        halves_used += std.mem.alignForward(usize, size, 16);
        bias_used += stride * out;
    }
}

/// A transposed convolution with stride s and kernel 2s, as convert.py's s
/// two-tap phase convolutions on Kokoro's tiled convolution: output row
/// q * s + r is row q of phase r's convolution, or row q + 1 for r >= s / 2.
fn upsample(o: Ops, x: Matrix, prefix: []const u8) !Matrix {
    var stride: usize = 0;
    while (has(o, "{s}.phase.{d}.weight", .{ prefix, stride })) stride += 1;
    const out = (try o.tensor("{s}.phase.0.weight", .{prefix})).shape[2];
    const y = try o.matrix(x.rows * stride, out);
    var name: [64]u8 = undefined;
    for (0..stride) |r| {
        const saved = o.mark();
        defer o.rewind(saved);
        const rows = try direct.conv(o, x, try key(&name, "{s}.phase.{d}", .{ prefix, r }), 1, 1);
        if (rows.rows != x.rows + 1 or rows.cols != out) return error.InvalidWeightShape;
        vector.interleave(y, rows, stride, r, @intFromBool(r + stride / 2 >= stride));
    }
    return y;
}

/// Floats in one chunk's buffer: a stage runs its residual blocks over
/// chunks of rows so that their buffers stay in the caches.
const chunk_floats = 256 * 1024;

/// A stage's residual blocks, averaged into `sum` and activated with
/// `next_slope`. Each chunk of rows reads its input with a halo as wide as
/// the blocks' reach, so its own rows come out exact; zero padding still
/// applies at the ends of the whole sequence.
/// Upsampling weights up to this size (transformed) run chunk by chunk.
const upsample_chunked_bytes = 4 * 1024 * 1024;

/// A stage's input: whole, or upsampled from the previous stage's output
/// one chunk at a time, so that it never leaves the caches.
const Source = union(enum) {
    whole: Matrix,
    upsampled: struct { previous: Matrix, upsampling: Upsampling },

    fn rows(s: Source) usize {
        return switch (s) {
            .whole => |x| x.rows,
            .upsampled => |u| u.previous.rows * u.upsampling.stride,
        };
    }

    fn cols(s: Source) usize {
        return switch (s) {
            .whole => |x| x.cols,
            .upsampled => |u| u.upsampling.weight.shape[2] / u.upsampling.stride,
        };
    }

    /// Rows [low, high) of the input and of leaky(input).
    fn region(s: Source, o: Ops, low: usize, high: usize) !struct { Matrix, Matrix } {
        switch (s) {
            .whole => |x| {
                const region_ = slice(x, low, high);
                const activated = try o.matrix(region_.rows, region_.cols);
                vector.leakyInto(activated, region_, slope);
                return .{ region_, activated };
            },
            .upsampled => |u| {
                // Previous rows qa..qb make output rows qa * s.. (qb + 1) * s;
                // their three taps read one more row on each side.
                const stride = u.upsampling.stride;
                const qa = low / stride;
                const qb = (high - 1) / stride;
                const start = qa -| 1;
                const input = slice(u.previous, start, @min(qb + 2, u.previous.rows));
                const y = try o.matrix(qb + 1 - qa, u.upsampling.weight.shape[2]);
                const a = try o.matrix(y.rows, y.cols);
                try winograd.convRows(o, input, u.upsampling.weight, u.upsampling.bias, 1 - (qa - start), y.rows, 1, .{ .activate = .{ .y = y, .activated = a, .slope = slope } });
                const up: Matrix = .{ .data = y.data, .rows = y.rows * stride, .cols = y.cols / stride };
                const activated: Matrix = .{ .data = a.data, .rows = up.rows, .cols = up.cols };
                return .{ slice(up, low - qa * stride, high - qa * stride), slice(activated, low - qa * stride, high - qa * stride) };
            },
        }
    }
};

/// The decoder's output convolution (one channel) and tanh, run on the
/// last stage's sum as its chunks complete.
const Output = struct { waveform: []f32, weights: []const f16, kernel: usize };

fn blocks(o: Ops, source: Source, sum: Matrix, stage: usize, next_slope: f32, output: ?Output) !void {
    const resblock1 = has(o, "dec.resblocks.0.convs1.0.weight", .{});
    var reach: [block_dilations.len]usize = undefined;
    var halo: usize = 0;
    for (block_dilations, &reach, 0..) |dilations, *r, j| {
        r.* = 0;
        if (resblock1) {
            for ([_]usize{ 1, 3, 5 }, 0..) |dilation, c| {
                const index = stage * block_dilations.len + j;
                const k1 = (try o.tensor("dec.resblocks.{d}.convs1.{d}.weight", .{ index, c })).shape[1];
                const k2 = (try o.tensor("dec.resblocks.{d}.convs2.{d}.weight", .{ index, c })).shape[1];
                r.* += (k1 / 2) * dilation + k2 / 2;
            }
        } else {
            for (dilations, 0..) |dilation, c| {
                const kernel = (try o.tensor("dec.resblocks.{d}.convs.{d}.weight", .{ stage * block_dilations.len + j, c })).shape[1];
                r.* += (kernel / 2) * dilation;
            }
        }
        halo = @max(halo, r.*);
    }
    const total = source.rows();
    const chunk = @max(chunk_floats / source.cols(), 4 * halo);
    var waveform_done: usize = 0;
    var first: usize = 0;
    while (first < total) : (first += chunk) {
        defer if (output) |out| {
            // Rows whose taps all read finished sum rows.
            const end = @min(first + chunk, total);
            const ready = if (end == total) total else end -| out.kernel / 2;
            if (ready > waveform_done) {
                vector.waveform(out.waveform, sum, out.weights, out.kernel, waveform_done, ready);
                waveform_done = ready;
            }
        };
        const end = @min(first + chunk, total);
        const low = first -| halo;
        const high = @min(end + halo, total);
        const saved = o.mark();
        defer o.rewind(saved);
        // Every block's first convolution sees the same activated input.
        const region, const activated = try source.region(o, low, high);
        for (block_dilations, 0..) |dilations, j| {
            const join: vector.Join = if (j == 0) .first else if (j + 1 < block_dilations.len) .middle else .{ .last = .{
                .scale = 1.0 / @as(f32, block_dilations.len),
                .slope = next_slope,
            } };
            const block_saved = o.mark();
            defer o.rewind(block_saved);
            if (resblock1) {
                try residualBlock1(o, region, stage * block_dilations.len + j, slice(sum, first, end), first - low, join);
            } else {
                try resblock(o, region, activated, stage * block_dilations.len + j, dilations, slice(sum, first, end), first - low, join);
            }
        }
    }
}

/// ResBlock1 uses three pairs of convolutions, with a residual after each pair.
fn residualBlock1(o: Ops, x: Matrix, index: usize, sum: Matrix, offset: usize, join: vector.Join) !void {
    const state = try o.matrix(x.rows, x.cols);
    @memcpy(state.data, x.data);
    const activated = try o.matrix(x.rows, x.cols);
    for ([_]usize{ 1, 3, 5 }, 0..) |dilation, c| {
        const saved = o.mark();
        defer o.rewind(saved);
        vector.leakyInto(activated, state, slope);
        var name: [64]u8 = undefined;
        const first_name = try key(&name, "dec.resblocks.{d}.convs1.{d}", .{ index, c });
        const first_weight = try o.tensor("{s}.weight", .{first_name});
        const first = try spatial(o, activated, first_name, first_weight.shape[1] / 2 * dilation, dilation);
        vector.leakyInto(first, first, slope);
        const second_name = try key(&name, "dec.resblocks.{d}.convs2.{d}", .{ index, c });
        const second_weight = try o.tensor("{s}.weight", .{second_name});
        const second = try spatial(o, first, second_name, second_weight.shape[1] / 2, 1);
        if (c == 2) {
            vector.joinBlock(sum, slice(state, offset, offset + sum.rows), slice(second, offset, offset + sum.rows), join);
        } else {
            vector.add(state, second);
        }
    }
}

/// Rows [first, end) of `m`.
fn slice(m: Matrix, first: usize, end: usize) Matrix {
    return .{ .data = m.data[first * m.cols .. end * m.cols], .rows = end - first, .cols = m.cols };
}

/// One ResBlock2: x1 = x + conv1(leaky(x)) and conv2(leaky(x1)), whose
/// sum joins the stage sum `sum` (rows `offset` on of x). `activated` is
/// leaky(x). On Winograd, the first convolution's output transform adds x
/// and activates x1, and the second's joins the sum.
fn resblock(o: Ops, x: Matrix, activated: Matrix, index: usize, dilations: [2]usize, sum: Matrix, offset: usize, join: vector.Join) !void {
    var name: [64]u8 = undefined;
    const name0 = try key(&name, "dec.resblocks.{d}.convs.0", .{index});
    const w0 = try o.tensor("{s}.weight", .{name0});
    const b0 = try o.biasOf(name0, w0.shape[2]);
    var name_buffer: [64]u8 = undefined;
    const name1 = try key(&name_buffer, "dec.resblocks.{d}.convs.1", .{index});
    const w1 = try o.tensor("{s}.weight", .{name1});
    const pad0 = (w0.shape[1] / 2) * dilations[0];
    const pad1 = (w1.shape[1] / 2) * dilations[1];
    const x1 = try o.matrix(x.rows, x.cols);
    const t = try o.matrix(x.rows, x.cols);
    if (winograd.handles(w0.shape[1], w0.shape[0], w0.shape[2]) and winograd.handles(w1.shape[1], w1.shape[0], w1.shape[2])) {
        try winograd.convInto(o, activated, w0, b0, pad0, dilations[0], .{ .residual = .{ .y = x1, .add = x, .activated = t, .slope = slope } });
        try winograd.convInto(o, t, w1, try o.biasOf(name1, w1.shape[2]), pad1, dilations[1], .{ .join = .{ .sum = sum, .x1 = x1, .offset = offset, .join = join } });
        return;
    }
    const first = try o.conv(activated, name0, 1, pad0, dilations[0], true);
    @memcpy(x1.data, first.data);
    vector.add(x1, x);
    vector.leakyInto(t, x1, slope);
    const second = try o.conv(t, name1, 1, pad1, dilations[1], true);
    vector.joinBlock(sum, slice(x1, offset, offset + sum.rows), slice(second, offset, offset + sum.rows), join);
}

/// A stride-1 convolution with bias: Winograd for the kernels it takes
/// or splits into two it takes, packed F32 direct convolution otherwise.
fn spatial(o: Ops, x: Matrix, prefix: []const u8, pad: usize, dilation: usize) !Matrix {
    const w = try o.tensor("{s}.weight", .{prefix});
    const bias = try o.biasOf(prefix, w.shape[2]);
    if (winograd.handles(w.shape[1], w.shape[0], w.shape[2])) return winograd.conv(o, x, w, bias, pad, dilation);
    const parts = Wide.of(w) orelse return direct.conv(o, x, prefix, pad, dilation);
    if (!parts.prepared()) return direct.conv(o, x, prefix, pad, dilation);
    const kernel = w.shape[1];
    const window = dilation * (kernel - 1) + 1;
    if (x.rows + 2 * pad < window or pad < parts.head_taps * dilation) return error.InvalidFrameCount;
    const rows = x.rows + 2 * pad - window + 1;
    const y = try o.matrix(rows, w.shape[2]);
    try winograd.convRows(o, x, parts.tail, bias, pad - parts.head_taps * dilation, rows, dilation, .{ .store = y });
    const saved = o.mark();
    defer o.rewind(saved);
    const head = try o.matrix(rows, w.shape[2]);
    try winograd.convRows(o, x, parts.head, null, pad, rows, dilation, .{ .store = head });
    vector.add(y, head);
    return y;
}

/// A kernel of 8 to 14 taps as two that Winograd takes: its last seven
/// taps, and its first ones with zero taps after them up to 3, 5 or 7.
/// For ResBlock1's 11-tap kernels (Piper high) the pair costs 0.38 of the
/// direct multiply-adds. Each part's transform is found by bytes of the
/// original weights (the tail by their start, the head four bytes on), as
/// the parts themselves are built in a temporary buffer.
const Wide = struct {
    head: gguf.Tensor,
    tail: gguf.Tensor,
    head_taps: usize,

    fn of(w: gguf.Tensor) ?Wide {
        if (w.rank != 3 or w.kind != .f16) return null;
        const in, const kernel, const out = w.shape;
        if (kernel < 8 or kernel > 14 or !winograd.handles(7, in, out)) return null;
        const head_taps = kernel - 7;
        const padded: usize = if (head_taps <= 3) 3 else if (head_taps <= 5) 5 else 7;
        const tail_bytes = out * 7 * in * 2;
        const head_bytes = out * padded * in * 2;
        if (4 + head_bytes > w.bytes.len or tail_bytes > w.bytes.len) return null;
        return .{
            .head = .{ .name = "", .rank = 3, .shape = .{ in, padded, out }, .kind = .f16, .offset = 0, .bytes = @alignCast(w.bytes[4..][0..head_bytes]) },
            .tail = .{ .name = "", .rank = 3, .shape = .{ in, 7, out }, .kind = .f16, .offset = 0, .bytes = w.bytes[0..tail_bytes] },
            .head_taps = head_taps,
        };
    }

    fn prepared(p: Wide) bool {
        for (wide_prepared[0..wide_len]) |address| if (address == @intFromPtr(p.tail.bytes.ptr)) return true;
        return false;
    }
};

var wide_halves: [512 * 1024]f16 align(64) = undefined;
var wide_prepared: [64]usize = undefined;
var wide_len: usize = 0;

/// Prepare `w` as a Wide pair; false if it is not one or does not fit.
fn prepareWide(w: gguf.Tensor) !bool {
    const parts = Wide.of(w) orelse return false;
    if (parts.prepared()) return true;
    const in, const kernel, const out = w.shape;
    if (out * 7 * in > wide_halves.len or wide_len == wide_prepared.len) return false;
    const source = try w.halves();
    inline for (.{ .tail, .head }) |which| {
        const part = @field(parts, @tagName(which));
        const taps = part.shape[1];
        const first: usize = if (which == .tail) parts.head_taps else 0;
        const used: usize = if (which == .tail) 7 else parts.head_taps;
        const buffer = wide_halves[0 .. out * taps * in];
        @memset(buffer, 0);
        for (0..out) |o| {
            @memcpy(buffer[o * taps * in ..][0 .. used * in], source[(o * kernel + first) * in ..][0 .. used * in]);
        }
        const content: gguf.Tensor = .{ .name = "", .rank = 3, .shape = part.shape, .kind = .f16, .offset = 0, .bytes = @alignCast(std.mem.sliceAsBytes(buffer)) };
        try winograd.prepareAs(content, part);
    }
    wide_prepared[wide_len] = @intFromPtr(parts.tail.bytes.ptr);
    wide_len += 1;
    return true;
}

test {
    _ = phonemes;
}
