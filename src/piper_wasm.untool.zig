//! Synchronous IPA-to-PCM inference for a single voice per Wasm instance.
const std = @import("std");
const piper = @import("llm/tts/piper/model.untool.zig");

const Status = enum(u32) {
    ok,
    invalid_voice,
    voice_not_loaded,
    invalid_ipa,
    too_many_phonemes,
    too_many_frames,
    synthesis_failed,
    invalid_speed,
};

var weights: [piper.max_weight_bytes]u8 align(64) = undefined;
var scratch_buffer: [piper.scratch_bytes]u8 align(64) = undefined;
var ipa: [1024]u8 = undefined;
var voice: piper.Voice = .{};
var loaded = false;
var samples: []const f32 = &.{};
var speed: f32 = 1.0;

/// Speech rate multiplier: 1 is the voice default; higher values speak faster.
export fn piper_set_speed(value: f32) Status {
    if (!std.math.isFinite(value) or value < 0.5 or value > 2.0) return .invalid_speed;
    speed = value;
    return .ok;
}

export fn piper_weights_ptr() [*]u8 {
    return &weights;
}

export fn piper_weights_capacity() usize {
    return weights.len;
}

export fn piper_load(length: usize) Status {
    loaded = false;
    samples = &.{};
    if (length == 0 or length > weights.len) return .invalid_voice;
    voice.load(weights[0..length]) catch return .invalid_voice;
    if (voice.sample_rate == 0) return .invalid_voice;
    loaded = true;
    return .ok;
}

export fn piper_sample_rate() u32 {
    return if (loaded) voice.sample_rate else 0;
}

fn espeakVoice() []const u8 {
    return if (loaded) voice.model.string("piper.espeak-voice") orelse "" else "";
}

export fn piper_espeak_voice_ptr() usize {
    const name = espeakVoice();
    return if (name.len == 0) 0 else @intFromPtr(name.ptr);
}

export fn piper_espeak_voice_len() usize {
    return espeakVoice().len;
}

export fn piper_ipa_ptr() [*]u8 {
    return &ipa;
}

export fn piper_ipa_capacity() usize {
    return ipa.len;
}

export fn piper_speak(length: usize, seed: u64) Status {
    samples = &.{};
    if (!loaded) return .voice_not_loaded;
    if (length == 0) return .invalid_ipa;
    if (length > ipa.len) return .too_many_phonemes;
    const input = ipa[0..length];
    if (!std.unicode.utf8ValidateSlice(input)) return .invalid_ipa;
    var scratch = std.heap.FixedBufferAllocator.init(&scratch_buffer);
    piper.profile = .{};
    var scales = voice.scales;
    scales.length /= speed;
    samples = voice.speak(&scratch, input, scales, seed) catch |err| return switch (err) {
        error.NoPhonemes, error.InvalidUtf8 => .invalid_ipa,
        error.TooManyPhonemes => .too_many_phonemes,
        error.TooManyFrames => .too_many_frames,
        else => .synthesis_failed,
    };
    return .ok;
}

export fn piper_samples_ptr() usize {
    return if (samples.len == 0) 0 else @intFromPtr(samples.ptr);
}

export fn piper_samples_len() usize {
    return samples.len;
}
