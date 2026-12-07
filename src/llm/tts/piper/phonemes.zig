//! IPA to Piper phoneme IDs. The voice's `piper.phonemes` metadata lists
//! "<id>\t<symbol>" lines, as convert.py writes them from the voice's
//! phoneme_id_map; symbols of more than one codepoint are its vowel clusters.
//! The engine server's eSpeak NG IPA (tools/engine_server/kokoro.py) writes
//! affricates and diphthongs as single letters for Kokoro; they are spelled
//! out again here, as eSpeak NG writes them for Piper.
const std = @import("std");

pub const max_symbols = 256;

const pad = 0;
const bos = 1;
const eos = 2;

/// Kokoro's single-letter spellings and typed lookalikes, and the eSpeak NG
/// output a Piper voice was trained on.
const spellings = [_][2][]const u8{
    .{ "\u{2a3}", "dz" },
    .{ "\u{2a4}", "d\u{292}" },
    .{ "\u{2a6}", "ts" },
    .{ "\u{2a7}", "t\u{283}" },
    .{ "\u{2a8}", "t\u{255}" },
    .{ "\u{2a5}", "d\u{291}" },
    .{ "S", "ss" },
    .{ "I", "a\u{26a}" },
    .{ "W", "a\u{28a}" },
    .{ "A", "e\u{26a}" },
    .{ "O", "o\u{28a}" },
    .{ "Q", "\u{259}\u{28a}" },
    .{ "Y", "\u{254}\u{26a}" },
    .{ "g", "\u{261}" },
    .{ "'", "\u{2c8}" },
};

pub const Table = struct {
    symbols: [max_symbols][]const u8 = undefined,
    ids: [max_symbols]u8 = undefined,
    len: usize = 0,
    /// The longest symbol, in codepoints.
    longest: usize = 1,

    pub fn parse(table: *Table, text: []const u8) !void {
        table.len = 0;
        table.longest = 1;
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |line| {
            const tab = std.mem.indexOfScalar(u8, line, '\t') orelse return error.InvalidPhonemeMap;
            const symbol = line[tab + 1 ..];
            const id = std.fmt.parseInt(u8, line[0..tab], 10) catch return error.InvalidPhonemeMap;
            const codepoints = std.unicode.utf8CountCodepoints(symbol) catch return error.InvalidPhonemeMap;
            if (codepoints == 0 or table.len == max_symbols) return error.InvalidPhonemeMap;
            table.symbols[table.len] = symbol;
            table.ids[table.len] = id;
            table.len += 1;
            table.longest = @max(table.longest, codepoints);
        }
        for ([_]u8{ pad, bos, eos }) |id| {
            if (std.mem.indexOfScalar(u8, table.ids[0..table.len], id) == null) return error.InvalidPhonemeMap;
        }
    }

    fn find(table: *const Table, symbol: []const u8) ?u8 {
        for (table.symbols[0..table.len], table.ids[0..table.len]) |s, id| {
            if (std.mem.eql(u8, s, symbol)) return id;
        }
        return null;
    }

    /// The IDs for `ipa`, Piper's way: BOS, then each known phoneme followed
    /// by PAD, then EOS. Unknown symbols are skipped. Vowel clusters match
    /// longest first.
    pub fn encode(table: *const Table, ipa: []const u8, out: []u16) ![]u16 {
        var spelled: [1024]u8 = undefined;
        const text = try spell(ipa, &spelled);
        if (out.len < 3) return error.TooManyPhonemes;
        out[0] = bos;
        out[1] = pad;
        var len: usize = 2;
        var phonemes: usize = 0;
        var at: usize = 0;
        while (at < text.len) {
            var match: ?struct { usize, u8 } = null;
            var n = table.longest;
            while (n > 0) : (n -= 1) {
                const end = advance(text, at, n) orelse continue;
                if (table.find(text[at..end])) |id| {
                    match = .{ end, id };
                    break;
                }
            }
            if (match) |found| {
                if (len + 3 > out.len) return error.TooManyPhonemes;
                out[len] = found[1];
                out[len + 1] = pad;
                len += 2;
                phonemes += 1;
                at = found[0];
            } else {
                at = advance(text, at, 1) orelse return error.InvalidUtf8;
            }
        }
        if (phonemes == 0) return error.NoPhonemes;
        out[len] = eos;
        return out[0 .. len + 1];
    }
};

/// The byte offset `n` codepoints after `at`, or null past the end.
fn advance(text: []const u8, at: usize, n: usize) ?usize {
    var end = at;
    for (0..n) |_| {
        if (end >= text.len) return null;
        end += std.unicode.utf8ByteSequenceLength(text[end]) catch return null;
        if (end > text.len) return null;
    }
    return end;
}

fn spell(ipa: []const u8, buffer: []u8) ![]const u8 {
    if (!std.unicode.utf8ValidateSlice(ipa)) return error.InvalidUtf8;
    var len: usize = 0;
    var at: usize = 0;
    outer: while (at < ipa.len) {
        for (spellings) |pair| {
            if (std.mem.startsWith(u8, ipa[at..], pair[0])) {
                if (len + pair[1].len > buffer.len) return error.TooManyPhonemes;
                @memcpy(buffer[len..][0..pair[1].len], pair[1]);
                len += pair[1].len;
                at += pair[0].len;
                continue :outer;
            }
        }
        const n = std.unicode.utf8ByteSequenceLength(ipa[at]) catch unreachable;
        if (len + n > buffer.len) return error.TooManyPhonemes;
        @memcpy(buffer[len..][0..n], ipa[at..][0..n]);
        len += n;
        at += n;
    }
    return buffer[0..len];
}

test "Italian IPA becomes Piper IDs" {
    var table: Table = .{};
    try table.parse("0\t_\n1\t^\n2\t$\n3\t \n8\t,\n14\ta\n27\to\n32\tt\n96\t\u{283}\n120\t\u{2c8}\n74\t\u{26a}\n161\ta\u{26a}");
    var out: [32]u16 = undefined;
    // "ciao, mai" with Kokoro's affricate letter.
    const ids = try table.encode("\u{2a7}\u{2c8}ao, m\u{2c8}a\u{26a}", &out);
    try std.testing.expectEqualSlices(u16, &.{ 1, 0, 32, 0, 96, 0, 120, 0, 14, 0, 27, 0, 8, 0, 3, 0, 120, 0, 161, 0, 2 }, ids);
}
