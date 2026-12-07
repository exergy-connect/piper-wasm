const encoder = new TextEncoder();
const errors = [
    "",
    "Invalid or unsupported Piper GGUF voice",
    "No Piper voice loaded",
    "Expected IPA containing phonemes from the voice",
    "IPA exceeds the phoneme limit",
    "Speech exceeds the decoder frame limit",
    "Piper synthesis failed",
    "Speech speed must be between 0.5 and 2",
];

function check(status) {
    if (status !== 0) throw new Error(errors[status] ?? `Piper error ${status}`);
}

/**
 * Load one voice. Pass a WebAssembly.Module or Wasm binary as `wasm`,
 * and an ArrayBuffer or Uint8Array containing the converted GGUF as `voice`.
 */
export async function createPiper(wasm, voice) {
    const result = await WebAssembly.instantiate(wasm);
    const api = (result.instance ?? result).exports;
    const weights = voice instanceof Uint8Array ? voice : new Uint8Array(voice);
    if (weights.byteLength > api.piper_weights_capacity()) {
        throw new RangeError("Piper voice exceeds the weight buffer");
    }
    new Uint8Array(api.memory.buffer, api.piper_weights_ptr(), weights.byteLength).set(weights);
    check(api.piper_load(weights.byteLength));

    return {
        sampleRate: api.piper_sample_rate(),
        espeakVoice: new TextDecoder().decode(new Uint8Array(
            api.memory.buffer, api.piper_espeak_voice_ptr(), api.piper_espeak_voice_len(),
        )),
        /** Synthesize IPA at 0.5–2x speed and return a copy of the mono Float32 PCM. */
        speak(ipa, seed = 0n, speed = 1) {
            if (typeof ipa !== "string") throw new TypeError("Piper expects an IPA string");
            if (!Number.isFinite(speed) || speed < 0.5 || speed > 2) {
                throw new RangeError("Speech speed must be between 0.5 and 2");
            }
            check(api.piper_set_speed(speed));
            const input = new Uint8Array(api.memory.buffer, api.piper_ipa_ptr(), api.piper_ipa_capacity());
            const { read, written } = encoder.encodeInto(ipa, input);
            if (read !== ipa.length) throw new RangeError("IPA exceeds the input buffer");
            check(api.piper_speak(written, seed));
            return new Float32Array(
                api.memory.buffer,
                api.piper_samples_ptr(),
                api.piper_samples_len(),
            ).slice();
        },
    };
}
