import { createPiper } from "./piper.mjs";

let piper;
let phonemizer;

/** Silence between sentences, in the WAV and in streamed playback. */
const pauseSeconds = 0.15;

// Messages arrive in order, and each handler finishes before the next runs.
let queue = Promise.resolve();
self.onmessage = ({ data }) => {
    queue = queue.then(() => handle(data));
};

async function handle(message) {
    try {
        if (message.type === "load") {
            await load(message.voice);
            self.postMessage({ type: "ready", sampleRate: piper.sampleRate, espeak: piper.espeakVoice });
            return;
        }
        if (!piper) return;
        const start = performance.now();
        const text = message.text.trim();
        if (!text) throw new Error("Type something to speak.");
        const sampleRate = piper.sampleRate;
        const sentences = message.format === "ipa" ? [text] : phonemize(text);
        const pause = new Float32Array(Math.round(sampleRate * pauseSeconds));
        const pcm = [];
        // Each sentence goes to the page as soon as it is ready, so playback
        // starts after the first one instead of after the whole text.
        for (const [index, ipa] of sentences.entries()) {
            const part = piper.speak(ipa, 42n + BigInt(index), message.speed ?? 1);
            if (index !== 0) pcm.push(pause);
            pcm.push(part);
            self.postMessage({ type: "chunk", id: message.id, pcm: part, sampleRate, ms: Math.round(performance.now() - start) });
        }
        const samples = pcm.reduce((total, part) => total + part.length, 0);
        self.postMessage({
            type: "audio",
            id: message.id,
            wav: makeWav(pcm, samples, sampleRate),
            seconds: samples / sampleRate,
            ms: Math.round(performance.now() - start),
        });
    } catch (error) {
        self.postMessage({ error: error.message, id: message.id });
    }
}

// The voice is a File or a URL. eSpeak NG loads with it when the voice
// names a language, so plain text is ready as soon as the voice is.
async function load(voice) {
    const [wasm, weights] = await Promise.all([
        download("./piper.wasm"),
        voice instanceof Blob ? voice.arrayBuffer() : download(voice),
    ]);
    piper = await createPiper(wasm, weights);
    if (piper.espeakVoice) {
        const { createEspeak } = await import("./spellophone/dist/browser.js");
        const dataUrl = new URL("./spellophone/espeak-ng-data/", import.meta.url);
        const engine = await createEspeak({ dataUrl });
        try {
            await engine.loadVoice(piper.espeakVoice);
        } catch (error) {
            engine.dispose();
            throw error;
        }
        phonemizer = engine;
    }
}

async function download(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Could not fetch ${new URL(url, self.location.href).pathname} (HTTP ${response.status})`);
    return response.arrayBuffer();
}

function phonemize(text) {
    if (!phonemizer) throw new Error("This voice has no eSpeak language. Select IPA input.");
    const sentences = [];
    const segmenter = new Intl.Segmenter(undefined, { granularity: "sentence" });
    for (const { segment } of segmenter.segment(text)) {
        const ipa = phonemizer.phonemes(segment)
            .replace(/\([a-z]{2,3}(?:-[a-z0-9]+)*\)/g, "")
            .replace(/\s+/g, " ").trim();
        if (ipa) sentences.push(ipa + (segment.trim().match(/[.!?]+$/u)?.[0] ?? ""));
    }
    if (!sentences.length) throw new Error("The text produced no speech phonemes.");
    return sentences;
}

function makeWav(pcm, samples, sampleRate) {
    const bytesPerSample = 2;
    const dataSize = samples * bytesPerSample;
    const bytes = new Uint8Array(44 + dataSize);
    const view = new DataView(bytes.buffer);
    const encoder = new TextEncoder();
    bytes.set(encoder.encode("RIFF"), 0);
    view.setUint32(4, bytes.length - 8, true);
    bytes.set(encoder.encode("WAVEfmt "), 8);
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * bytesPerSample, true);
    view.setUint16(32, bytesPerSample, true);
    view.setUint16(34, bytesPerSample * 8, true);
    bytes.set(encoder.encode("data"), 36);
    view.setUint32(40, dataSize, true);
    let offset = 44;
    for (const part of pcm) {
        for (const value of part) {
            const sample = Math.max(-1, Math.min(1, value));
            view.setInt16(offset, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
            offset += bytesPerSample;
        }
    }
    return new Blob([bytes], { type: "audio/wav" });
}
