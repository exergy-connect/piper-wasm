const voicePattern = /^piper-([a-z]{2,3}_[A-Z]{2})-(.+)-(x_low|low|medium|high)\.gguf$/;
const qualities = ["x_low", "low", "medium", "high"];

export function describeVoice(filename) {
    const match = voicePattern.exec(filename);
    if (!match) return undefined;
    const [, locale, voice, quality] = match;
    return { filename, language: locale.replace("_", "-"), voice, quality };
}

// A voices.json entry, or a bare filename, as list_voices reports it
function catalogVoice(entry) {
    const file = typeof entry === "string" ? entry : entry?.file;
    const voice = describeVoice(file);
    if (!voice) return undefined;
    if (typeof entry?.name === "string" && entry.name) voice.name = entry.name;
    if (entry?.default === true) voice.default = true;
    return voice;
}

export async function registerPiperTools(catalog, synthesize) {
    const modelContext = document.modelContext ?? navigator.modelContext;
    if (!modelContext?.registerTool) return;
    const voices = catalog.map(catalogVoice).filter(Boolean);

    await modelContext.registerTool({
        name: "list_voices",
        description: "List the bundled Piper voices, language tags, and model quality tiers available for generate_audio.",
        inputSchema: { type: "object", properties: {} },
        execute: () => ({ voices }),
        annotations: { readOnlyHint: true },
    });
    await modelContext.registerTool({
        name: "generate_audio",
        description: "Convert plain text into a downloadable PCM WAV using a bundled Piper voice. Use list_voices for valid combinations. The audio is generated locally without autoplay.",
        inputSchema: {
            type: "object",
            properties: {
                text: { type: "string", minLength: 1, description: "The plain text to speak." },
                language: { type: "string", description: "Language or locale, such as it or en-US." },
                voice: { type: "string", description: "Voice name, such as serena or Nicci, or the exact bundled GGUF filename." },
                quality: { type: "string", enum: qualities, description: "Piper voice model quality tier." },
                speed: { type: "number", minimum: 0.5, maximum: 2, default: 1.0, description: "Speech speed multiplier." },
            },
            required: ["text"],
            additionalProperties: false,
        },
        async execute(input, { signal } = {}) {
            if (!input || typeof input !== "object" || Array.isArray(input) ||
                Object.keys(input).some((key) => !["text", "language", "voice", "quality", "speed"].includes(key))) {
                return { error: "Expected text and optional language, voice, quality, and speed." };
            }
            const { text, language, voice, quality, speed = 1.0 } = input;
            if (typeof text !== "string" || !text.trim()) return { error: "Provide non-empty text." };
            for (const [key, value] of Object.entries({ language, voice, quality })) {
                if (value !== undefined && (typeof value !== "string" || !value.trim())) {
                    return { error: `${key} must be a non-empty string.` };
                }
            }
            if (quality !== undefined && !qualities.includes(quality)) return { error: "Invalid quality tier." };
            if (!Number.isFinite(speed) || speed < 0.5 || speed > 2) {
                return { error: "Speed must be a number between 0.5 and 2." };
            }
            const locale = language?.trim().replaceAll("_", "-").toLowerCase();
            const name = voice?.trim().toLowerCase();
            const selected = voices.find((entry) => {
                const tag = entry.language.toLowerCase();
                return (!locale || tag === locale || tag.split("-")[0] === locale) &&
                    (!name || entry.voice.toLowerCase() === name || entry.name?.toLowerCase() === name || entry.filename.toLowerCase() === name) &&
                    (!quality || entry.quality === quality);
            });
            if (!selected) return { error: "No bundled voice matches those parameters. Call list_voices." };
            try {
                return { ...selected, ...await synthesize(selected.filename, text.trim(), speed, signal) };
            } catch (error) {
                if (signal?.aborted) throw error;
                return { error: error instanceof Error ? error.message : String(error) };
            }
        },
    });
}
