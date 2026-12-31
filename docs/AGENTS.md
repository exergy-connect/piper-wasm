# Piper browser tools

Open [the Piper demo](https://exergy-connect.github.io/piper-wasm/) in a browser
with WebMCP enabled and attach your browser agent to that tab. Discover the
page's tools through the agent or the browser's WebMCP tooling.
[Chrome WebMCP setup and testing](https://developer.chrome.com/docs/ai/webmcp/imperative-api)

1. Call `list_voices` with `{}` to get the current bundled voice catalog.
2. Call `generate_audio` with the text and the desired voice filters.
3. Save the WAV using the page's **Download WAV** link or fetch the returned
   `audioUrl` from the page context. Use **Replay** to hear it in the tab.

| Parameter | Accepted values |
| --- | --- |
| `text` | Required. Non-empty plain text to speak. |
| `language` | Optional. A language such as `it` or a locale such as `en-US`. Underscores are also accepted. |
| `voice` | Optional. A voice name such as `serena` or `Nicci`, or the exact GGUF filename returned by `list_voices`. |
| `quality` | Optional. A Piper model tier, one of `x_low`, `low`, `medium`, or `high`. Available tiers depend on the voice catalog. |
| `speed` | Optional. Speech speed multiplier from `0.5` to `2.0`. Defaults to `1.0` (normal speed). |

All supplied filters must match the same model. Omitted filters allow any value.
When multiple models match, the first one in the catalog is used. Quality
selects the voice model. Audio is rendered at the requested speed as mono 16-bit PCM
WAV at the model's native sample rate.

```json
{
  "text": "Buongiorno! Come stai?",
  "language": "it-IT",
  "voice": "serena",
  "quality": "high",
  "speed": 1.0
}
```

A successful result includes `audioUrl`, `mimeType`, `durationSeconds`,
`sampleRate`, and the resolved `language`, `voice`, `quality`, and `filename`.
Save the WAV before generating another result or closing the tab. The
`blob:` URL is scoped to the page's browser context and points to the latest
completed WAV. Use sequential calls and save each result before requesting
the next, since switching voices interrupts synthesis in progress.

If a call returns `error`, check the message and consult `list_voices` for
supported combinations. Synthesis runs in the page's Web Worker, and the
first use of a voice may wait for its model to load.
