# Piper Wasm

Piper voice inference in the browser using the Zig VITS implementation from
[micro-root](https://github.com/exergy-connect/micro-root). The demo accepts
plain text or IPA. Phonemization and synthesis run locally in a Web Worker.

## Run the demo

Serve the checked-in assets over HTTP:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open http://127.0.0.1:8000/, select a voice, enter text, and press **Speak**.
Italian Paola, Italian Serena High, US English Nikki Cain and LJSpeech, French
MLS speaker 1840 and Siwis, and Spanish davefx (Spain) and ald (Mexico)
(medium quality) are included. Select **Other file...**
to use another converted single-speaker Piper GGUF voice. The browser needs
WebAssembly SIMD and about 450 MiB of linear memory for the inference module.

Use the Speed slider for 0.5×–2× speech; the setting applies to newly queued
speech, replay, and downloaded WAV audio. The browser remembers your selection.
The JavaScript API accepts `piper.speak(ipa, seed, speed)` with speed defaulting
to 1. The WASM API exposes `piper_set_speed(speed)` with the same range.

For GitHub Pages, publish the `/docs` folder on `main`.

## Browser agents

The demo exposes WebMCP tools for listing voices and generating WAV audio from
text. The [agent guide](docs/AGENTS.md) covers browser access and the language,
voice, quality, and speed parameters.

## Rebuild

Use Zig 0.17.1 and Node.js 24 or later:

```sh
zig build --prefix docs
npm ci
./tools/copy-phonemizer.sh
```

The [Piper converter](src/llm/tts/piper/convert.py) uses Python 3.11 or later
with `onnx`, `numpy`, and `gguf`. Pass a supported ONNX file with its
`.onnx.json` next to it, plus the destination GGUF path. The converter checks
the source model's SHA-256. When adding a bundled voice, add it to
[the voice catalog](docs/voices/voices.json).

## Voice catalog

[`docs/voices/voices.json`](docs/voices/voices.json) lists the bundled voices.
The demo reads it, and so can other pages: it is published at
https://exergy-connect.github.io/piper-wasm/voices/voices.json, and a page that
loads its voice list from there picks up new voices without a change of its own.
Each entry has:

| Field | Meaning |
| --- | --- |
| `file` | The GGUF file in `docs/voices/`, named `piper-<language>_<REGION>-<voice>-<quality>.gguf`. |
| `name` | The name to show, such as `Nicci` for the Nikki Cain voice. |
| `language` | The voice's language tag, such as `en-US` or `it-IT`. |
| `quality` | The Piper quality tier: `x_low`, `low`, `medium` or `high`. |
| `default` | `true` on the voice a page should pick for its language; at most one per language. |

## Third-party resources

- The demo's eSpeak NG Wasm runtime and language data come from
  [Spellophone v0.2.1](https://github.com/Spelling-Creator/spellophone/tree/v0.2.1).
  See its [license](docs/spellophone/LICENSE) and [corresponding source and build scripts](https://github.com/Spelling-Creator/spellophone/tree/6d51a872d54a773e4969d7130fdaed665b2d6d18).
- The GGUF files convert Piper's [LJSpeech Medium](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/ljspeech/medium/MODEL_CARD)
  and [Paola Medium](docs/voices/piper-it_IT-paola-medium.MODEL_CARD)
  voices. See their model cards for training and dataset attribution.
- [Serena High](https://huggingface.co/rhasspy/piper-voices/blob/main/it/it_IT/serena/high/MODEL_CARD)
  was trained on the Serena synthetic Italian dataset (CC-BY-4.0). Its
  [model card](docs/voices/piper-it_IT-serena-high.MODEL_CARD) is included.
- The bundled French voices use training datasets that permit commercial use
  with attribution under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  [MLS 1840 Medium](docs/voices/piper-fr_FR-mls_1840-medium.MODEL_CARD) uses
  Multilingual LibriSpeech. [Siwis Medium](docs/voices/piper-fr_FR-siwis-medium.MODEL_CARD)
  uses the SIWIS French Speech Synthesis Database and the Hi-Fi TTS base.
- The Spanish voices are public domain. [davefx Medium](docs/voices/piper-es_ES-davefx-medium.MODEL_CARD)
  was trained on Dave's CC0 recordings from the Nabu Casa Voice Datasets, and
  [ald Medium](docs/voices/piper-es_MX-ald-medium.MODEL_CARD) on the Ald Mexican
  Spanish dataset under the Unlicense. Both start from Piper's CC0 rdh base model.
- US English Nikki Cain is an early fine-tune checkpoint based on Nikki Cain's
  LibriVox reading of *The Female American*. See its
  [model card](docs/voices/piper-en_US-nikki-cain-medium.MODEL_CARD) for origin
  and training details.
