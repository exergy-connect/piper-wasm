# Nikki Cain Piper training (Kaggle)

This folder contains two Kaggle notebooks for a private, single-speaker Piper fine-tune using Nikki Cain's LibriVox recording of *The Female American*:

- `transcribe_additional.ipynb` transcribes all 23 chapters with Whisper large-v3-turbo and saves the time of every word in `nikki_words.jsonl`, next to the chapter audio.
- `train_nikki_piper.ipynb` cuts the clips from those words and fine-tunes Piper.

## Use

1. Run `kaggle kernels push -p kaggle-nikki-training` with Kaggle GPU and internet enabled, and wait for the transcription to finish. This is needed once.
2. Push the training chunks as described below. They read the transcription notebook's output.

Automatic transcripts should be spot-checked; Whisper can still make recognition errors.

## How clips are cut

The first dataset (561 segments of chapters 1–5, and the clips made from them) cut audio at Whisper's segment times. Those often come before the last word has faded, and most segments stop mid-sentence, so the voice learned to end abruptly. Clips are now cut only inside pauses of at least 0.2 s that are found in the audio, at the end of a sentence where possible, and keep up to 0.25 s of quiet after the last word. Clips without at least 0.1 s of quiet at the end are rejected. The `[clips]` lines in the training log show what was kept for each chapter.

`DATA_VERSION` in `train_nikki_piper.py` marks which clips a checkpoint was trained on. Checkpoints from another version are ignored, so the first chunk after a change starts again from the Lessac voice. Raise it whenever the clips change.

LibriVox states its recordings are public domain in the US. Check local status elsewhere. Keep the dataset/model private unless distribution is appropriate.

## Chunked training (since 2026-12-21)

Training runs in chunks of about 180 minutes each by default. Pass `--minutes N` to `push-training.sh` to choose a different budget. Each chunk writes these files to its output:

- `state/last.ckpt`: the checkpoint the next chunk resumes from
- `state/progress.jsonl`: every 100 batches and every epoch end, with the losses
- `state/summary.json`: epochs done, minutes per epoch, and the estimated GPU hours left
- `state/split.json` (from chunk 10): which clips are held out for validation. Later chunks hold out the same ones, so their validation losses can be compared. Chunks 1–8 held out other clips, so their losses cannot be compared with later ones
- `samples/chunkNN-epochE/*.wav`: three fixed test sentences
- `en_US-nikki-cain-medium.onnx` and its `.onnx.json`: the voice as of this chunk

Kaggle rejects a notebook as its own input, so chunks alternate between two notebooks:

| Chunk | Command | Kernel | Resumes from |
|---|---|---|---|
| 1 | `./push-training.sh a --fresh` | `nikki-cain-piper-gpu-training` (A) | Lessac |
| 2, 4, 6, … | `./push-training.sh b` | `nikki-cain-piper-chunks-b` (B) | A |
| 3, 5, 7, … | `./push-training.sh a` | `nikki-cain-piper-gpu-training` (A) | B |

The script writes the Kaggle metadata for the chosen notebook; add `--dry-run` to see it without pushing. Start again with `a --fresh` whenever `DATA_VERSION` changes.

Push the next chunk after the previous one finishes. Fetch just the small files:

```sh
kaggle kernels output exergyconnect/<kernel> -p chunks/chunkNN \
  --file-pattern '(progress\.jsonl|summary\.json|\.wav|\.log)$'
```

`RECIPE` marks the model options a checkpoint was trained with. Recipe 2, from chunk 9, adds Piper's spectral discriminator (`use_mrd`) and doubles `segment_size` to 16384, to reduce a metallic sound. After a recipe change the next chunk starts a new run from the previous chunk's weights, so epochs count from 0 again.

`max_epochs` is computed on the first chunk of a recipe for about 75 vocoder passes and carried forward in `summary.json`. Piper re-derives the learning-rate anneal from it on every resume.
