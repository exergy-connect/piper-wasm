from pathlib import Path
import csv
import math
import os
import shutil
import signal
import subprocess
import wave
import json

import numpy as np
import torch
from scipy.io import wavfile

ROOT = Path('/tmp/nikki')  # staged clips stay out of the notebook output
ROOT.mkdir(parents=True, exist_ok=True)


def run(args, cwd=None, minutes=10):
    """Run a command; after the time limit, kill it and everything it started."""
    args = [str(x) for x in args]
    process = subprocess.Popen(args, cwd=cwd, start_new_session=True)
    try:
        code = process.wait(timeout=minutes * 60)
    except BaseException:
        os.killpg(process.pid, signal.SIGKILL)
        raise
    if code:
        raise subprocess.CalledProcessError(code, args)


# ---------------------------------------------------------------------------
# Clip cutting. Whisper's segment times often end before the last word has
# faded, and most segments stop mid-sentence, so a voice trained on them never
# learns to end in silence. Clips are therefore built from Whisper's words and
# cut only inside real pauses, which are found in the audio itself.
# ---------------------------------------------------------------------------

DATA_VERSION = 2      # raise when the clips change; older checkpoints are then ignored
CLIP_RATE = 22050
FRAME_SAMPLES = 220   # samples per loudness frame, about 10 ms
FRAME = FRAME_SAMPLES / CLIP_RATE  # seconds
QUIET_RATIO = 0.06    # a frame this far below typical speech (-24 dB) is quiet
MIN_PAUSE = 0.20      # shortest pause a clip may be cut in
KEEP_BEFORE = 0.15    # quiet kept before the first word
KEEP_AFTER = 0.25     # quiet kept after the last word
MIN_TAIL = 0.10       # every clip must end in at least this much quiet
SEARCH = 0.35         # how far Whisper's word times may be from the pause
MIN_CLIP = 1.0
MAX_CLIP = 15.0
CLOSERS = '"\'\u201d\u2019)'


def find_pauses(pcm):
    """Quiet runs of at least MIN_PAUSE as (start, end) seconds, and the quiet flags."""
    frames = pcm[:len(pcm) // FRAME_SAMPLES * FRAME_SAMPLES].reshape(-1, FRAME_SAMPLES).astype(np.float32) / 32768
    level = np.sqrt((frames ** 2).mean(axis=1))
    quiet = level < QUIET_RATIO * np.percentile(level, 70)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], quiet.astype(np.int8), [0]))))
    runs = edges.reshape(-1, 2) * FRAME
    return runs[runs[:, 1] - runs[:, 0] >= MIN_PAUSE - 1e-6], quiet


def ending(word):
    """The punctuation mark that ends a word, if any."""
    last = word['word'].strip().rstrip(CLOSERS)[-1:]
    return last if last in tuple('.!?,;:') else ''


def assign_pauses(words, pauses):
    """The pause after each word, or None.

    Whisper's word times can be off by a syllable or stretch over a pause, so a
    pause goes to the nearest gap between two words. It is left unused when a
    second gap is about as near, since the text could then not be split safely."""
    begins = np.array([a['end'] for a in words])
    ends = np.array([b['start'] for b in words[1:]] + [np.inf])
    ends = np.maximum(begins, ends)
    bonus = np.array([0.15 if ending(w) else 0.0 for w in words])
    found = [None] * len(words)
    for start, end in pauses:
        near = np.arange(np.searchsorted(ends, start - 1), np.searchsorted(begins, end + 1))
        if not len(near):
            continue
        # From the word gap to the pause: zero when they overlap.
        distance = np.maximum(np.maximum(start - ends[near], begins[near] - end), 0)
        # A stretched word leaves several gaps touching the pause; the gap whose
        # preceding word ends nearest the pause's start is then the best one.
        distance = distance + 0.5 * np.abs(begins[near] - start) - bonus[near]
        order = np.argsort(distance, kind='stable')
        if distance[order[0]] > SEARCH or (len(order) > 1 and distance[order[1]] - distance[order[0]] < 0.05):
            continue
        found[near[order[0]]] = (float(start), float(end))
    return found


def plan_clips(words, pauses, quiet):
    """Clips of consecutive words that start and end in pauses, and the words left out."""
    after = assign_pauses(words, pauses)
    lead = [p for p in pauses if p[0] < words[0]['end']]
    before = (float(lead[-1][0]), float(lead[-1][1])) if lead else (0.0, 0.0)
    clips, dropped, i = [], 0, 0
    while i < len(words):
        begin = max(before[1] - KEEP_BEFORE, before[0])
        sentence = clause = breath = None
        for j in range(i, len(words)):
            if words[j]['end'] - begin > MAX_CLIP + 1:
                break
            if after[j] and MIN_CLIP <= after[j][0] - begin <= MAX_CLIP:
                mark = ending(words[j])
                if mark in ('.', '!', '?'):
                    sentence = j
                    break
                if mark:
                    clause = j
                else:
                    breath = j
            if j + 1 < len(words):
                # Speech between two words that Whisper did not transcribe.
                gap = quiet[int((words[j]['end'] + 0.2) / FRAME):int(max(words[j + 1]['start'] - 0.2, 0) / FRAME)]
                if (~gap).sum() * FRAME > 0.3:
                    break
        # The book's sentences can outlast MAX_CLIP. Those are split at a clause,
        # or else wherever the reader paused, which is then written as a comma.
        last = next((k for k in (sentence, clause, breath) if k is not None), None)
        if last is None:
            # No clean clip starts here; go on after the next usable pause.
            last = next((k for k in range(i, len(words)) if after[k]), len(words) - 1)
            dropped += last + 1 - i
        else:
            # Whisper's words carry their own spaces: ' four', '-and', '-twentieth'.
            text = ' '.join(''.join(w['word'] for w in words[i:last + 1]).split())
            if not ending(words[last]):
                text += ','
            clips.append({'start': begin, 'end': min(after[last][0] + KEEP_AFTER, after[last][1]), 'text': text})
        before = after[last]
        i = last + 1
    return clips, dropped


def cut_clips(name, words, pcm, target_wavs):
    """Write one chapter's clips; returns (clip id, text) rows and the seconds kept."""
    pauses, quiet = find_pauses(pcm)
    clips, dropped = plan_clips(words, pauses, quiet)
    tail_frames = round(MIN_TAIL / FRAME)
    rows, rejected, seconds = [], 0, 0.0
    for index, clip in enumerate(clips):
        last = int(clip['end'] / FRAME + 1e-6)
        speed = len(clip['text']) / (clip['end'] - clip['start'])
        # A clip with a loud tail, or with far too much or too little text for
        # its length, does not match its transcript.
        if not quiet[last - tail_frames:last].all() or not 5 <= speed <= 25:
            rejected += 1
            continue
        clip_id = f'{name}-{index:04d}'
        audio = pcm[int(clip['start'] * CLIP_RATE):int(clip['end'] * CLIP_RATE)]
        wavfile.write(target_wavs / f'{clip_id}.wav', CLIP_RATE, audio)
        rows.append((clip_id, clip['text']))
        seconds += clip['end'] - clip['start']
    print(f'[clips] {name}: {len(rows)} clips, {seconds / 60:.1f} of {len(pcm) / CLIP_RATE / 60:.1f} min; '
          f'{dropped} of {len(words)} words dropped, {rejected} clips rejected', flush=True)
    return rows, seconds


CHAPTERS = range(1, 24)
WORDS_FILE = 'nikki_words.jsonl'  # written by transcribe_additional.ipynb


def prepare_dataset():
    input_root = Path('/kaggle/input')
    target_wavs = ROOT / 'wav'
    target_wavs.mkdir(exist_ok=True)
    manifests = sorted(input_root.rglob(WORDS_FILE))
    if not manifests:
        raise RuntimeError(f'Missing {WORDS_FILE}: run the transcription notebook, then attach its output')
    chapters = {}
    with manifests[0].open(encoding='utf-8') as f:
        for line in f:
            record = json.loads(line)
            chapters[record['chapter']] = record
    if sorted(chapters) != list(CHAPTERS):
        raise RuntimeError(f'{manifests[0]} covers chapters {sorted(chapters)}; expected 1 to 23')
    rows, kept, total = [], 0.0, 0.0
    for number in CHAPTERS:
        # The transcription notebook passes the chapters it used along.
        audio = manifests[0].parent / chapters[number]['audio']
        decoded = ROOT / f'chapter_{number:02d}.wav'
        run(['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', audio,
             '-ac', '1', '-ar', CLIP_RATE, '-c:a', 'pcm_s16le', decoded])
        pcm = wavfile.read(decoded)[1]
        decoded.unlink()
        clips, seconds = cut_clips(f'ch{number:02d}', chapters[number]['words'], pcm, target_wavs)
        rows += clips
        kept += seconds
        total += len(pcm) / CLIP_RATE
    print(f'[dataset] {len(rows)} clips, {kept / 3600:.2f} of {total / 3600:.2f} hours; first={rows[0]!r}', flush=True)
    if kept < 0.6 * total:
        raise RuntimeError('Less than 60% of the audio was usable; do the word times match the audio?')
    train_csv = ROOT / 'training.csv'
    with train_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='|', lineterminator='\n', quoting=csv.QUOTE_MINIMAL)
        for clip_id, text in rows:
            writer.writerow([f'{clip_id}.wav', text.replace('|', ' ')])
    return train_csv, target_wavs, rows


# ---------------------------------------------------------------------------
# Chunked training: every run of this notebook trains for a bounded time,
# then saves state/last.ckpt, a progress log, audio samples and an ONNX voice.
# The next run resumes from state/last.ckpt in its attached inputs, if that was
# trained on the same DATA_VERSION. The total run length (max_epochs) stays fixed across chunks
# so Piper's learning-rate anneal is consistent.
# ---------------------------------------------------------------------------

import time

CHUNK_TRAIN_MINUTES = 180      # training time per chunk; stops at the next epoch end
SETUP_ALLOWANCE_MINUTES = 30  # install + preprocessing, for the hard watchdog
TARGET_PASSES = 75            # Piper TRAINING.md: ~75 vocoder passes for a fine-tune
BATCH_SIZE = 8
RECIPE = 2                    # raise when the model options below change; see main()
SEGMENT_SIZE = 16384          # audio samples the vocoder trains on per clip and epoch
VOICE = 'en_US-nikki-cain-medium'
PIPER_REPO = 'https://github.com/OHF-Voice/piper1-gpl.git'
PIPER_COMMIT = '5c537beb366e6bec94f217a8a8953362d68b9922'  # the version chunk 5 trained with
INSTALL_ATTEMPTS = 3

INPUT = Path('/kaggle/input')
WORKING = Path('/kaggle/working')
STATE = WORKING / 'state'
SAMPLES = WORKING / 'samples'
RUN_DIR = Path('/tmp/nikki-run')
CACHE_DIR = Path('/tmp/nikki-cache')

SAMPLE_TEXTS = [
    'I was born in the year sixteen hundred and seventeen, of a good family.',
    'The wind rose in the night, and by morning we could no longer see the shore.',
    'Please call me back when you get this message; it is rather important.',
]

DRIVER = r'''
import json, logging, sys, time
from pathlib import Path
import torch
from lightning.pytorch.callbacks import Callback
from piper_tts.train.__main__ import VitsLightningCLI, _default_callbacks
from piper_tts.train.checkpoint import allow_checkpoint_paths
from piper_tts.train.vits import dataset as piper_dataset
from piper_tts.train.vits.dataset import VitsDataModule
from piper_tts.train.vits.lightning import VitsModel

BUDGET = float(sys.argv.pop(1)) * 60
PROGRESS = sys.argv.pop(1)
SPLIT = Path(sys.argv.pop(1))
random_split = piper_dataset.random_split


def same_split(dataset, lengths):
    """Holds out the clips the previous chunk held out.

    Piper draws them after it creates the model, so another model option would
    hold out other clips: ones that earlier chunks trained on."""
    parts = random_split(dataset, lengths)
    if SPLIT.exists():
        saved = json.loads(SPLIT.read_text())
        if [len(indices) for indices in saved] == list(lengths):
            return [torch.utils.data.Subset(dataset, indices) for indices in saved]
    SPLIT.write_text(json.dumps([list(part.indices) for part in parts]))
    return parts


piper_dataset.random_split = same_split


class ChunkControl(Callback):
    """Writes progress lines and stops at the first epoch end past the budget."""

    def __init__(self):
        self.t0 = None
        self.batches = 0
        self.out = open(PROGRESS, 'a', encoding='utf-8')

    def _metrics(self, trainer):
        out = {}
        for key, value in trainer.callback_metrics.items():
            try:
                out[key] = round(float(value), 5)
            except (TypeError, ValueError):
                pass
        return out

    def _write(self, record):
        record['elapsed_min'] = round((time.time() - self.t0) / 60, 2) if self.t0 else 0.0
        line = json.dumps(record)
        self.out.write(line + '\n')
        self.out.flush()
        print('progress:', line, flush=True)

    def on_train_start(self, trainer, pl_module):
        self.t0 = time.time()
        self._write({'event': 'train_start', 'epoch': trainer.current_epoch,
                     'max_epochs': trainer.max_epochs, 'budget_min': BUDGET / 60})

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.batches += 1
        if self.batches % 100 == 0:
            rate = self.batches / max(time.time() - self.t0, 1e-6)
            self._write({'event': 'batches', 'epoch': trainer.current_epoch,
                         'batches': self.batches, 'batches_per_s': round(rate, 3),
                         **self._metrics(trainer)})

    def on_train_epoch_end(self, trainer, pl_module):
        self._write({'event': 'epoch_end', 'epoch': trainer.current_epoch,
                     'batches': self.batches, **self._metrics(trainer)})
        if time.time() - self.t0 >= BUDGET:
            trainer.should_stop = True
            self._write({'event': 'chunk_stop', 'epoch': trainer.current_epoch})


logging.basicConfig(level=logging.INFO)
allow_checkpoint_paths()
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
VitsLightningCLI(VitsModel, VitsDataModule,
                 trainer_defaults={'max_epochs': -1,
                                   'callbacks': _default_callbacks() + [ChunkControl()]})
'''


def progress(event, **fields):
    record = {'event': event, 'time': time.strftime('%H:%M:%S'), **fields}
    line = json.dumps(record)
    with (STATE / 'progress.jsonl').open('a', encoding='utf-8') as f:
        f.write(line + '\n')
    print('progress:', line, flush=True)


def previous_state():
    """The newest attached state/ folder trained on this DATA_VERSION, or None.

    Older states learned from clips that were cut off, so they are ignored."""
    best = None
    for path in sorted(INPUT.rglob('state/summary.json')):
        summary = json.loads(path.read_text())
        usable = summary.get('data_version') == DATA_VERSION and (path.parent / 'last.ckpt').exists()
        progress('state_found', path=str(path.parent), chunk=summary.get('chunk'),
                 data_version=summary.get('data_version'), usable=usable)
        if usable and (best is None or summary['chunk'] > best[1]['chunk']):
            best = path.parent, summary
    return best


def restore_history():
    """Copies the previous chunk's records; returns its summary and checkpoint."""
    STATE.mkdir(parents=True, exist_ok=True)
    found = previous_state()
    if found is None:
        return {}, None
    folder, summary = found
    history = (STATE / 'progress.jsonl').read_text(encoding='utf-8')
    for name in ('progress.jsonl', 'summary.json', 'split.json', f'{VOICE}.onnx.json'):
        if (folder / name).exists():
            shutil.copy2(folder / name, STATE / name)
    with (STATE / 'progress.jsonl').open('a', encoding='utf-8') as f:
        f.write(history)
    return summary, folder / 'last.ckpt'


def summarize(chunk, total_epochs, resume_note, started):
    records = [json.loads(line) for line in (STATE / 'progress.jsonl').open(encoding='utf-8')]
    this_chunk_start = max((i for i, r in enumerate(records) if r.get('event') == 'chunk_start' and r.get('chunk') == chunk), default=0)
    chunk_epochs = [r for r in records[this_chunk_start:] if r.get('event') == 'epoch_end']
    summary = {'chunk': chunk, 'data_version': DATA_VERSION, 'recipe': RECIPE, 'total_epochs': total_epochs, 'resumed_from': resume_note,
               'wall_minutes': round((time.time() - started) / 60, 1)}
    if chunk_epochs:
        last = chunk_epochs[-1]
        minutes = last['elapsed_min']
        per_epoch = minutes / len(chunk_epochs)
        remaining = max(total_epochs - (last['epoch'] + 1), 0)
        summary.update({
            'epochs_this_chunk': len(chunk_epochs),
            'epoch_reached': last['epoch'],
            'train_minutes': minutes,
            'minutes_per_epoch': round(per_epoch, 2),
            'remaining_epochs': remaining,
            'remaining_gpu_hours_est': round(remaining * per_epoch / 60, 1),
            'latest_metrics': {k: v for k, v in last.items()
                               if k.startswith(('loss', 'val_'))},
        })
    (STATE / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('progress: summary', json.dumps(summary), flush=True)
    return summary


def install_piper(piper):
    """Install the pinned Piper, starting over when a step fails or hangs.

    A compile once hung here until the run was cancelled, using up GPU quota."""
    for attempt in range(1, INSTALL_ATTEMPTS + 1):
        try:
            shutil.rmtree(piper, ignore_errors=True)
            run(['git', 'init', '-q', piper])
            run(['git', 'fetch', '-q', '--depth', '1', PIPER_REPO, PIPER_COMMIT], cwd=piper)
            run(['git', 'checkout', '-q', 'FETCH_HEAD'], cwd=piper)
            run(['pip', 'install', '-q', '-e', f'{piper}[train]'])
            run(['bash', piper / 'build_monotonic_align.sh'], cwd=piper)
            run(['python', 'setup.py', 'build_ext', '--inplace'], cwd=piper)
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            progress('piper_install_failed', attempt=attempt, error=str(error))
            if attempt == INSTALL_ATTEMPTS:
                raise


def main():
    started = time.time()
    previous, resume = restore_history()
    chunk = previous.get('chunk', 0) + 1
    progress('chunk_start', chunk=chunk, gpu=torch.cuda.get_device_name(0))

    train_csv, target_wavs, rows = prepare_dataset()
    mean_samples = sum(wave.open(str(p)).getnframes() for p in target_wavs.glob('*.wav')) / len(rows)
    # Piper cannot resume a checkpoint from another recipe: its weights are then
    # the starting point of a new run, with a fresh optimizer, from epoch 0.
    same_recipe = previous.get('recipe', 1) == RECIPE
    total_epochs = (same_recipe and previous.get('total_epochs')) or math.ceil(TARGET_PASSES * mean_samples / SEGMENT_SIZE)
    progress('dataset_ready', clips=len(rows), mean_seconds=round(mean_samples / 22050, 2),
             total_epochs=total_epochs, setup_minutes=round((time.time() - started) / 60, 1))

    install_piper(Path('/tmp/piper1-gpl'))
    progress('piper_installed', commit=PIPER_COMMIT[:7], setup_minutes=round((time.time() - started) / 60, 1))

    if resume is not None and same_recipe:
        start_args = ['--ckpt_path', resume]
        resume_note = f"chunk {previous['chunk']}"
        progress('resume', checkpoint=str(resume), source=resume_note)
    elif resume is not None:
        start_args = ['--model.warmstart_ckpt', resume]
        resume_note = f"chunk {previous['chunk']} warm start"
        progress('warm_start', checkpoint=str(resume), source=resume_note, recipe=RECIPE)
    else:
        from huggingface_hub import hf_hub_download
        warm = hf_hub_download(repo_id='rhasspy/piper-checkpoints', repo_type='dataset',
                               filename='en/en_US/lessac/medium/epoch=2164-step=1355540.ckpt')
        start_args = ['--model.warmstart_ckpt', warm]
        resume_note = 'Lessac medium warm start'
        progress('warm_start', checkpoint=warm)

    driver = Path('/tmp/chunk_train.py')
    driver.write_text(DRIVER)
    config = STATE / f'{VOICE}.onnx.json'
    cmd = ['python', driver, CHUNK_TRAIN_MINUTES, STATE / 'progress.jsonl',
           STATE / 'split.json', 'fit',
           '--data.voice_name', VOICE, '--data.csv_path', train_csv,
           '--data.audio_dir', target_wavs, '--data.cache_dir', CACHE_DIR,
           '--data.config_path', config, '--data.espeak_voice', 'en-us',
           '--data.batch_size', BATCH_SIZE, '--model.sample_rate', 22050,
           '--model.mos_metric', 'none', '--model.segment_size', SEGMENT_SIZE,
           '--model.use_mrd', 'true',  # spectral discriminator, against a metallic sound
           '--trainer.accelerator', 'gpu',
           '--trainer.devices', 1, '--trainer.max_epochs', total_epochs,
           '--trainer.default_root_dir', RUN_DIR, '--trainer.log_every_n_steps', 25,
           *start_args]
    hard_limit = (CHUNK_TRAIN_MINUTES + SETUP_ALLOWANCE_MINUTES) * 60
    try:
        subprocess.run([str(x) for x in cmd], check=True, cwd='/tmp', timeout=hard_limit)
        progress('train_exit', status='ok')
    except subprocess.TimeoutExpired:
        progress('train_exit', status='watchdog', minutes=hard_limit / 60)
    except subprocess.CalledProcessError as error:
        progress('train_exit', status='error', code=error.returncode)

    produced = sorted(RUN_DIR.rglob('last.ckpt'), key=lambda p: p.stat().st_mtime)
    if produced:
        shutil.copy2(produced[-1], STATE / 'last.ckpt')
        progress('state_saved', checkpoint=str(produced[-1]))
    elif resume is not None and same_recipe:
        # No new epoch finished: carry the old state forward so the chain survives.
        shutil.copy2(resume, STATE / 'last.ckpt')
        progress('state_carried', checkpoint=str(resume))
    else:
        progress('no_checkpoint', note='no epoch finished and nothing to carry forward')

    summary = summarize(chunk, total_epochs, resume_note, started)

    if produced and config.exists():
        out_dir = SAMPLES / f'chunk{chunk:02d}-epoch{summary.get("epoch_reached", "x")}'
        texts = ''.join(json.dumps({'text': t}) + '\n' for t in SAMPLE_TEXTS)
        try:
            subprocess.run(['python', '-m', 'piper_tts.train.infer_torch',
                            '--checkpoint', str(STATE / 'last.ckpt'), '--config', str(config),
                            '--output-dir', str(out_dir)],
                           input=texts, text=True, check=True, timeout=900)
            progress('samples', directory=str(out_dir),
                     files=sorted(p.name for p in out_dir.glob('*.wav')))
        except Exception as error:  # samples are feedback only
            progress('samples_failed', error=repr(error))
        try:
            onnx = WORKING / f'{VOICE}.onnx'
            run(['python', '-m', 'piper_tts.train.export_onnx',
                 '--checkpoint', STATE / 'last.ckpt', '--output-file', onnx])
            shutil.copy2(config, Path(str(onnx) + '.json'))
            progress('onnx_exported', file=str(onnx), mb=round(onnx.stat().st_size / 1e6, 1))
        except Exception as error:
            progress('onnx_failed', error=repr(error))

    progress('chunk_done', chunk=chunk, wall_minutes=round((time.time() - started) / 60, 1))


if __name__ == '__main__':
    main()
