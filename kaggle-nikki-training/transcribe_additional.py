import subprocess, sys, time
print('[1/4] Installing openai-whisper', flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', 'openai-whisper'], check=True)

from pathlib import Path
import hashlib
import json
import shutil

import torch
import whisper

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working/nikki-words')
WORDS_FILE = OUT / 'nikki_words.jsonl'
CHAPTERS = range(1, 24)

# Chapters 6-23 are in the private audio dataset; LibriVox hosts 1-5.
CHAPTER_URL = 'https://archive.org/download/femaleamerican_2203_librivox/{}'
CHAPTER_MD5 = {
    1: 'd754960d8529deecba41d82da64fe065',
    2: '3524bd25ad987a56d84d8b5046acf5ff',
    3: 'd8144ecd69ba3be7f738cf721061c781',
    4: '856ccb151abf42ecc26188bdc471de6c',
    5: '0b7b0b2a960e09a729230a74f5add8f8',
}


def fetch_chapter(number):
    """Put a chapter's MP3 in the output, next to its transcript; returns its path."""
    name = f'femaleamerican_{number:02d}_winkfield.mp3'
    target = OUT / name
    attached = sorted(INPUT.rglob(name))
    if attached:
        shutil.copy2(attached[0], target)
    elif number in CHAPTER_MD5:
        print(f'[2/4] Downloading {name}', flush=True)
        subprocess.run(['curl', '-sSfL', '--retry', '5', '--max-time', '600', '-o', str(target),
                        CHAPTER_URL.format(name)], check=True)
        if hashlib.md5(target.read_bytes()).hexdigest() != CHAPTER_MD5[number]:
            raise RuntimeError(f'{name} is not the expected recording')
    else:
        raise RuntimeError(f'Missing source chapter {name}')
    return target


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f'[2/4] GPU ready: {torch.cuda.get_device_name(0)}', flush=True)
    paths = {number: fetch_chapter(number) for number in CHAPTERS}
    print(f'[3/4] {len(paths)} chapters ready; loading Whisper large-v3-turbo', flush=True)
    model = whisper.load_model('large-v3-turbo', device='cuda')
    total = 0
    with WORDS_FILE.open('w', encoding='utf-8') as f:
        for number, path in paths.items():
            started = time.time()
            result = model.transcribe(str(path), language='en', fp16=True, verbose=False,
                                      word_timestamps=True, condition_on_previous_text=False)
            # The training notebook cuts the clips: it needs the time of every
            # word, including those in very short segments.
            words = [{'word': word['word'], 'start': round(float(word['start']), 3), 'end': round(float(word['end']), 3)}
                     for segment in result['segments'] for word in segment.get('words', [])]
            if not words:
                raise RuntimeError(f'No words found in chapter {number}')
            f.write(json.dumps({'chapter': number, 'audio': path.name, 'words': words}, ensure_ascii=False) + '\n')
            f.flush()
            total += len(words)
            print(f'[3/4] chapter {number}: {len(words)} words in {time.time() - started:.0f}s', flush=True)
    print(f'[4/4] DONE: {total} words in {WORDS_FILE}', flush=True)


if __name__ == '__main__':
    main()
