#!/usr/bin/env bash
# Push the next training chunk to Kaggle. Notebooks A and B take turns, since
# Kaggle rejects a notebook as its own input: each resumes from the other.
set -euo pipefail

usage() {
    echo "usage: $0 a|b [--minutes N] [--dry-run]      resume from the other notebook" >&2
    echo "       $0 a --fresh [--minutes N] [--dry-run]  first chunk, starting from the Lessac voice" >&2
    exit 2
}

owner=exergyconnect
a=nikki-cain-piper-gpu-training
b=nikki-cain-piper-chunks-b
transcription=nikki-cain-additional-whisper-transcription

[[ $# -ge 1 ]] || usage
chunk=$1
shift
fresh=false
dry_run=false
minutes=180
while [[ $# -gt 0 ]]; do
    case $1 in
        --fresh) fresh=true; shift ;;
        --dry-run) dry_run=true; shift ;;
        --minutes)
            [[ $# -ge 2 && $2 =~ ^[1-9][0-9]*$ ]] || usage
            minutes=$2
            shift 2
            ;;
        *) usage ;;
    esac
done
case $chunk in
    a) id=$a title='Nikki Cain Piper GPU Training' other=$b ;;
    b) id=$b title='Nikki Cain Piper Chunks B' other=$a ;;
    *) usage ;;
esac
if $fresh && [[ $chunk != a ]]; then
    echo "The first chunk must be a: b would then resume from it." >&2
    exit 2
fi

sources="\"$owner/$transcription\""
$fresh || sources+=", \"$owner/$other\""

folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
cp "$(dirname "$0")/train_nikki_piper.ipynb" "$folder/"
python3 - "$folder/train_nikki_piper.ipynb" "$minutes" <<'PY'
import json
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
minutes = int(sys.argv[2])
notebook = json.loads(path.read_text(encoding='utf-8'))
matches = []
for cell in notebook.get('cells', []):
    source = ''.join(cell.get('source', []))
    if re.search(r'(?m)^CHUNK_TRAIN_MINUTES = \d+', source):
        matches.append((cell, source))
if len(matches) != 1:
    raise SystemExit(f'expected one chunk budget setting, found {len(matches)}')
cell, source = matches[0]
cell['source'] = re.sub(r'(?m)^CHUNK_TRAIN_MINUTES = \d+',
                        f'CHUNK_TRAIN_MINUTES = {minutes}', source, count=1).splitlines(keepends=True)
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
PY
cat > "$folder/kernel-metadata.json" <<JSON
{
  "id": "$owner/$id",
  "title": "$title",
  "code_file": "train_nikki_piper.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "competition_sources": [],
  "dataset_sources": [],
  "kernel_sources": [$sources],
  "machine_shape": "NvidiaTeslaT4"
}
JSON

if $dry_run; then
    cat "$folder/kernel-metadata.json"
else
    kaggle kernels push -p "$folder"
fi
