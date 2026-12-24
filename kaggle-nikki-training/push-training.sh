#!/usr/bin/env bash
# Push the next training chunk to Kaggle. Notebooks A and B take turns, since
# Kaggle rejects a notebook as its own input: each resumes from the other.
set -euo pipefail

usage() {
    echo "usage: $0 a|b [--dry-run]      resume from the other notebook" >&2
    echo "       $0 a --fresh [--dry-run]  first chunk, starting from the Lessac voice" >&2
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
for option in "$@"; do
    case $option in
        --fresh) fresh=true ;;
        --dry-run) dry_run=true ;;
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
