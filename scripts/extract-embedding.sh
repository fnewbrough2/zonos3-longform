#!/usr/bin/env bash
# Extract a reusable 192-d speaker embedding (.npy) from a clean 24 kHz mono
# reference audio clip using Zyphra's zonos3-cli.
#
# Usage:
#   extract-embedding.sh <reference.wav> <output-embedding.npy>
#
# Optional environment variables:
#   ZONOS3_BIN          Path to zonos3-cli (default: zonos3-cli on PATH)
#   ZONOS3_MODEL        Path to backbone GGUF (default: ../gguf/backbone-ptq.gguf relative to ZONOS3_BIN)
#   ZONOS3_LOCK_FILE    flock file path (default: /tmp/zonos3.lock; set to empty to disable)
#   ZONOS3_LOCK_TIMEOUT flock wait timeout in seconds (default: 3600)
#   ZONOS3_SEED         Seed for the throwaway render (default: 1)

set -euo pipefail

if [[ $# -ne 2 || -z "$1" || -z "$2" ]]; then
  echo "Usage: $0 <reference.wav> <output-embedding.npy>" >&2
  exit 2
fi

REF_WAV="$1"
OUT_EMB="$2"
ZONOS_BIN="${ZONOS3_BIN:-$(command -v zonos3-cli || true)}"
LOCK_FILE="${ZONOS3_LOCK_FILE-/tmp/zonos3.lock}"
LOCK_TIMEOUT="${ZONOS3_LOCK_TIMEOUT:-3600}"
SEED="${ZONOS3_SEED:-1}"

if [[ ! -s "$REF_WAV" ]]; then
  echo "error: reference audio not found or empty: $REF_WAV" >&2
  exit 1
fi

if [[ -z "$ZONOS_BIN" || ! -x "$ZONOS_BIN" ]]; then
  echo "error: zonos3-cli not found or not executable (set ZONOS3_BIN or add to PATH)" >&2
  exit 1
fi

if [[ -n "${ZONOS3_MODEL:-}" ]]; then
  MODEL="$ZONOS3_MODEL"
else
  BIN_DIR="$(cd "$(dirname "$ZONOS_BIN")" && pwd)"
  MODEL="$(cd "$BIN_DIR/.." && pwd)/gguf/backbone-ptq.gguf"
fi

if [[ ! -s "$MODEL" ]]; then
  echo "error: backbone GGUF model not found: $MODEL (set ZONOS3_MODEL)" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT_EMB")"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/zonos3-embed.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

CMD=(
  "$ZONOS_BIN" "$MODEL" --cpu
  --tts "Test." "$TMP_DIR/throwaway.wav"
  --clone "$REF_WAV"
  --save-speaker-embedding "$OUT_EMB"
  --seed "$SEED"
)

if [[ -n "$LOCK_FILE" ]]; then
  flock -w "$LOCK_TIMEOUT" "$LOCK_FILE" "${CMD[@]}" > "$TMP_DIR/extract.log" 2>&1
else
  "${CMD[@]}" > "$TMP_DIR/extract.log" 2>&1
fi

grep -E '^spk:|wrote' "$TMP_DIR/extract.log" >&2 || true

if [[ ! -s "$OUT_EMB" ]]; then
  cat "$TMP_DIR/extract.log" >&2
  echo "error: speaker embedding was not created: $OUT_EMB" >&2
  exit 1
fi

echo "Saved speaker embedding: $OUT_EMB" >&2
