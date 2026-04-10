#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if command -v uv >/dev/null 2>&1; then
  uv sync
else
  echo "Установите uv: https://docs.astral.sh/uv/ или используйте: pip install -r requirements.txt" >&2
  exit 1
fi

echo "Опционально: huggingface-cli login (для GigaChat с HF)."
echo "Веса LLM подтянутся при первом запуске ноутбука (см. configs/default.yaml)."
